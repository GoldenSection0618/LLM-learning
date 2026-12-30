"""只为原生 LightEval 模型调用增加逐批持久化；不改题目或评分。"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import os
import tempfile
import time
from copy import deepcopy
from enum import Enum
from pathlib import Path
from typing import Callable

import torch
from lighteval.models import model_output
from lighteval.models.transformers.transformers_model import TransformersModel


class PlannedInterruption(RuntimeError):
    """仅供中断恢复验收，在完整提交一批后主动退出。"""


def plain(value):
    """将请求和返回值转换为可校验的 JSON 数据。"""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Enum):
        return value.name
    if dataclasses.is_dataclass(value):
        return {field.name: plain(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def digest(value) -> str:
    """按确定顺序计算内容摘要。"""
    return hashlib.sha256(json.dumps(plain(value), sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def atomic_new_json(path: Path, payload: dict) -> None:
    """完整写入并同步临时文件，再原子发布；绝不覆盖已有文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = json.dumps(plain(payload), ensure_ascii=False, allow_nan=False).encode()
    fd, temporary = tempfile.mkstemp(prefix=".uncommitted-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        os.unlink(temporary)


def request_data(request) -> dict:
    """只排除上游运行时补入的 token 缓存，保留所有原始请求语义。"""
    return {key: value for key, value in plain(request).items() if not key.startswith("tokenized_")}


class ResponseCache:
    """按固定批次保存原生返回值，复用已提交批次并拒绝配置混用。"""

    def __init__(self, directory: Path, identity: dict, batch_size: int, seed: int, stop_after: int | None = None, adaptive_scoring: bool = False):
        self.directory = directory
        self.identity = identity
        self.batch_size = batch_size
        self.seed = seed
        self.stop_after = stop_after
        self.computed_batches = 0
        self.reused_batches = 0
        self.adaptive_scoring = adaptive_scoring
        self.scoring_limit = batch_size

    def execute_scoring(self, requests: list, execute: Callable, batch_path: Path) -> tuple[list, list]:
        """将保存分组拆成计算小批；只处理 CUDA OOM，不吞掉其他错误。"""
        responses = []
        chunks = []
        offset = 0
        while offset < len(requests):
            size = min(self.scoring_limit, len(requests) - offset)
            failed = False
            try:
                # 上游会修改请求的 token 缓存；失败重试使用干净副本。
                part = execute(deepcopy(requests[offset:offset + size]))
            except torch.cuda.OutOfMemoryError:
                if size == 1:
                    raise
                failed = True
            # 离开 except 后，异常栈不再持有失败计算的 Tensor。
            if failed:
                gc.collect()
                torch.cuda.empty_cache()
                previous = self.scoring_limit
                self.scoring_limit = max(1, size // 2)
                event = {
                    "identity": self.identity, "batch": batch_path.name,
                    "offset": offset, "failed_requests": size,
                    "previous_limit": previous, "new_limit": self.scoring_limit,
                }
                atomic_new_json(
                    batch_path.parent / "oom-events" / f"{time.time_ns()}.json", event,
                )
                print(f"CUDA OOM：{batch_path.name} offset={offset}，计算上限 {previous} -> {self.scoring_limit}", flush=True)
                continue
            if len(part) != size:
                raise ValueError("评分小批返回数量与请求不一致")
            responses.extend(part)
            chunks.append({"offset": offset, "requests": size})
            offset += size
        return responses, chunks

    def call(self, kind: str, requests: list, execute: Callable) -> list:
        descriptors = [request_data(request) for request in requests]
        # 固定长度排序改善补齐效率；索引作为稳定的同长度排序键，不依赖进程 hash seed。
        order = sorted(range(len(requests)), key=lambda i: (
            str(descriptors[i]["task_name"]), str(descriptors[i].get("generation_size")),
            str(descriptors[i].get("do_sample")), -len(descriptors[i]["context"]),
            str(descriptors[i]["sample_index"]), descriptors[i]["request_index"],
        ))
        plan = {"schema": 1, "identity": self.identity, "batch_size": self.batch_size,
                "seed": self.seed, "requests_sha256": digest([descriptors[i] for i in order]), "request_count": len(order), "kind": kind}

        plan_path = self.directory / kind / "plan.json"
        if plan_path.exists():
            if json.loads(plan_path.read_text()) != plan:
                raise ValueError(f"请求或配置不同，拒绝续跑：{plan_path}")
        else:
            atomic_new_json(plan_path, plan)
        adaptive = self.adaptive_scoring and kind in ("loglikelihood", "loglikelihood_single_token")
        if adaptive:
            for event_path in sorted((plan_path.parent / "oom-events").glob("*.json")):
                event = json.loads(event_path.read_text())
                if event["identity"] != self.identity or not 1 <= event["new_limit"] <= self.batch_size:
                    raise ValueError(f"降档记录与本次运行不一致：{event_path}")
                self.scoring_limit = min(self.scoring_limit, event["new_limit"])
        results = [None] * len(requests)
        for batch_index, offset in enumerate(range(0, len(order), self.batch_size)):
            indices = order[offset:offset + self.batch_size]
            selected = [descriptors[index] for index in indices]
            key = digest({"plan": digest(plan), "requests": selected, "batch": batch_index})
            batch_seed = int(digest({"seed": self.seed, "kind": kind, "requests": selected})[:15], 16)
            path = plan_path.parent / f"batch-{batch_index:06d}.json"
            if path.exists():
                saved = json.loads(path.read_text())
                payload = saved["payload"]
                if saved["sha256"] != digest(payload) or payload["key"] != key:
                    raise ValueError(f"批次校验失败：{path}")
                self.reused_batches += 1
                action = "reused"
            else:
                start = time.perf_counter()
                # 每批独立随机状态：跳过已保存批次不会改变后续抽样结果。
                devices = [torch.cuda.current_device()] if torch.cuda.is_initialized() else []
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(batch_seed)
                    selected_requests = [requests[index] for index in indices]
                    chunks = []
                    if adaptive:
                        responses, chunks = self.execute_scoring(selected_requests, execute, path)
                    else:
                        responses = execute(deepcopy(selected_requests))
                if len(responses) != len(indices):
                    raise ValueError("模型返回数量与请求不一致")
                payload = {"key": key, "seed": batch_seed, "requests": selected,
                           "seconds": time.perf_counter() - start,
                           "responses": [{"class": type(response).__name__, "data": plain(response)} for response in responses]}
                if adaptive:
                    payload["scoring_execution"] = {"limit": self.scoring_limit, "chunks": chunks}
                atomic_new_json(path, {"sha256": digest(payload), "payload": payload})
                self.computed_batches += 1
                action = "saved"
            if len(payload["responses"]) != len(indices):
                raise ValueError(f"保存的返回数量错误：{path}")
            for index, record in zip(indices, payload["responses"]):
                cls = getattr(model_output, record["class"])
                values = record["data"]
                if record["class"] == "LoglikelihoodResponse" and isinstance(values["result"], list):
                    values = {**values, "result": tuple(values["result"])}
                results[index] = cls(**values)
            print(f"{kind} {action} batch={batch_index} requests={min(offset+self.batch_size,len(order))}/{len(order)} file={path}", flush=True)
            if action == "saved" and self.stop_after is not None and self.computed_batches >= self.stop_after:
                raise PlannedInterruption("验收用中断：本批已完整写盘")
        return results


def generation_statistics(directory: Path, tokenizer, max_length: int) -> dict:
    """从原始请求和 token 计算截断统计，不把批内补齐当作有效生成。"""
    counts = {"requests": 0, "input_truncated": 0, "generation_budget_hit": 0, "budget_shortened_by_context": 0}
    for path in sorted((directory / "greedy_until").glob("batch-*.json")):
        payload = json.loads(path.read_text())["payload"]
        for request, record in zip(payload["requests"], payload["responses"]):
            data = record["data"]
            counts["requests"] += 1
            source_length = len(tokenizer.encode(request["context"], add_special_tokens=False))
            input_length = len(data["input_tokens"]) - data["padded_tokens_count"]
            counts["input_truncated"] += int(source_length > input_length)
            budget = max(1, min(request["generation_size"], max_length - len(data["input_tokens"])))
            counts["budget_shortened_by_context"] += int(budget < request["generation_size"])
            tokens = data["generated_tokens"][0]
            decoded = tokenizer.decode(tokens)
            stops = request["stop_sequence"]
            stops = [stops] if isinstance(stops, str) else stops
            stopped = tokenizer.eos_token_id in tokens or any(stop in decoded for stop in stops)
            counts["generation_budget_hit"] += int(len(tokens) >= budget and not stopped)
    return counts


class DurableTransformersModel(TransformersModel):
    """保留 TransformersModel 接口；题目、推理和评分仍由上游执行。"""

    response_cache: ResponseCache | None = None

    def greedy_until(self, requests):
        if self.response_cache is None:
            return super().greedy_until(requests)
        return self.response_cache.call("greedy_until", requests, super().greedy_until)

    def loglikelihood(self, requests):
        if self.response_cache is None:
            return super().loglikelihood(requests)
        return self.response_cache.call("loglikelihood", requests, super().loglikelihood)

    def loglikelihood_single_token(self, requests):
        if self.response_cache is None:
            return super().loglikelihood_single_token(requests)
        return self.response_cache.call("loglikelihood_single_token", requests, super().loglikelihood_single_token)

    def cleanup(self) -> None:
        """Pipeline 每项后会调用此方法；共享模型由外层运行进程统一释放。"""
