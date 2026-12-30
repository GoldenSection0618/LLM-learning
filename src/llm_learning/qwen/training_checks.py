"""训练与产物的轻量审计；不实现第二套训练循环。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from contextlib import contextmanager
from enum import Enum
from pathlib import Path

import numpy as np
import torch
from transformers import TrainerCallback

from llm_learning.qwen.prepare_data import write_new_json


def serial(value):
    """统一记录类型，Tensor的完整比较使用state_digest而非JSON浮点转换。"""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serial(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_record(path: Path, value: dict) -> None:
    """只创建新JSON，拒绝NaN和覆盖；完成标记最后写。"""
    payload = serial(value)
    json.dumps(payload, allow_nan=False)
    write_new_json(path, payload)


def state_digest(value) -> str:
    """不消耗RNG，按值、形状、dtype计算状态摘要；忽略所在设备。"""
    result = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            result.update(str((tuple(tensor.shape), tensor.dtype)).encode())
            result.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, np.ndarray):
            result.update(str((item.shape, item.dtype)).encode())
            result.update(item.tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=repr):
                visit(key)
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            for part in item:
                visit(part)
        else:
            result.update(repr(item).encode())
        result.update(b"\0")

    visit(value)
    return result.hexdigest()


def rng_state() -> dict:
    """与单进程Trainer保存的RNG字段一致。"""
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "cpu": torch.random.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.random.get_rng_state()
    return state


@contextmanager
def isolated_rng():
    """观察生成不扰动后续训练随机状态。"""
    saved = rng_state()
    try:
        yield
    finally:
        random.setstate(saved["python"])
        np.random.set_state(saved["numpy"])
        torch.random.set_rng_state(saved["cpu"])
        if "cuda" in saved:
            torch.cuda.random.set_rng_state(saved["cuda"])


def adapter_state(model) -> dict:
    """使用PEFT原生键名，便于和safetensors直接核对。"""
    from peft import get_peft_model_state_dict
    return {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}


def parameter_report(model, targets: list[str], parameter_targets: list[str] | None = None) -> dict:
    """所有可训练参数必须属于模块型或参数型LoRA分支。"""
    parameter_targets = parameter_targets or []
    rows = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        module_match = any(f".{target}.lora_" in name for target in targets)
        if ".lora_" not in name or (not module_match and not parameter_targets):
            raise ValueError(f"意外的可训练参数：{name}")
        rows.append({"name": name, "shape": list(parameter.shape), "numel": parameter.numel(), "dtype": str(parameter.dtype)})
    if not rows:
        raise ValueError("没有可训练LoRA参数")
    for target in targets:
        if not any(f".{target}.lora_" in row["name"] for row in rows):
            raise ValueError(f"LoRA目标未匹配：{target}")
    wrappers = sorted(
        {str(module.parameter_name) for module in model.modules() if type(module).__name__ == "ParamWrapper"}
    )
    expected_parameters = sorted({target.rsplit(".", 1)[-1] for target in parameter_targets})
    if parameter_targets:
        configured = sorted({
            target for config in getattr(model, "peft_config", {}).values()
            for target in (getattr(config, "target_parameters", None) or [])
        })
        if configured != sorted(parameter_targets):
            raise ValueError(f"参数型LoRA配置不一致：{configured} != {sorted(parameter_targets)}")
        if wrappers != expected_parameters:
            raise ValueError(f"参数型LoRA目标未匹配：{wrappers} != {expected_parameters}")
    linear_paths = sorted({
        (module.chunk_gated_delta_rule.__module__, module.chunk_gated_delta_rule.__name__)
        for module in model.modules() if hasattr(module, "chunk_gated_delta_rule")
    })
    return {"trainable": rows, "trainable_numel": sum(row["numel"] for row in rows),
            "all_other_parameters_frozen": True, "linear_training_paths": linear_paths,
            "target_parameter_wrappers": wrappers,
            "attention_backend": model.config._attn_implementation,
            "quantization": model.config.quantization_config.to_dict() if hasattr(model.config, "quantization_config") else None}


def generate_observations(model, tokenizer, inputs: list[dict], max_new_tokens: int = 64) -> dict:
    """同一批固定输入逐条greedy生成，训练前后和独立重载共用。"""
    was_training = model.training
    cache = model.config.use_cache
    records = []
    try:
        model.eval()
        model.config.use_cache = True
        with isolated_rng(), torch.no_grad():
            for item in inputs:
                ids = torch.tensor([item["input_ids"]], device=model.device)
                mask = torch.ones_like(ids)
                output = model.generate(
                    input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                    do_sample=False, use_cache=True, eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )
                generated = output[0, ids.shape[1]:].cpu().tolist()
                records.append({**item, "generated_ids": generated,
                                "text": tokenizer.decode(generated, skip_special_tokens=True)})
    finally:
        model.config.use_cache = cache
        model.train(was_training)
    return {"max_new_tokens": max_new_tokens, "do_sample": False, "batch_size": 1,
            "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id, "rows": records}


def generate_batch_observations(model, tokenizer, inputs: list[dict], max_new_tokens: int = 64) -> dict:
    """固定development输入真正组成一批；保留padding方式及原始token。"""
    was_training, cache = model.training, model.config.use_cache
    padding_side = tokenizer.padding_side
    try:
        tokenizer.padding_side = "left"
        encoded = tokenizer.pad(
            [{"input_ids": row["input_ids"], "attention_mask": [1] * len(row["input_ids"])}
             for row in inputs],
            padding=True, return_tensors="pt",
        ).to(model.device)
        model.eval()
        model.config.use_cache = True
        with isolated_rng(), torch.no_grad():
            output = model.generate(
                **encoded, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
            )
        generated = output[:, encoded["input_ids"].shape[1]:].cpu().tolist()
        return {
            "max_new_tokens": max_new_tokens, "do_sample": False, "batch_size": len(inputs),
            "input_shape": list(encoded["input_ids"].shape), "padding_side": "left",
            "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id,
            "rows": [{**row, "generated_ids": ids, "text": tokenizer.decode(ids, skip_special_tokens=True)}
                     for row, ids in zip(inputs, generated)],
        }
    finally:
        tokenizer.padding_side = padding_side
        model.config.use_cache = cache
        model.train(was_training)


def checkpoint_files(path: Path) -> dict:
    """只读取本项目自产checkpoint，不加载来自未知来源的pickle。"""
    required = ["adapter_config.json", "adapter_model.safetensors", "trainer_state.json",
                "optimizer.pt", "scheduler.pt", "rng_state.pth"]
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"checkpoint不完整：{path}: {missing}")
    return {name: str(path / name) for name in required}


class TrainingAudit(TrainerCallback):
    """记录状态并通过原生callback控制保存、停止和恢复检查。"""

    def __init__(self, output: Path, stop_after: int | None = None, resume: Path | None = None):
        self.output = output
        self.stop_after = stop_after
        self.resume = resume
        self.checked_resume = False
        self.initial_adapter = None
        self.last_update_changed = None
        self.requested_stop = False
        self.recovery_save_steps = 0
        self.trainer = None
        self.step_seconds = []
        self.peak_bytes = 0
        self.gradient_seen = False
        self.samples_seen = 0
        self.tokens_seen = 0

    def emit(self, record: dict) -> None:
        with (self.output / "steps.jsonl").open("a") as stream:
            stream.write(json.dumps(serial(record), allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self.initial_adapter = adapter_state(model)
        if self.trainer is not None:
            self.trainer.accelerator.log({"execution/start_step": state.global_step}, step=state.global_step)

    def on_step_begin(self, args, state, control, model=None, optimizer=None, lr_scheduler=None, **kwargs):
        if self.resume and not self.checked_resume:
            checkpoint_files(self.resume)
            expected_optimizer = torch.load(self.resume / "optimizer.pt", map_location="cpu", weights_only=True)
            expected_scheduler = torch.load(self.resume / "scheduler.pt", map_location="cpu", weights_only=True)
            expected_rng = torch.load(self.resume / "rng_state.pth", map_location="cpu", weights_only=False)
            expected_step = json.loads((self.resume / "trainer_state.json").read_text())["global_step"]
            actual_optimizer = optimizer.state_dict()
            checks = {
                "global_step": state.global_step == expected_step,
                "optimizer": state_digest(expected_optimizer) == state_digest(actual_optimizer),
                "scheduler": state_digest(expected_scheduler) == state_digest(lr_scheduler.state_dict()),
                "rng": state_digest(expected_rng) == state_digest(rng_state()),
            }
            report = {"checks": checks, "global_step": state.global_step,
                      "optimizer_states": len(actual_optimizer["state"]),
                      "optimizer_sha256": state_digest(actual_optimizer),
                      "scheduler": lr_scheduler.state_dict(),
                      "ignore_data_skip": args.ignore_data_skip,
                      "expected_skipped_samples": expected_step * args.gradient_accumulation_steps * args.per_device_train_batch_size}
            save_record(self.output / "resume_audit.json", report)
            if not all(checks.values()) or args.ignore_data_skip:
                raise ValueError(f"恢复状态不一致：{checks}")
            self.checked_resume = True
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.step_started = time.perf_counter()

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        if not gradients or not bool(torch.stack([torch.isfinite(g).all() for g in gradients]).all()):
            raise FloatingPointError("LoRA梯度缺失或包含非有限值")
        norm = torch.stack([g.detach().float().square().sum() for g in gradients]).sum().sqrt().item()
        self.gradient_seen |= norm > 0
        self.gradient_norm = norm

    def on_step_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            self.peak_bytes = max(self.peak_bytes, torch.cuda.max_memory_allocated())
        elapsed = time.perf_counter() - self.step_started
        self.step_seconds.append(elapsed)
        self.emit({"event": "update", "step": state.global_step, "seconds": elapsed,
                   "gradient_norm_after_clip": getattr(self, "gradient_norm", None),
                   "peak_training_allocated_bytes": self.peak_bytes})
        if (state.global_step == (state.max_steps or args.max_steps)
                or (self.stop_after and state.global_step >= self.stop_after) or self.requested_stop):
            if kwargs.get("model") is not None:
                self.last_update_changed = (
                    state_digest(self.initial_adapter) != state_digest(adapter_state(kwargs["model"]))
                )
            control.should_save = True
            control.should_evaluate = args.eval_strategy.value != "no"
        if self.recovery_save_steps and state.global_step % self.recovery_save_steps == 0:
            control.should_save = True
        if self.requested_stop:
            control.should_save = True
            control.should_evaluate = False
            control.should_training_stop = True
        if self.stop_after and state.global_step >= self.stop_after:
            control.should_training_stop = True
        return control

    def on_save(self, args, state, control, **kwargs):
        checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        checkpoint_files(checkpoint)
        save_record(checkpoint / "checkpoint_ready.json", {"global_step": state.global_step})

    def on_log(self, args, state, control, logs=None, **kwargs):
        for key, value in (logs or {}).items():
            if isinstance(value, (float, int)) and not math.isfinite(value):
                raise FloatingPointError(f"非有限训练指标：{key}={value}")
        self.emit({"event": "metrics", "step": state.global_step, "values": logs or {}})

    def on_train_end(self, args, state, control, model=None, **kwargs):
        exported_changed = state_digest(self.initial_adapter) != state_digest(adapter_state(model))
        changed = self.last_update_changed if self.last_update_changed is not None else exported_changed
        if (not changed or not self.gradient_seen) and not self.requested_stop:
            raise ValueError("未验证到LoRA实际更新")
        if self.resume and not self.checked_resume:
            raise ValueError("没有执行恢复后的更新")
        save_record(self.output / "training_audit.json", {
            "final_step": state.global_step, "adapter_changed": changed, "nonzero_finite_gradient": self.gradient_seen,
            "exported_adapter_changed_from_start": exported_changed,
            "samples_this_attempt": self.samples_seen, "supervised_tokens_this_attempt": self.tokens_seen,
            "update_seconds": self.step_seconds, "update_seconds_sum": sum(self.step_seconds),
            "peak_training_allocated_bytes": self.peak_bytes,
            "timing_scope": "update intervals include first-use compilation, exclude evaluation/checkpoint/generation",
        })
        if self.trainer is not None:
            self.trainer.accelerator.log({"execution/end_step": state.global_step,
                                         "execution/peak_bytes": self.peak_bytes}, step=state.global_step)
