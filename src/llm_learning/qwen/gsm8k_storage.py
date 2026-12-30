"""只读HF原始Parquet；固定划分、字段映射与后续预处理留在内存。"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict
from huggingface_hub import hf_hub_download

from llm_learning.qwen.data import gsm8k_to_prompt_completion
from llm_learning.qwen.prepare_data import DATA_DIR, PROJECT_ROOT, read_json, validate_split


DATASET_ID = "openai/gsm8k"


def load_gsm8k_split(source_bundle: dict | None = None) -> DatasetDict:
    """缺少原始缓存时明确失败，不联网下载或创建项目数据副本。"""
    bundle = source_bundle if source_bundle is not None else read_json(DATA_DIR / "sources.json")
    source = bundle["gsm8k"]
    manifest_path = PROJECT_ROOT / "docs/stages/08_distillation/configs/gsm8k_split_v1.json"
    manifest = read_json(manifest_path)
    validate_split(manifest)
    if (source["dataset_id"] != DATASET_ID or len(source["revision"]) != 40
            or not source["revision"].startswith(manifest["dataset_revision"])):
        raise ValueError("GSM8K来源与原划分版本不符")
    if "split" in bundle:
        actual = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if actual != bundle["split"]["sha256"]:
            raise ValueError("原始划分清单摘要发生变化")
    checks = {item["file"]: item for item in source["files"]}
    raw = {}
    for split, expected_rows in (("train", 7473), ("test", 1319)):
        filename = f"main/{split}-00000-of-00001.parquet"
        path = Path(hf_hub_download(
            DATASET_ID, filename, repo_type="dataset", revision=source["revision"],
            local_files_only=True,
        ))
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != checks[filename]["sha256"]:
            raise ValueError(f"原始GSM8K文件摘要不符：{filename}")
        raw[split] = Dataset(pq.read_table(path))
        if len(raw[split]) != expected_rows or raw[split].column_names != ["question", "answer"]:
            raise ValueError(f"GSM8K样本数或字段不符：{split}")
    return DatasetDict({
        "train": raw["train"].select(manifest["training_row_ids"], keep_in_memory=True),
        "development": raw["train"].select(manifest["development_row_ids"], keep_in_memory=True),
        "test": raw["test"],
    })


def load_gsm8k_conversational(dataset_name: str = DATASET_ID) -> DatasetDict:
    """从固定来源在内存中转换训练格式，不接受旧目录路径。"""
    if dataset_name != DATASET_ID:
        raise ValueError(f"本阶段只支持固定GSM8K来源：{dataset_name}")
    raw = load_gsm8k_split()
    return DatasetDict({
        name: raw[name].map(
            gsm8k_to_prompt_completion, remove_columns=raw[name].column_names,
            keep_in_memory=True, load_from_cache_file=False,
        )
        for name in ("train", "development")
    })
