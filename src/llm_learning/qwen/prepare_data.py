"""下载固定版本公开数据，校验文件，并复用阶段 8 的划分。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from datasets import DatasetDict, load_dataset
from huggingface_hub import HfApi, hf_hub_download



PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = PROJECT_ROOT / "docs/stages/10_qwen_post_training/configs"
DATA_DIR = PROJECT_ROOT / "data/qwen/stage10"


def read_json(path: Path) -> dict:
    """读取 UTF-8 JSON。"""
    return json.loads(path.read_text(encoding="utf-8"))


def write_new_json(path: Path, value: dict) -> None:
    """只创建新记录，避免覆盖已有证据。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def selected_file(key: str, name: str) -> bool:
    """只下载本阶段所需配置和数据文件。"""
    if name == "README.md":
        return True
    if key == "gsm8k":
        return name.startswith("main/") and name.endswith(".parquet")
    if key == "math_500":
        return name == "test.jsonl"
    if key == "ifeval":
        return name == "ifeval_input_data.jsonl"
    if key == "mmlu":
        return name.endswith(".parquet") and not name.startswith("all/")
    return name.startswith("multiple_choice/") and name.endswith(".parquet")


def validate_split(manifest: dict) -> None:
    """检查既有 row ID 的数量、互斥性和覆盖范围，不重新划分。"""
    train = manifest["training_row_ids"]
    development = manifest["development_row_ids"]
    assert len(train) == len(set(train)) == 6973
    assert len(development) == len(set(development)) == 500
    assert not set(train).intersection(development)
    assert set(train).union(development) == set(range(7473))


def prepare(dry_run: bool) -> None:
    """先预览下载范围，再准备固定数据与来源记录。"""
    config = read_json(CONFIG_DIR / "data.json")
    sources = {key: config[key] for key in ("gsm8k", "math_500")}
    sources.update({key: value for key, value in config["regression"].items() if isinstance(value, dict)})
    split_path = PROJECT_ROOT / config["gsm8k"]["split_manifest"]
    split_manifest = read_json(split_path)
    validate_split(split_manifest)
    if (DATA_DIR / "sources.json").exists():
        raise FileExistsError("本次准备目录已有结果；不覆盖既有数据。")
    api = HfApi()
    resolved = {}
    for key, source in sources.items():
        info = api.dataset_info(source["dataset_id"], revision=source["revision"], files_metadata=True)
        files = [item for item in info.siblings if selected_file(key, item.rfilename)]
        resolved[key] = (info, files)
        print(json.dumps({"dataset": key, "revision": info.sha, "files": len(files), "bytes": sum(item.size for item in files)}, ensure_ascii=False), flush=True)
    print(f"输出目录：{DATA_DIR}；dry_run={dry_run}", flush=True)
    if dry_run:
        return
    records = {}
    for key, (info, files) in resolved.items():
        checks = []
        for item in files:
            path = Path(hf_hub_download(info.id, item.rfilename, repo_type="dataset", revision=info.sha))
            contents = path.read_bytes()
            digest = hashlib.sha256(contents).hexdigest()
            assert len(contents) == item.size
            if item.lfs is not None:
                assert digest == item.lfs.sha256, item.rfilename
                verification = "official_lfs_sha256"
            else:
                blob = b"blob " + str(len(contents)).encode() + b"\0" + contents
                assert hashlib.sha1(blob).hexdigest() == item.blob_id, item.rfilename
                verification = "official_git_blob_sha1_and_local_sha256"
            checks.append({"file": item.rfilename, "bytes": item.size, "sha256": digest, "verification": verification})
        records[key] = {"dataset_id": info.id, "revision": info.sha, "files": checks}
        print(f"文件校验完成：{key}", flush=True)
    source = records["gsm8k"]
    dataset = load_dataset(source["dataset_id"], "main", revision=source["revision"])
    assert len(dataset["train"]) == 7473 and len(dataset["test"]) == 1319
    fingerprint = dataset["train"]._fingerprint
    if fingerprint != split_manifest["dataset_fingerprint"]:
        raise ValueError(f"GSM8K fingerprint 不同：实际 {fingerprint}，清单 {split_manifest['dataset_fingerprint']}。保留下载缓存，停止划分。")
    split = DatasetDict({
        "train": dataset["train"].select(split_manifest["training_row_ids"]),
        "development": dataset["train"].select(split_manifest["development_row_ids"]),
        "test": dataset["test"],
    })
    # 保留来源和固定划分证据；训练时在内存中转换，不保存项目数据副本。
    records["split"] = {
        "manifest": str(split_path.relative_to(PROJECT_ROOT)),
        "sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "source_fingerprint": fingerprint,
        "rows": {key: len(value) for key, value in split.items()},
        "fingerprints": {key: value._fingerprint for key, value in split.items()},
    }
    write_new_json(DATA_DIR / "sources.json", records)


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    prepare(args.dry_run)


if __name__ == "__main__":
    main()
