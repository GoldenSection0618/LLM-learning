"""固定源、划分与内存转换。"""

from copy import deepcopy
import hashlib

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from llm_learning.qwen import gsm8k_storage as storage


@pytest.fixture
def local_source(tmp_path, monkeypatch):
    files = {}
    records = []
    for split, count in (("train", 7473), ("test", 1319)):
        filename = f"main/{split}-00000-of-00001.parquet"
        path = tmp_path / f"{split}.parquet"
        pq.write_table(pa.table({"question": [f"{split}-{i}" for i in range(count)],
                                 "answer": [f"answer-{i}" for i in range(count)]}), path)
        files[filename] = path
        records.append({"file": filename, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    source = {"gsm8k": {"dataset_id": storage.DATASET_ID,
                        "revision": "740312add88f781978c0658806c59bc2815b9866", "files": records}}
    def cached(repo, filename, **kwargs):
        assert kwargs["local_files_only"] is True
        return str(files[filename])
    monkeypatch.setattr(storage, "hf_hub_download", cached)
    return source, files


def test_fixed_order_and_conversion_stay_in_memory(local_source, monkeypatch):
    source, _ = local_source
    raw = storage.load_gsm8k_split(source)
    manifest = storage.read_json(storage.PROJECT_ROOT / "docs/stages/08_distillation/configs/gsm8k_split_v1.json")
    assert raw["development"][0]["question"] == f"train-{manifest['development_row_ids'][0]}"
    assert [len(raw[k]) for k in ("train", "development", "test")] == [6973, 500, 1319]
    monkeypatch.setattr(storage, "load_gsm8k_split", lambda: raw)
    result = storage.load_gsm8k_conversational()
    assert result["train"][0]["completion"][0]["content"] == raw["train"][0]["answer"]
    assert all(not rows.cache_files for rows in [*raw.values(), *result.values()])
    with pytest.raises(ValueError, match="只支持"):
        storage.load_gsm8k_conversational("unrelated-directory")


def test_changed_source_or_revision_is_rejected(local_source):
    source, _ = local_source
    bad = deepcopy(source)
    bad["gsm8k"]["files"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="摘要"):
        storage.load_gsm8k_split(bad)
    bad["gsm8k"]["revision"] = "0" * 40
    with pytest.raises(ValueError, match="版本"):
        storage.load_gsm8k_split(bad)


def test_missing_cache_fails_without_download(local_source, monkeypatch):
    source, _ = local_source
    def missing(*args, **kwargs):
        assert kwargs["local_files_only"]
        raise FileNotFoundError("cached source missing")
    monkeypatch.setattr(storage, "hf_hub_download", missing)
    with pytest.raises(FileNotFoundError):
        storage.load_gsm8k_split(source)
