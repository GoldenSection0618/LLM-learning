"""评分拆批只处理显存不足，保持顺序和已有缓存，并限制迁移范围。"""

from copy import deepcopy
import json

import pytest
import torch
from lighteval.models.model_output import LoglikelihoodResponse

from llm_learning.qwen.compare_batch import requests_for
from llm_learning.qwen.evaluate import resume_identity
from llm_learning.qwen.response_cache import ResponseCache, atomic_new_json, digest


def requests():
    return requests_for([{"question": str(i), "answer": "#### 1"} for i in range(8)], 16)


def scores(items):
    return [LoglikelihoodResponse(result=(float(item.sample_index), True)) for item in items]


def test_halving_keeps_order_cache_and_limit_on_resume(tmp_path):
    cache = ResponseCache(tmp_path, {"fixed": True}, 4, 42, adaptive_scoring=True)
    calls = []

    def execute(items):
        calls.append(len(items))
        if len(items) > 2:
            raise torch.cuda.OutOfMemoryError("test")
        return scores(items)

    result = cache.call("loglikelihood", requests(), execute)
    assert calls == [4, 2, 2, 2, 2]
    assert [r.result[0] for r in result] == list(range(8))
    assert cache.scoring_limit == 2
    before = {p.name: p.read_bytes() for p in (tmp_path / "loglikelihood").glob("batch-*.json")}
    resumed = ResponseCache(tmp_path, {"fixed": True}, 4, 42, adaptive_scoring=True)
    resumed.call("loglikelihood", requests(), lambda _: pytest.fail("不应重算"))
    assert resumed.scoring_limit == 2
    assert before == {p.name: p.read_bytes() for p in (tmp_path / "loglikelihood").glob("batch-*.json")}
    records = [json.loads(p.read_text()) for p in (tmp_path / "loglikelihood").glob("batch-*.json")]
    assert all(r["payload"]["scoring_execution"]["limit"] == 2 for r in records)


def test_single_request_oom_and_other_errors_are_not_swallowed(tmp_path):
    cache = ResponseCache(tmp_path, {}, 4, 42, adaptive_scoring=True)
    calls = []

    def oom(items):
        calls.append(len(items))
        raise torch.cuda.OutOfMemoryError("test")

    with pytest.raises(torch.cuda.OutOfMemoryError):
        cache.call("loglikelihood", requests(), oom)
    assert calls == [4, 2, 1]
    assert not list(tmp_path.rglob("batch-*.json"))
    with pytest.raises(ValueError, match="real error"):
        cache.call("loglikelihood", requests(), lambda _: (_ for _ in ()).throw(ValueError("real error")))


def test_generation_does_not_backoff(tmp_path):
    cache = ResponseCache(tmp_path, {}, 4, 42, adaptive_scoring=True)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        cache.call("greedy_until", requests(), lambda _: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("test")))
    assert not list(tmp_path.rglob("*oom-events*"))


def test_recorded_migration_requires_exact_identity(tmp_path):
    old = {"config": {"batch": 96}, "source_sha256": {"code": "old"}}
    new = deepcopy(old)
    new["source_sha256"]["code"] = "new"
    atomic_new_json(tmp_path / "run.json", {"identity": old, "identity_sha256": digest(old)})
    with pytest.raises(ValueError):
        resume_identity(tmp_path, new, True)
    atomic_new_json(tmp_path / "scoring-oom-migration.json", {
        "from_identity_sha256": digest(old), "to_identity_sha256": digest(new), "identity": new,
    })
    assert resume_identity(tmp_path, new, False) == (digest(old), None)
    changed = deepcopy(new)
    changed["config"]["batch"] = 48
    with pytest.raises(ValueError):
        resume_identity(tmp_path, changed, True)

def test_model_record_enum_uses_same_representation_as_saved_json(tmp_path):
    from transformers import BitsAndBytesConfig
    from llm_learning.qwen.response_cache import plain

    current = {"quantization": BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
    ).to_dict()}
    path = tmp_path / "model.json"
    atomic_new_json(path, current)
    saved = json.loads(path.read_text())
    assert saved != current
    assert saved == plain(current)
    changed = deepcopy(current)
    changed["quantization"]["bnb_4bit_use_double_quant"] = False
    assert saved != plain(changed)
