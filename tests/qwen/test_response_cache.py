"""覆盖中断、复用、损坏、配置混用和独立随机状态。"""

import json

import pytest
import torch
from lighteval.models.model_output import GenerativeResponse, LoglikelihoodResponse

from llm_learning.qwen.compare_batch import requests_for
from llm_learning.qwen.response_cache import PlannedInterruption, ResponseCache, atomic_new_json, plain


def sample_requests():
    return requests_for([{"question": f"What is {i} + 1?", "answer": "#### 1"} for i in range(8)], 32)


def fake_generate(requests):
    return [GenerativeResponse(result=[str(torch.rand(1).item())], generated_tokens=[[1, 2]]) for _ in requests]


def test_interrupt_resume_reuses_committed_batch_and_matches_sampling(tmp_path):
    first = ResponseCache(tmp_path / "resume", {"model": "fixed"}, 4, 42, stop_after=1)
    with pytest.raises(PlannedInterruption):
        first.call("generate", sample_requests(), fake_generate)
    committed = tmp_path / "resume/generate/batch-000000.json"
    before = committed.read_bytes()
    resumed = ResponseCache(tmp_path / "resume", {"model": "fixed"}, 4, 42)
    result = resumed.call("generate", sample_requests(), fake_generate)
    reference = ResponseCache(tmp_path / "reference", {"model": "fixed"}, 4, 42)
    uninterrupted = reference.call("generate", sample_requests(), fake_generate)
    assert plain(result) == plain(uninterrupted)
    assert resumed.reused_batches == resumed.computed_batches == 1
    assert committed.read_bytes() == before
    reused = ResponseCache(tmp_path / "resume", {"model": "fixed"}, 4, 42)
    assert plain(reused.call("generate", sample_requests(), lambda _: pytest.fail("不应重新计算"))) == plain(result)


def test_changed_configuration_or_request_is_rejected(tmp_path):
    ResponseCache(tmp_path, {"model": "one"}, 4, 42).call("generate", sample_requests(), fake_generate)
    with pytest.raises(ValueError):
        ResponseCache(tmp_path, {"model": "two"}, 4, 42).call("generate", sample_requests(), fake_generate)
    altered = sample_requests()
    altered[0].context += "changed"
    with pytest.raises(ValueError):
        ResponseCache(tmp_path, {"model": "one"}, 4, 42).call("generate", altered, fake_generate)


def test_corrupt_committed_result_fails_without_recomputation(tmp_path):
    ResponseCache(tmp_path, {}, 4, 42).call("generate", sample_requests(), fake_generate)
    path = tmp_path / "generate/batch-000000.json"
    data = json.loads(path.read_text())
    data["payload"]["responses"][0]["data"]["result"] = ["corrupt"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="校验失败"):
        ResponseCache(tmp_path, {}, 4, 42).call("generate", sample_requests(), lambda _: pytest.fail("不应计算"))


def test_atomic_publish_never_overwrites_and_partial_temp_is_not_committed(tmp_path):
    path = tmp_path / "record.json"
    atomic_new_json(path, {"a": 1})
    with pytest.raises(FileExistsError):
        atomic_new_json(path, {"a": 2})
    assert json.loads(path.read_text()) == {"a": 1}
    folder = tmp_path / "generate"
    folder.mkdir()
    (folder / ".uncommitted-test").write_text('{"broken":')
    cache = ResponseCache(tmp_path, {}, 4, 42)
    cache.call("generate", sample_requests(), fake_generate)
    assert cache.computed_batches == 2


def test_cache_preserves_input_order_and_loglikelihood_tuple(tmp_path):
    requests = sample_requests()
    def execute(items):
        return [LoglikelihoodResponse(result=(float(item.sample_index), True)) for item in items]
    cache = ResponseCache(tmp_path, {}, 4, 42)
    responses = cache.call("loglikelihood", requests, execute)
    assert [response.result for response in responses] == [(float(i), True) for i in range(8)]
    reversed_requests = list(reversed(sample_requests()))
    resumed = ResponseCache(tmp_path, {}, 4, 42)
    reversed_results = resumed.call("loglikelihood", reversed_requests, lambda _: pytest.fail("不能重算"))
    assert [response.result for response in reversed_results] == [(float(i), True) for i in reversed(range(8))]
