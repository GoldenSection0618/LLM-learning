"""收尾只读汇总的边界测试；使用小型自产记录，不运行模型。"""

from copy import deepcopy

import pytest

from llm_learning.qwen import summarize_stage10 as summary
from llm_learning.qwen.prepare_data import write_new_json
from llm_learning.qwen.response_cache import digest


def test_conditions_allow_adapter_but_not_prompt_change():
    base = {
        "config": {"batch_size": 96, "use_chat_template": False},
        "versions": {"lighteval": "0.9.2"}, "source_sha256": {"evaluate.py": "old"},
        "smoke_only": False,
    }
    sft = deepcopy(base)
    sft["config"]["adapter"] = {"directory": "selected"}
    sft["source_sha256"]["evaluate.py"] = "new"
    assert summary.compare_conditions(base, sft)["adapter"]["directory"] == "selected"
    sft["config"]["use_chat_template"] = True
    with pytest.raises(ValueError, match="配置不同"):
        summary.compare_conditions(base, sft)


def test_results_must_be_unique(tmp_path):
    with pytest.raises(ValueError):
        summary.unique_file([])
    with pytest.raises(ValueError):
        summary.unique_file([tmp_path / "old.json", tmp_path / "new.json"])


def test_percentage_points_keep_sign():
    base = {task: {"rows": 10, "scores": {metric: 0.8 for metric in metrics}}
            for task, metrics in summary.METRICS.items()}
    sft = deepcopy(base)
    sft["gsm8k"]["scores"]["extractive_match"] = 0.82
    sft["math_500"]["scores"]["math_pass@1:1_samples"] = 0.77
    rows = summary.comparison_rows(base, sft)
    assert rows[0]["delta_percentage_points"] == pytest.approx(2)
    assert rows[1]["delta_percentage_points"] == pytest.approx(-3)


def test_cache_integrity_and_missing_batch(tmp_path):
    identity = {"run": "fixed", "task": "gsm8k"}
    plan = {"identity": identity, "request_count": 1, "batch_size": 96}
    directory = tmp_path / "greedy_until"
    write_new_json(directory / "plan.json", plan)
    with pytest.raises(ValueError, match="缺批"):
        summary.audit_cache(tmp_path, identity)
    requests = [{"task_name": "gsm8k", "sample_index": 0, "request_index": 0}]
    payload = {"requests": requests, "responses": [{}],
               "key": digest({"plan": digest(plan), "requests": requests, "batch": 0})}
    write_new_json(directory / "batch-000000.json", {"payload": payload, "sha256": digest(payload)})
    assert summary.audit_cache(tmp_path, identity)["requests"] == 1
    with pytest.raises(ValueError, match="其他运行"):
        summary.audit_cache(tmp_path, {"run": "other"})
    with pytest.raises(ValueError, match="缺批"):
        write_new_json(directory / "batch-000001.json", {})
        summary.audit_cache(tmp_path, identity)


def test_incomplete_run_is_not_a_report(tmp_path):
    identity = {"config": {}}
    write_new_json(tmp_path / "run.json", {"identity": identity, "identity_sha256": digest(identity)})
    with pytest.raises(FileNotFoundError):
        summary.effective_identity(tmp_path)


def test_wrong_adapter_directory_is_rejected(monkeypatch):
    monkeypatch.setattr(summary, "read_json", lambda _: {"training_dir": "/formal/selected"})
    with pytest.raises(ValueError, match="不是正式"):
        summary.asset_index({"directory": "/formal/resume-check"})


def test_missing_metric_is_rejected(tmp_path):
    write_new_json(tmp_path / "completed.json", {"tasks": list(summary.METRICS)})
    write_new_json(tmp_path / "gsm8k/completed.json", {"rows": 1})
    write_new_json(tmp_path / "gsm8k/results/results_fixture.json", {"results": {"all": {}}})
    identity = {"config": {"tasks": {"gsm8k": {"expected_rows": 1}}}}
    with pytest.raises(ValueError, match="指标缺失"):
        summary.collect(tmp_path, identity, "run")


def test_capacity_index_checks_retained_four_step_result(tmp_path, monkeypatch):
    monkeypatch.setattr(summary, "CAPACITY", tmp_path)
    write_new_json(tmp_path / "training_completed.json", {"status": "training_complete", "global_step": 4})
    write_new_json(tmp_path / "training_audit.json", {
        "final_step": 4, "adapter_changed": True, "nonzero_finite_gradient": True,
        "supervised_tokens_this_attempt": 421, "peak_training_allocated_bytes": 10,
    })
    write_new_json(tmp_path / "model.json", {
        "trainable_numel": 230686720, "all_other_parameters_frozen": True,
    })
    write_new_json(tmp_path / "run.json", {"identity": {"gpu": "NVIDIA RTX 6000D"}})
    for step in range(1, 5):
        with (tmp_path / "steps.jsonl").open("a") as stream:
            stream.write(__import__("json").dumps({"event": "update", "step": step}) + "\n")
            stream.write(__import__("json").dumps({"event": "metrics", "step": step,
                                                   "values": {"loss": 1 / step}}) + "\n")
    checkpoint = tmp_path / "checkpoint-4"
    checkpoint.mkdir()
    for name in ("adapter_config.json", "optimizer.pt", "scheduler.pt", "rng_state.pth",
                 "trainer_state.json", "checkpoint_ready.json"):
        (checkpoint / name).write_bytes(b"record")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"same adapter")
    (checkpoint / "adapter_model.safetensors").write_bytes(b"same adapter")
    assert summary.capacity_index()["global_step"] == 4
