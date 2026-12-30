"""减半只改变micro-batch；用原生小模型验证恢复位置，用模拟进程验证控制器。"""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from torch.utils.data import SequentialSampler

from test_training_checks import make_trainer
from llm_learning.qwen.training_backoff import smaller_batch, validate_resume_identity
from llm_learning.qwen import adaptive_training


def test_batch_identity_is_narrow():
    previous = {"training": {"per_device_train_batch_size": 8, "gradient_accumulation_steps": 2,
                              "learning_rate": 2e-5}, "data": "fixed", "sources": "fixed"}
    current = deepcopy(previous)
    current["training"].update(per_device_train_batch_size=4, gradient_accumulation_steps=4)
    assert validate_resume_identity(previous, current, True)
    with pytest.raises(ValueError):
        validate_resume_identity(previous, current, False)
    current["training"]["learning_rate"] = 1e-4
    with pytest.raises(ValueError):
        validate_resume_identity(previous, current, True)
    assert smaller_batch(16, 1) == (8, 2)
    with pytest.raises(ValueError):
        smaller_batch(1, 16)


def test_native_resume_repartitions_same_sample_prefix(tmp_path):
    def configured(path, batch, stop, resume=None):
        trainer = make_trainer(path, stop=stop, resume=resume)
        trainer.train_dataset = trainer.train_dataset.select([i % 12 for i in range(64)])
        trainer.args.per_device_train_batch_size = batch
        trainer.args.gradient_accumulation_steps = 16 // batch
        trainer._train_batch_size = batch
        trainer._get_train_sampler = lambda dataset=None: SequentialSampler(trainer.train_dataset)
        return trainer
    first = configured(tmp_path / "first", 4, 2)
    first.train()
    assert first.audit.samples_seen == 32
    checkpoint = tmp_path / "first/checkpoint-2"
    resumed = configured(tmp_path / "resumed", 2, 3, checkpoint)
    expected = [resumed.train_dataset[i]["input_ids"] for i in (32, 33)]
    resumed.train(resume_from_checkpoint=str(checkpoint))
    report = json.loads((tmp_path / "resumed/resume_audit.json").read_text())
    actual = json.loads((tmp_path / "resumed/first_training_batch.json").read_text())
    assert all(report["checks"].values())
    assert report["expected_skipped_samples"] == 32
    assert resumed.audit.samples_seen == 16
    assert actual["input_ids"] == expected


def test_requested_stop_saves_native_checkpoint(tmp_path):
    trainer = make_trainer(tmp_path / "stopped")
    trainer.audit.requested_stop = True
    trainer.train()
    assert trainer.state.global_step == 1
    assert (tmp_path / "stopped/checkpoint-1/checkpoint_ready.json").is_file()
    assert (tmp_path / "stopped/checkpoint-1/optimizer.pt").is_file()


def test_controller_restarts_from_ready_checkpoint_only(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text("per_device_train_batch_size: 8\ngradient_accumulation_steps: 2\n")
    monkeypatch.setattr(adaptive_training, "CONFIG", config)
    calls = []
    def run(command, **kwargs):
        if "--dry_run" in command:
            return SimpleNamespace(returncode=0)
        calls.append(command)
        output = Path(command[command.index("--output_dir") + 1])
        output.mkdir(parents=True)
        if len(calls) == 1:
            ready = output / "checkpoint-25"
            ready.mkdir()
            for name in ("adapter_config.json", "adapter_model.safetensors",
                         "optimizer.pt", "scheduler.pt", "rng_state.pth"):
                (ready / name).touch()
            (ready / "trainer_state.json").write_text('{"global_step":25}')
            (ready / "checkpoint_ready.json").write_text('{"global_step":25}')
            (output / "checkpoint-50").mkdir()  # 没有完成标记，不得选择。
            (output / "failure.json").write_text('{"kind":"cuda_oom","last_global_step":49}')
            return SimpleNamespace(returncode=1)
        assert command[command.index("--per_device_train_batch_size") + 1] == "4"
        assert command[command.index("--gradient_accumulation_steps") + 1] == "4"
        assert command[command.index("--resume_checkpoint") + 1].endswith("checkpoint-25")
        (output / "training_completed.json").write_text('{"global_step":436,"status":"training_complete"}')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(adaptive_training.subprocess, "run", run)
    adaptive_training.execute(tmp_path / "run", 8, False, False)
    assert len(calls) == 2
    report = json.loads((tmp_path / "run/completed.json").read_text())
    assert report["final_batch"] == 4


def test_controller_does_not_retry_other_errors(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text("per_device_train_batch_size: 8\ngradient_accumulation_steps: 2\n")
    monkeypatch.setattr(adaptive_training, "CONFIG", config)
    actual = []
    def run(command, **kwargs):
        if "--dry_run" not in command:
            actual.append(command)
            return SimpleNamespace(returncode=1)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(adaptive_training.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="非CUDA OOM"):
        adaptive_training.execute(tmp_path / "run", 8, False, False)
    assert len(actual) == 1


def test_recovery_saves_do_not_add_selection_evaluations(tmp_path):
    from transformers.trainer_utils import IntervalStrategy
    trainer = make_trainer(tmp_path / "recovery")
    trainer.eval_dataset = trainer.train_dataset
    trainer.args.eval_strategy = IntervalStrategy.STEPS
    trainer.args.eval_steps = 2
    trainer.args.load_best_model_at_end = True
    trainer.args.metric_for_best_model = "eval_loss"
    trainer.args.greater_is_better = False
    trainer.audit.recovery_save_steps = 1
    evaluations = []
    def evaluate(**kwargs):
        evaluations.append(trainer.state.global_step)
        metrics = {"eval_loss": 1.0 / trainer.state.global_step}
        # 与原生evaluate一样发送回调，清除should_evaluate；否则测试替身会伪造重复评估。
        trainer.control = trainer.callback_handler.on_evaluate(
            trainer.args, trainer.state, trainer.control, metrics)
        return metrics
    trainer.evaluate = evaluate
    trainer.train()
    assert evaluations == [2, 4]
    assert trainer.state.best_model_checkpoint.endswith("checkpoint-4")
    for step in (1, 2, 3, 4):
        assert (tmp_path / f"recovery/checkpoint-{step}/checkpoint_ready.json").is_file()
