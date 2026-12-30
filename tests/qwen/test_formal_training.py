"""一轮尾批、最佳模型与完整状态分离，以及adapter评估身份。"""

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file
from transformers.trainer_utils import IntervalStrategy

from test_training_checks import make_trainer
from llm_learning.qwen.train import planned_updates
from llm_learning.qwen.training_checks import adapter_state, state_digest
from llm_learning.qwen.evaluation_adapter import adapter_identity
from llm_learning.qwen.response_cache import digest


def test_epoch_tail_and_best_checkpoint_are_separate(tmp_path):
    trainer = make_trainer(tmp_path / "train")
    trainer.train_dataset = trainer.train_dataset.select(range(5))
    trainer.eval_dataset = trainer.train_dataset
    trainer.args.max_steps = -1
    trainer.args.num_train_epochs = 1
    trainer.args.gradient_accumulation_steps = 2
    trainer.args.eval_strategy = IntervalStrategy.STEPS
    trainer.args.eval_steps = 2
    trainer.args.load_best_model_at_end = True
    trainer.args.metric_for_best_model = "eval_loss"
    trainer.args.greater_is_better = False
    # 人为固定验证分数，让第2步被选中；仅测试选择和保存，不当作模型成绩。
    trainer.evaluate = lambda **kwargs: {"eval_loss": 0.1 if trainer.state.global_step == 2 else 0.5}
    assert planned_updates(trainer.args, 5) == 3
    trainer.train()
    assert trainer.state.global_step == trainer.state.max_steps == 3
    assert trainer.audit.samples_seen == 5
    assert trainer.state.best_model_checkpoint.endswith("checkpoint-2")
    selected = load_file(str(tmp_path / "train/checkpoint-2/adapter_model.safetensors"))
    final = load_file(str(tmp_path / "train/checkpoint-3/adapter_model.safetensors"))
    assert state_digest(adapter_state(trainer.model)) == state_digest(selected)
    assert state_digest(final) != state_digest(selected)
    assert (tmp_path / "train/checkpoint-3/optimizer.pt").is_file()


def test_formal_budget_and_guards():
    args = SimpleNamespace(max_steps=-1, num_train_epochs=1, dataloader_drop_last=False,
                           per_device_train_batch_size=1, gradient_accumulation_steps=16)
    assert planned_updates(args, 6973) == 436
    args.dataloader_drop_last = True
    with pytest.raises(ValueError):
        planned_updates(args, 6973)


def test_adapter_identity_changes_with_weights_and_rejects_wrong_base(tmp_path):
    def write(name, value):
        (tmp_path / name).write_text(json.dumps(value))
    config = {"model_dir": str(tmp_path / "base"), "model_revision": "fixed"}
    write("run.json", {"model": {"model_name_or_path": config["model_dir"], "model_revision": "fixed"},
                       "training": {"load_best_model_at_end": True}})
    write("training_completed.json", {"status": "training_complete", "global_step": 3})
    write("adapter_config.json", {"base_model_name_or_path": config["model_dir"], "revision": "fixed"})
    write("adapter_digest.json", {"sha256": "tensor-hash"})
    write("selection.json", {"adapter_sha256": "tensor-hash"})
    (tmp_path / "adapter_model.safetensors").write_bytes(b"fixture-one")
    first = adapter_identity(str(tmp_path), config)
    (tmp_path / "adapter_model.safetensors").write_bytes(b"fixture-two")
    second = adapter_identity(str(tmp_path), config)
    assert digest(first) != digest(second)
    base_identity = {"config": config}
    sft_identity = deepcopy(base_identity)
    sft_identity["config"]["adapter"] = second
    assert digest(base_identity) != digest(sft_identity)
    with pytest.raises(ValueError, match="revision"):
        adapter_identity(str(tmp_path), dict(config, model_revision="other"))


def test_formal_commands_keep_resume_and_evaluation_separate(tmp_path):
    from llm_learning.qwen.run_9b_formal import commands_for
    commands = commands_for(tmp_path / "formal")
    assert "--max_steps" not in commands["train"]
    assert "--stop_after_steps" not in commands["train"]
    assert str(tmp_path / "formal/checkpoint-400") in commands["resume"]
    assert commands["resume"][-2:] == ["--stop_after_steps", "404"]
    assert str(tmp_path / "formal-resume-check") in commands["resume"]
    assert commands["evaluate"][commands["evaluate"].index("--adapter-dir") + 1] == str(tmp_path / "formal")
    assert "--adaptive-scoring" in commands["evaluate"]
    assert "--development" in commands["reload"]


def test_development_settings_restore_redacted_special_tokens(tmp_path):
    from llm_learning.qwen.check_adapter import development_settings
    run = {"training": {"use_cpu": True, "bf16": False,
                        "eos_token": "<EOS_TOKEN>", "pad_token": "<PAD_TOKEN>"}}
    tokenizer = SimpleNamespace(eos_token="<|im_end|>", pad_token="<|endoftext|>")
    args = development_settings(run, tmp_path, tokenizer)
    assert args.eos_token == tokenizer.eos_token
    assert args.pad_token == tokenizer.pad_token
    assert run["training"]["eos_token"] == "<EOS_TOKEN>"


def test_native_development_evaluation_without_training(tmp_path, monkeypatch):
    from llm_learning.qwen import train
    from llm_learning.qwen.check_adapter import evaluate_development
    source = make_trainer(tmp_path / "source")
    tokenizer = source.processing_class
    prepared = {"train": source.train_dataset, "development": source.train_dataset.select(range(2))}
    monkeypatch.setattr(train, "prepare_inputs", lambda *args: (tokenizer, prepared, [], {}))
    run = {"training": source.args.to_dict(), "script": {}, "model": {"model_name_or_path": "fixture"}}
    before = state_digest(adapter_state(source.model))
    metrics, rows = evaluate_development(run, tmp_path / "check", tokenizer, source.model)
    assert rows == 2
    assert metrics["eval_loss"] > 0
    assert state_digest(adapter_state(source.model)) == before
    assert source.state.global_step == 0


def test_lighteval_native_model_keeps_adapter(tmp_path, monkeypatch):
    from peft import PeftModel
    from lighteval.models.transformers.transformers_model import TransformersModelConfig
    from llm_learning.qwen.evaluation_adapter import attach_adapter
    from llm_learning.qwen.response_cache import DurableTransformersModel
    source = make_trainer(tmp_path / "source")
    source.model.eval()
    with torch.no_grad():
        for name, parameter in source.model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.3)
    ids = torch.tensor([[1, 3, 4, 2]])
    with torch.no_grad():
        expected = source.model(ids).logits
        with source.model.disable_adapter():
            base = source.model(ids).logits
    monkeypatch.setattr(PeftModel, "from_pretrained", lambda *a, **kw: source.model)
    native = attach_adapter(source.model.get_base_model(), {
        "directory": "fixture", "tensor_sha256": state_digest(adapter_state(source.model)),
    })
    with torch.no_grad():
        torch.testing.assert_close(native(ids).logits, expected, rtol=0, atol=0)
    assert not torch.allclose(expected, base)
    assert any("lora_B" in name for name, _ in native.named_parameters())
    token_path = tmp_path / "tokenizer"
    source.processing_class.save_pretrained(token_path)
    native.config._name_or_path = str(token_path)
    monkeypatch.setattr(TransformersModelConfig, "get_model_sha", lambda self: "fixture")
    config = TransformersModelConfig(model_name=str(token_path), tokenizer=str(token_path),
                                     device="cpu", max_length=16, batch_size=1)
    grad_enabled = torch.is_grad_enabled()
    try:
        wrapped = DurableTransformersModel.from_model(native, config=config)
        assert wrapped.model is native
    finally:
        torch.set_grad_enabled(grad_enabled)


def test_resume_updates_count_even_when_best_model_is_unchanged(tmp_path):
    def configure(trainer):
        trainer.train_dataset = trainer.train_dataset.select(range(5))
        trainer.eval_dataset = trainer.train_dataset
        trainer.args.max_steps = -1
        trainer.args.num_train_epochs = 1
        trainer.args.gradient_accumulation_steps = 2
        trainer.args.eval_strategy = IntervalStrategy.STEPS
        trainer.args.eval_steps = 2
        trainer.args.load_best_model_at_end = True
        trainer.args.metric_for_best_model = "eval_loss"
        trainer.args.greater_is_better = False
        trainer.evaluate = lambda **kwargs: {"eval_loss": 0.1 if trainer.state.global_step == 2 else 0.5}
        return trainer
    first = configure(make_trainer(tmp_path / "first"))
    first.train()
    checkpoint = tmp_path / "first/checkpoint-2"
    resumed = configure(make_trainer(tmp_path / "resumed", resume=checkpoint))
    resumed.train(resume_from_checkpoint=str(checkpoint))
    report = json.loads((tmp_path / "resumed/training_audit.json").read_text())
    assert resumed.state.global_step == 3
    assert report["adapter_changed"]
    assert report["exported_adapter_changed_from_start"] is False
    assert all(json.loads((tmp_path / "resumed/resume_audit.json").read_text())["checks"].values())
