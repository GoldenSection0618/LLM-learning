"""用极小CPU模型验证原生停止/恢复/合并；正式2B由用户运行。"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast, TrainerControl, TrainerState, set_seed
from trl import SFTConfig

from llm_learning.qwen.check_adapter import compare_logits
from llm_learning.qwen.run_2b_development import build_commands, dry_command
from llm_learning.qwen.train import AuditedSFTTrainer, validate_controls
from llm_learning.qwen.training_checks import (
    TrainingAudit, adapter_state, rng_state, isolated_rng, parameter_report, state_digest,
)


class ParamWrapper(torch.nn.Module):
    """模拟PEFT参数型LoRA命名，不加载真实大模型。"""

    def __init__(self, parameter_name):
        super().__init__()
        self.parameter_name = parameter_name
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(3, 2, bias=False)})
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 4, bias=False)})


class ParameterTargetModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = torch.nn.ModuleList([ParamWrapper("gate_up_proj"), ParamWrapper("down_proj")])
        self.peft_config = {"default": SimpleNamespace(target_parameters=[
            "mlp.experts.gate_up_proj", "mlp.experts.down_proj",
        ])}
        self.config = SimpleNamespace(_attn_implementation="sdpa")


def make_trainer(path, stop=None, resume=None):
    set_seed(42)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<pad>": 0, "<bos>": 1, "<eos>": 2, "a": 3}, unk_token="a")),
        pad_token="<pad>", bos_token="<bos>", eos_token="<eos>",
    )
    model = GPT2LMHeadModel(GPT2Config(vocab_size=16, n_positions=16, n_embd=8, n_layer=1,
                                     n_head=2, pad_token_id=0, eos_token_id=2, bos_token_id=1))
    dataset = Dataset.from_dict({
        "input_ids": [[1, 3, 4 + i % 4, 5 + i % 3, 2] for i in range(12)],
        "completion_mask": [[0, 0, 1, 1, 1]] * 12,
    })
    args = SFTConfig(
        output_dir=str(path), use_cpu=True, bf16=False, max_steps=4, warmup_steps=1,
        learning_rate=0.01, per_device_train_batch_size=1, gradient_accumulation_steps=1,
        save_steps=2, logging_steps=1, report_to="none", max_length=16, shuffle_dataset=False,
        dataloader_pin_memory=False, completion_only_loss=True, seed=42, data_seed=42,
    )
    callback = TrainingAudit(path, stop, resume)
    trainer = AuditedSFTTrainer(
        model=model, args=args, processing_class=tokenizer, train_dataset=dataset,
        peft_config=LoraConfig(r=2, lora_alpha=4, lora_dropout=0.1, target_modules=["c_attn"],
                               task_type="CAUSAL_LM"), callbacks=[callback],
    )
    callback.trainer = trainer
    trainer.audit = callback
    return trainer


def test_cpu_native_resume_matches_uninterrupted(tmp_path):
    reference = make_trainer(tmp_path / "reference")
    reference.train()
    first = make_trainer(tmp_path / "first", stop=2)
    first.train()
    assert first.state.global_step == 2
    resumed = make_trainer(tmp_path / "resumed", resume=tmp_path / "first/checkpoint-2")
    resumed.train(resume_from_checkpoint=str(tmp_path / "first/checkpoint-2"))
    assert resumed.state.global_step == 4
    for name, value in adapter_state(reference.model).items():
        torch.testing.assert_close(value, adapter_state(resumed.model)[name], rtol=0, atol=0)
    # 对同一模型做原生PEFT合并，不手工替代实现。
    resumed.model.eval()
    ids = torch.tensor([[1, 3, 4, 2]])
    with torch.no_grad():
        before = resumed.model(ids).logits
        merged = resumed.model.merge_and_unload(safe_merge=True)
        after = merged(ids).logits
    torch.testing.assert_close(before, after, rtol=1e-5, atol=1e-6)


def test_stop32_and_schedule36(tmp_path):
    from transformers import get_linear_schedule_with_warmup
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.AdamW([parameter], lr=2e-5)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=2, num_training_steps=36)
    for _ in range(32):
        optimizer.step()
        scheduler.step()
    assert scheduler.get_last_lr()[0] > 0
    audit = TrainingAudit(tmp_path, stop_after=32)
    audit.step_started = __import__("time").perf_counter()
    control = audit.on_step_end(SimpleNamespace(max_steps=36, eval_strategy=SimpleNamespace(value="steps")),
                               TrainerState(global_step=32), TrainerControl())
    assert control.should_training_stop and control.should_save
    for _ in range(4):
        optimizer.step()
        scheduler.step()
    assert scheduler.get_last_lr()[0] == 0


def test_serial_rng_and_overwrite_guard(tmp_path):
    before = state_digest(rng_state())
    with isolated_rng():
        torch.rand(4)
        __import__("random").random()
    assert state_digest(rng_state()) == before
    script = SimpleNamespace(stop_after_steps=32, resume_checkpoint=None, development_limit=16, training_limit=0)
    args = SimpleNamespace(output_dir=str(tmp_path), world_size=1, max_steps=36,
                           save_only_model=False, save_total_limit=None)
    with pytest.raises(FileExistsError):
        validate_controls(script, args)
    values = [torch.tensor([1., 2.])]
    assert compare_logits(values, values)["passed"]
    assert not compare_logits(values, [torch.tensor([2., 4.])])["passed"]


def test_checkpoint_retention_limit_is_validated(tmp_path):
    script = SimpleNamespace(
        stop_after_steps=None, resume_checkpoint=None, development_limit=16,
        training_limit=0, recovery_save_steps=25,
    )
    valid = SimpleNamespace(
        output_dir=str(tmp_path / "valid"), world_size=1, max_steps=36,
        save_only_model=False, save_total_limit=2,
    )
    validate_controls(script, valid)
    invalid = SimpleNamespace(
        output_dir=str(tmp_path / "invalid"), world_size=1, max_steps=36,
        save_only_model=False, save_total_limit=0,
    )
    with pytest.raises(ValueError, match="save_total_limit"):
        validate_controls(script, invalid)


def test_parameter_report_accepts_moe_parameter_targets():
    model = ParameterTargetModel()
    report = parameter_report(model, [], ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"])
    assert report["trainable_numel"] == sum(parameter.numel() for parameter in model.parameters())
    assert report["target_parameter_wrappers"] == ["down_proj", "gate_up_proj"]


def test_accelerate_native_tensorboard_tracker(tmp_path):
    from accelerate import Accelerator
    from accelerate.tracking import TensorBoardTracker
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    accelerator = Accelerator(cpu=True)
    tracker = TensorBoardTracker("execution", logging_dir=str(tmp_path))
    accelerator.log_with.append(tracker)
    accelerator.init_trackers("execution", config={"steps": 4})
    accelerator.log({"execution/step": 2}, step=2)
    accelerator.end_training()
    accumulator = EventAccumulator(str(tmp_path / "execution")).Reload()
    assert accumulator.Scalars("execution/step")[0].value == 2


def test_commands_preserve_schedule_and_defer_resume_artifacts(tmp_path):
    commands = build_commands(tmp_path)
    assert len(commands) == 4
    assert "--stop_after_steps" in commands[0][1]
    assert "--stop_after_steps" not in commands[2][1]
    assert str(tmp_path / "train/checkpoint-32") in commands[2][1]
    assert dry_command(commands[0][1])[-1] == "--dry_run"
    smoke = build_commands(tmp_path, smoke=True)
    assert "--training_limit" in smoke[0][1]
    assert "--merge" in smoke[-1][1]
