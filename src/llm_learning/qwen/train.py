"""薄启动入口：原生SFTTrainer训练/恢复，callback负责开发验收。"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import signal
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import ModelConfig, ScriptArguments, SFTConfig, SFTTrainer, TrlParser
from trl import get_peft_config, get_quantization_config
from trl.data_utils import truncate_dataset

from llm_learning.qwen.prepare_data import PROJECT_ROOT, read_json
from llm_learning.qwen.gsm8k_storage import load_gsm8k_conversational
from llm_learning.qwen.training_data import with_template_options
from llm_learning.qwen.training_checks import (
    TrainingAudit, adapter_state, checkpoint_files, generate_observations, generate_batch_observations,
    parameter_report, save_record, serial, state_digest,
)


@dataclass
class ProjectArguments(ScriptArguments):
    """仅增加执行控制，不替代框架训练参数。"""

    dry_run: bool = False
    resume_checkpoint: str | None = None
    stop_after_steps: int | None = None
    development_limit: int = 0
    training_limit: int = 0
    observation_count: int = 4
    observation_tokens: int = 64
    chat_template_enable_thinking: bool = False
    allow_batch_change: bool = False
    recovery_save_steps: int = 0


def planned_updates(training, rows: int) -> int:
    """单进程、不丢尾批的预算预览；实际步数仍由Trainer决定。"""
    if training.max_steps > 0:
        return training.max_steps
    if training.num_train_epochs != 1 or training.dataloader_drop_last:
        raise ValueError("按epoch运行目前限定完整一轮、不丢尾批")
    batches = math.ceil(rows / training.per_device_train_batch_size)
    return math.ceil(batches / training.gradient_accumulation_steps)


def validate_controls(script, training, budget: int | None = None) -> None:
    """拒绝覆盖与没有剩余训练步数的恢复。"""
    if Path(training.output_dir).exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{training.output_dir}")
    if training.world_size != 1:
        raise ValueError("此开发入口只支持单进程")
    limit = budget if budget is not None else training.max_steps
    if script.stop_after_steps is not None and (script.stop_after_steps <= 0 or (limit > 0 and script.stop_after_steps >= limit)):
        raise ValueError("stop_after_steps须在0与max_steps之间")
    if script.resume_checkpoint:
        path = Path(script.resume_checkpoint).resolve()
        checkpoint_files(path)
        step = read_json(path / "trainer_state.json")["global_step"]
        if (limit > 0 and step >= limit) or (script.stop_after_steps and step >= script.stop_after_steps):
            raise ValueError("恢复后没有剩余更新步数")
        if training.ignore_data_skip:
            raise ValueError("恢复检查不允许ignore_data_skip")
    if training.save_only_model:
        raise ValueError("恢复实验要求保存完整checkpoint，不能只保存模型参数")
    if training.save_total_limit is not None and training.save_total_limit < 1:
        raise ValueError("save_total_limit 必须是正整数或 null")
    if getattr(script, "recovery_save_steps", 0) < 0:
        raise ValueError("恢复保存间隔不能为负数")
    if script.development_limit < 0 or script.training_limit < 0:
        raise ValueError("样本限制不能为负数")


def prepare_inputs(script, training, model_config):
    """使用原生TRL模板/截断函数；记录截断数量，不另写collator。"""
    dataset = with_template_options(load_gsm8k_conversational(script.dataset_name), script.chat_template_enable_thinking)
    assert len(dataset[script.dataset_train_split]) == 6973
    assert len(dataset[script.dataset_test_split]) == 500
    tokenizer = AutoTokenizer.from_pretrained(model_config.model_name_or_path, local_files_only=True)
    tokenizer.eos_token = training.eos_token
    if tokenizer.eos_token_id is None or tokenizer.pad_token_id is None:
        raise ValueError("tokenizer缺少EOS或padding")
    development = dataset[script.dataset_test_split]
    if script.development_limit:
        development = development.select(range(script.development_limit))
    train = dataset[script.dataset_train_split]
    if script.training_limit:
        train = train.select(range(script.training_limit))
    manifest = read_json(PROJECT_ROOT / "docs/stages/08_distillation/configs/gsm8k_split_v1.json")
    observations = []
    if script.observation_count > len(development):
        raise ValueError("观察题数超过development子集")
    for index in range(script.observation_count):
        item = development[index]
        ids = tokenizer.apply_chat_template(
            item["prompt"], tokenize=True, add_generation_prompt=True, return_dict=False,
            **item["chat_template_kwargs"],
        )
        observations.append({"row_id": manifest["development_row_ids"][index], "input_ids": ids})
    preprocess = copy.copy(training)
    preprocess.max_length = None
    preprocess.shuffle_dataset = False
    report = {}
    prepared = {}
    for name, rows in (("train", train), ("development", development)):
        full = SFTTrainer._prepare_dataset(
            SimpleNamespace(_is_vlm=False), rows, tokenizer, preprocess, False, None, f"sft-{name}",
        )
        lengths = [len(ids) for ids in full["input_ids"]]
        # 继续使用TRL自己的截断函数；完整答案仅在长度预算内才可保留。
        bounded = truncate_dataset(full, training.max_length)
        supervised = [sum(mask[1:]) for mask in bounded["completion_mask"]]
        if not all(count > 0 for count in supervised):
            raise ValueError(f"{name}包含截断后无有效答案的样本；不静默丢弃")
        report[name] = {"rows": len(rows), "fingerprint": rows._fingerprint,
                        "prepared_fingerprint": bounded._fingerprint, "max_original_length": max(lengths),
                        "truncated_rows": sum(length > training.max_length for length in lengths),
                        "minimum_supervised_tokens": min(supervised)}
        prepared[name] = bounded
    report["development_row_ids"] = manifest["development_row_ids"][:len(development)]
    report["template_sha256"] = hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
    return tokenizer, prepared, observations, report


def training_identity(script, training, model_config, data_report) -> dict:
    """恢复只允许目录与执行停止点不同，其余训练条件冻结。"""
    settings = serial(training.to_dict())
    for key in ("output_dir", "logging_dir", "run_name"):
        settings.pop(key, None)
    project = serial(vars(script))
    for key in ("dry_run", "resume_checkpoint", "stop_after_steps", "allow_batch_change"):
        project.pop(key, None)
    sources = [Path(__file__), Path(__file__).with_name("training_checks.py"),
               Path(__file__).with_name("training_backoff.py"),
               Path(__file__).with_name("gsm8k_storage.py"), Path(__file__).with_name("data.py"),
               Path(__file__).with_name("training_data.py"), Path(__file__).with_name("prepare_data.py")]
    return {"training": settings, "project": project, "model": serial(vars(model_config)),
            "data": data_report, "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            "torch_cuda": torch.version.cuda,
            "sources": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
            "versions": {key: importlib.metadata.version(key) for key in
                         ("torch", "transformers", "trl", "peft", "accelerate", "bitsandbytes", "datasets", "flash-linear-attention", "causal-conv1d")}}


class AuditedSFTTrainer(SFTTrainer):
    """只观察首批和计数，其余训练行为完整委托SFTTrainer。"""

    audit: TrainingAudit

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        # PEFT默认重载会把BF16 adapter升为FP32；保持本次训练已冻结的dtype。
        target = model if model is not None else self.model
        dtypes = {name: p.dtype for name, p in target.named_parameters() if p.requires_grad}
        super()._load_from_checkpoint(resume_from_checkpoint, model)
        for name, parameter in target.named_parameters():
            if name in dtypes:
                parameter.data = parameter.data.to(dtypes[name])

    def _load_best_model(self):
        # 最佳checkpoint也由PEFT重载，保持与训练相同的adapter dtype。
        dtypes = {name: p.dtype for name, p in self.model.named_parameters() if p.requires_grad}
        super()._load_best_model()
        for name, parameter in self.model.named_parameters():
            if name in dtypes:
                parameter.data = parameter.data.to(dtypes[name])

    def training_step(self, model, inputs, num_items_in_batch=None):
        labels = inputs["labels"]
        if not bool((labels[:, 1:] != -100).any(dim=1).all()):
            raise ValueError("实际训练batch存在全屏蔽答案")
        if self.audit.samples_seen == 0:
            save_record(self.audit.output / "first_training_batch.json", {
                "global_step_before_update": self.state.global_step,
                "shape": list(inputs["input_ids"].shape),
                "input_ids": inputs["input_ids"], "labels": labels,
                "input_sha256": state_digest(inputs["input_ids"]),
            })
        self.audit.samples_seen += labels.shape[0]
        self.audit.tokens_seen += int((labels[:, 1:] != -100).sum())
        loss = super().training_step(model, inputs, num_items_in_batch)
        if not bool(torch.isfinite(loss).all()):
            raise FloatingPointError("非有限loss")
        return loss


def main() -> None:
    """dry-run只准备数据与核对条件；正式执行交给原生框架。"""
    parser = TrlParser((ProjectArguments, SFTConfig, ModelConfig))
    script, training, model_config = parser.parse_args_and_config()
    validate_controls(script, training)
    tokenizer, prepared, observations, data_report = prepare_inputs(script, training, model_config)
    budget = planned_updates(training, len(prepared["train"]))
    validate_controls(script, training, budget)
    identity = training_identity(script, training, model_config, data_report)
    if script.resume_checkpoint:
        original = read_json(Path(script.resume_checkpoint).parent / "run.json")
        from llm_learning.qwen.training_backoff import validate_resume_identity
        validate_resume_identity(original["identity"], identity, script.allow_batch_change)
    print(json.dumps({"dry_run": script.dry_run, "max_steps": training.max_steps, "planned_updates": budget,
                      "stop_after_steps": script.stop_after_steps, "resume": script.resume_checkpoint,
                      "output": training.output_dir, "data": data_report}, ensure_ascii=False), flush=True)
    if script.dry_run:
        return
    output = Path(training.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    save_record(output / "run.json", {
        "identity": identity, "command": sys.argv, "script": vars(script), "training": training.to_dict(),
        "model": vars(model_config), "planned_updates": budget, "started_at": __import__("time").time(),
    })
    if script.resume_checkpoint:
        save_record(output / "resume_execution.json", {
            "source_checkpoint": str(Path(script.resume_checkpoint).resolve()),
            "source_identity": original["identity"], "current_identity": identity,
            "batch_change_allowed": script.allow_batch_change,
        })
    save_record(output / "observations.json", {"inputs": observations, "max_new_tokens": script.observation_tokens})
    set_seed(training.seed)
    model = AutoModelForCausalLM.from_pretrained(
        model_config.model_name_or_path, revision=model_config.model_revision, local_files_only=True,
        dtype=model_config.dtype, device_map={"": 0}, attn_implementation=model_config.attn_implementation,
        quantization_config=get_quantization_config(model_config),
    )
    model.config.use_cache = False
    audit = TrainingAudit(output, script.stop_after_steps,
                          Path(script.resume_checkpoint) if script.resume_checkpoint else None)
    trainer = AuditedSFTTrainer(
        model=model, args=training, processing_class=tokenizer,
        train_dataset=prepared["train"], eval_dataset=prepared["development"],
        peft_config=get_peft_config(model_config), callbacks=[audit],
    )
    trainer.model.peft_config["default"].revision = model_config.model_revision
    audit.recovery_save_steps = script.recovery_save_steps
    trainer.audit = audit
    audit.trainer = trainer
    trainer.model.print_trainable_parameters()
    save_record(output / "model.json", parameter_report(
        trainer.model, model_config.lora_target_modules, model_config.lora_target_parameters,
    ))
    # 单独记录Accelerate原生tracker最小实践，不重复Trainer每步loss日志。
    from accelerate.tracking import TensorBoardTracker
    tracker = TensorBoardTracker("execution", logging_dir=str(output / "accelerate-tracker"))
    trainer.accelerator.log_with.append(tracker)
    trainer.accelerator.init_trackers("execution", config={"max_steps": training.max_steps, "seed": training.seed})
    if not script.resume_checkpoint:
        save_record(output / "generation_before.json",
                    generate_observations(trainer.model, tokenizer, observations, script.observation_tokens))
        if training.load_best_model_at_end:
            save_record(output / "generation_before_batch.json",
                        generate_batch_observations(trainer.model, tokenizer, observations, script.observation_tokens))
    previous_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda *_: setattr(audit, "requested_stop", True))
    try:
        result = trainer.train(resume_from_checkpoint=script.resume_checkpoint)
    except torch.cuda.OutOfMemoryError as error:
        save_record(output / "failure.json", {
            "kind": "cuda_oom", "scope": "trainer.train", "message": str(error),
            "last_global_step": trainer.state.global_step,
            "micro_batch": training.per_device_train_batch_size,
            "gradient_accumulation_steps": training.gradient_accumulation_steps,
        })
        raise SystemExit(42) from error
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    if audit.requested_stop:
        save_record(output / "interrupted.json", {
            "kind": "saved_at_update_boundary", "global_step": trainer.state.global_step,
            "checkpoint": str((output / f"checkpoint-{trainer.state.global_step}").resolve()),
        })
        raise SystemExit(130)
    trainer.save_model()
    trainer.save_state()
    trainer.log_metrics("train", result.metrics)
    trainer.save_metrics("train", result.metrics)
    final_step = trainer.state.global_step
    expected = script.stop_after_steps or trainer.state.max_steps
    if trainer.state.max_steps != budget:
        raise ValueError("Trainer实际预算与dry-run预览不一致")
    if final_step != expected:
        raise ValueError(f"停止步数不符：{final_step} != {expected}")
    checkpoint_files(output / f"checkpoint-{final_step}")
    exported_digest = state_digest(adapter_state(trainer.model))
    save_record(output / "adapter_digest.json", {"sha256": exported_digest})
    if training.load_best_model_at_end:
        from safetensors.torch import load_file
        best = Path(trainer.state.best_model_checkpoint).resolve()
        checkpoint_files(best)
        if state_digest(load_file(str(best / "adapter_model.safetensors"))) != exported_digest:
            raise ValueError("导出adapter不是原生Trainer选中的checkpoint")
        selected_metrics = trainer.evaluate()
        trainer.save_metrics("selected_development", selected_metrics)
        save_record(output / "selection.json", {
            "metric": training.metric_for_best_model,
            "best_checkpoint": str(best),
            "best_step": read_json(best / "trainer_state.json")["global_step"],
            "best_metric": trainer.state.best_metric,
            "selected_development": selected_metrics,
            "development_rows": len(prepared["development"]),
            "adapter_sha256": exported_digest,
            "final_training_checkpoint": str((output / f"checkpoint-{final_step}").resolve()),
            "purpose": "根目录导出用于评估；恢复只使用包含优化器状态的checkpoint目录",
        })
    save_record(output / "generation_after.json",
                generate_observations(trainer.model, tokenizer, observations, script.observation_tokens))
    if training.load_best_model_at_end:
        save_record(output / "generation_after_batch.json",
                    generate_batch_observations(trainer.model, tokenizer, observations, script.observation_tokens))
    trainer.accelerator.end_training()
    save_record(output / "training_completed.json", {
        "global_step": final_step, "status": "planned_stop" if script.stop_after_steps else "training_complete",
        "checkpoint": str(output / f"checkpoint-{final_step}"),
    })


if __name__ == "__main__":
    main()
