"""用PEFT原生接口检查adapter重载及同精度合并。"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import ModelConfig, get_quantization_config

from llm_learning.qwen.prepare_data import read_json
from llm_learning.qwen.training_checks import (
    adapter_state, generate_observations, generate_batch_observations, save_record, state_digest,
)


def load_adapter_model(run: dict, adapter: Path, quantized: bool):
    """同一模型revision；只有明确的BF16合并分支不量化。"""
    config = ModelConfig(**run["model"])
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name_or_path, revision=config.model_revision, local_files_only=True,
        dtype=torch.bfloat16, device_map={"": 0}, attn_implementation=config.attn_implementation,
        quantization_config=get_quantization_config(config) if quantized else None,
    )
    model = PeftModel.from_pretrained(model, adapter, autocast_adapter_dtype=False)
    model.eval()
    return model


def last_logits(model, observations: list[dict]) -> list[torch.Tensor]:
    """固定短前缀最后位置的完整词表分数，不保存无用的全序列大Tensor。"""
    results = []
    with torch.no_grad():
        for row in observations:
            ids = torch.tensor([row["input_ids"][:128]], device=model.device)
            outputs = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                            use_cache=False, logits_to_keep=1)
            results.append(outputs.logits[:, -1].float().cpu())
    return results


def compare_logits(before: list[torch.Tensor], after: list[torch.Tensor]) -> dict:
    """容差在执行前固定；不能根据结果调整。"""
    if len(before) != len(after) or not before:
        raise ValueError("比较输入数量不一致")
    records = []
    for left, right in zip(before, after):
        if left.shape != right.shape or not torch.isfinite(right).all() or not torch.isfinite(left).all():
            raise ValueError("合并输出shape错误或非有限")
        difference = right - left
        relative = (difference.norm() / left.norm().clamp_min(1e-12)).item()
        records.append({"max_absolute": difference.abs().max().item(),
                        "mean_absolute": difference.abs().mean().item(), "relative_l2": relative})
    return {"relative_l2_limit": 0.02, "rows": records,
            "passed": all(row["relative_l2"] <= 0.02 for row in records)}


def development_settings(run: dict, output: Path, tokenizer):
    """TrainingArguments.to_dict会脱敏token字段；从自产tokenizer恢复真实特殊符号。"""
    from trl import SFTConfig
    settings = dict(
        run["training"], output_dir=str(output / "development"),
        logging_dir=str(output / "development/tensorboard"), report_to=[],
        eos_token=tokenizer.eos_token, pad_token=tokenizer.pad_token,
    )
    return SFTConfig(**settings)


def evaluate_development(run: dict, output: Path, tokenizer, model) -> tuple[dict, int]:
    """复用原生TRL评估；该版本构造器仍要求train_dataset，但不会调用train。"""
    from types import SimpleNamespace
    from trl import SFTTrainer
    from llm_learning.qwen.train import prepare_inputs

    training_args = development_settings(run, output, tokenizer)
    _, prepared, _, _ = prepare_inputs(
        SimpleNamespace(**run["script"]), training_args, ModelConfig(**run["model"]),
    )
    model.config.use_cache = False
    trainer = SFTTrainer(
        model=model, args=training_args, processing_class=tokenizer,
        train_dataset=prepared["train"], eval_dataset=prepared["development"],
    )
    return trainer.evaluate(), len(prepared["development"])


def main() -> None:
    """重载检查失败保留证据并退出，不创建completed标记。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--development", action="store_true", help="原生TRL重算训练时固定development的loss")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    run = read_json(args.training_dir / "run.json")
    completion = read_json(args.training_dir / "training_completed.json")
    observations = read_json(args.training_dir / "observations.json")
    reference = read_json(args.training_dir / "generation_after.json")
    expected_hash = read_json(args.training_dir / "adapter_digest.json")["sha256"]
    saved = load_file(str(args.training_dir / "adapter_model.safetensors"), device="cpu")
    if state_digest(saved) != expected_hash:
        raise ValueError("保存的adapter与训练结束时不一致")
    print(json.dumps({"training_dir": str(args.training_dir), "step": completion["global_step"],
                      "output_dir": str(args.output_dir), "merge": args.merge, "dry_run": args.dry_run}), flush=True)
    if args.dry_run:
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(args.training_dir, local_files_only=True)
    model = load_adapter_model(run, args.training_dir, quantized=True)
    weights_match = state_digest(adapter_state(model)) == expected_hash
    generated = generate_observations(model, tokenizer, observations["inputs"], observations["max_new_tokens"])
    tokens_match = generated == reference
    save_record(args.output_dir / "reload.json", {
        "adapter_tensor_match": weights_match, "generation_match": tokens_match,
        "reference": reference, "reloaded": generated,
    })
    if not weights_match or not tokens_match:
        raise ValueError("重载权重或生成不一致，证据已保存；暂停验收")
    batch_reference = args.training_dir / "generation_after_batch.json"
    if batch_reference.exists():
        generated_batch = generate_batch_observations(
            model, tokenizer, observations["inputs"], observations["max_new_tokens"],
        )
        batch_match = generated_batch == read_json(batch_reference)
        save_record(args.output_dir / "batch_reload.json", {
            "match": batch_match, "reloaded": generated_batch,
        })
        if not batch_match:
            raise ValueError("固定development批量生成重载不一致")
    if args.development:
        metrics, development_rows = evaluate_development(run, args.output_dir, tokenizer, model)
        reference_loss = read_json(args.training_dir / "selection.json")["selected_development"]["eval_loss"]
        error = abs(metrics["eval_loss"] - reference_loss)
        save_record(args.output_dir / "development.json", {
            "rows": development_rows, "metrics": metrics,
            "reference_loss": reference_loss, "absolute_difference": error,
            "absolute_tolerance": 1e-5, "passed": error <= 1e-5,
        })
        if error > 1e-5:
            raise ValueError("所选adapter重载后的development loss不一致")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if args.merge:
        model = load_adapter_model(run, args.training_dir, quantized=False)
        before = last_logits(model, observations["inputs"])
        before_generation = generate_observations(model, tokenizer, observations["inputs"], observations["max_new_tokens"])
        merged = model.merge_and_unload(safe_merge=True)
        after = last_logits(merged, observations["inputs"])
        comparison = compare_logits(before, after)
        comparison["remaining_lora_parameters"] = [name for name, _ in merged.named_parameters() if "lora_" in name]
        comparison["before_generation"] = before_generation
        comparison["after_generation"] = generate_observations(
            merged, tokenizer, observations["inputs"], observations["max_new_tokens"],
        )
        comparison["scope"] = "same BF16 base; last-position logits of each prefix truncated to at most 128 tokens"
        save_record(args.output_dir / "merge.json", comparison)
        if not comparison["passed"] or comparison["remaining_lora_parameters"]:
            raise ValueError("合并检查失败，保留证据，不放宽容差")
    save_record(args.output_dir / "completed.json", {
        "step": completion["global_step"], "reload_passed": True, "merge_passed": args.merge,
        "development_checked": args.development,
        "training_dir": str(args.training_dir.resolve()),
    })


if __name__ == "__main__":
    main()
