"""有限的合并误差诊断：复用PEFT合并、原输入和已保存生成，不重训。"""

import argparse
import copy
import gc
import hashlib
from pathlib import Path

import torch
from peft.tuners.lora.layer import Linear

from llm_learning.qwen.check_adapter import load_adapter_model, last_logits
from llm_learning.qwen.prepare_data import read_json
from llm_learning.qwen.training_checks import adapter_state, save_record, state_digest


def difference(left, right):
    """原始分数、去均值分数及概率分布分别记录，不更改原阈值。"""
    a, b = left.float().reshape(-1), right.float().reshape(-1)
    if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("比较Tensor形状不符或非有限")
    error = b - a
    centered_a, centered_b = a - a.mean(), b - b.mean()
    log_a, log_b = a.log_softmax(0), b.log_softmax(0)
    p, q = log_a.exp(), log_b.exp()
    k = min(10, a.numel())
    a_top, b_top = a.topk(k), b.topk(k)
    return {
        "relative_l2": (error.norm() / a.norm().clamp_min(1e-12)).item(),
        "centered_relative_l2": ((centered_b - centered_a).norm() / centered_a.norm().clamp_min(1e-12)).item(),
        "max_absolute": error.abs().max().item(), "mean_absolute": error.abs().mean().item(),
        "mean_shift": error.mean().item(),
        "probability_total_variation": ((p - q).abs().sum() / 2).item(),
        "kl_before_after": (p * (log_a - log_b)).sum().item(),
        "top1_before": a_top.indices[0].item(), "top1_after": b_top.indices[0].item(),
        "top1_equal": a_top.indices[0].item() == b_top.indices[0].item(),
        "top1_margin_before": (a_top.values[0] - a_top.values[1]).item(),
        "top1_margin_after": (b_top.values[0] - b_top.values[1]).item(),
        "top10_overlap": len(set(a_top.indices.tolist()) & set(b_top.indices.tolist())),
    }


def relative(left, right):
    return ((right.float() - left.float()).norm() / left.float().norm().clamp_min(1e-12)).item()


def layer_audit(module, inputs):
    """同一个局部层的真实输入；所有前向和合并仍使用PEFT原生实现。"""
    inputs = inputs.to(module.get_base_layer().weight.device)
    low = copy.deepcopy(module).eval()
    with torch.no_grad():
        low_before = low(inputs)
        low.merge(safe_merge=True)
        low_after = low(inputs)
        low_error = relative(low_before, low_after)
        high = copy.deepcopy(module).float().eval()
        x = inputs.float()
        high_before = high(x)
        base = high.get_base_layer().weight.detach().clone()
        delta = high.get_delta_weight("default")
        # 只诊断最后写回BF16的舍入；不是另一份合并算法。
        ideal = base + delta
        rounded = ideal.bfloat16().float()
        fraction_lost = (((rounded == base) & (delta != 0)).sum() / (delta != 0).sum().clamp_min(1)).item()
        rounding = relative(delta, rounded - base)
        high.merge(safe_merge=True)
        high_after = high(x)
        report = {
            "input_shape": list(inputs.shape), "weight_shape": list(base.shape),
            "bf16_native_relative_l2": low_error,
            "fp32_native_relative_l2": relative(high_before, high_after),
            "fp32_merged_weight_matches_base_plus_delta": torch.equal(high.get_base_layer().weight, ideal),
            "nonzero_delta_rounded_to_no_weight_change_fraction": fraction_lost,
            "bf16_rounding_error_relative_to_delta": rounding,
            "delta_relative_to_base": (delta.norm() / base.norm().clamp_min(1e-12)).item(),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    training = args.run_dir / "resume"
    run = read_json(training / "run.json")
    inputs = read_json(training / "observations.json")["inputs"]
    old = read_json(args.run_dir / "checks/final/merge.json")
    digest = read_json(training / "adapter_digest.json")["sha256"]
    if len(inputs) != 4:
        raise ValueError("本诊断固定使用原4条输入")
    print({"dry_run": args.dry_run, "inputs": len(inputs), "training": str(training),
           "output": str(args.output_dir), "train_steps": 0, "new_generation": 0}, flush=True)
    if args.dry_run:
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    save_record(args.output_dir / "run.json", {
        "adapter_sha256": digest, "input_sha256": state_digest(inputs), "torch": torch.__version__,
        "tf32": False, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "purpose": "diagnosis only; original checks and 0.02 threshold unchanged",
    })
    model = load_adapter_model(run, training, quantized=False)
    if state_digest(adapter_state(model)) != digest:
        raise ValueError("诊断adapter与训练后保存值不一致")
    modules = {name: mod for name, mod in model.named_modules() if isinstance(mod, Linear)}
    selected = [
        next(name for name in modules if name.endswith(".linear_attn.in_proj_qkv")),
        next(name for name in modules if name.endswith(".self_attn.q_proj")),
        [name for name in modules if name.endswith(".mlp.down_proj")][-1],
    ]
    captured = {}
    hooks = []
    for name in selected:
        def capture(module, values, key=name):
            if key not in captured:
                captured[key] = values[0][:, -8:].detach().cpu().clone()
        hooks.append(modules[name].register_forward_pre_hook(capture))
    before = last_logits(model, inputs)
    for hook in hooks:
        hook.remove()
    repeat = last_logits(model, inputs[:1])
    reports = {name: layer_audit(modules[name], captured[name]) for name in selected}
    save_record(args.output_dir / "layers.json", reports)
    merged = model.merge_and_unload(safe_merge=True)
    after = last_logits(merged, inputs)
    normal = [difference(a, b) for a, b in zip(before, after)]
    save_record(args.output_dir / "native_bf16.json", {
        "repeat_first_input": difference(before[0], repeat[0]), "rows": normal,
        "previous_relative_l2": [row["relative_l2"] for row in old["rows"]],
    })
    del modules, model, merged, captured, hooks
    gc.collect()
    torch.cuda.empty_cache()

    model = load_adapter_model(run, training, quantized=False)
    layers = [module for module in model.modules() if isinstance(module, Linear)]
    with torch.no_grad():
        for layer in layers:
            original_dtype = layer.get_base_layer().weight.dtype
            layer.float()
            layer.merge(safe_merge=True)
            layer.to(original_dtype)
    # 已合并层由PEFT只卸载包装，不重复加增量。
    merged = model.merge_and_unload(safe_merge=True)
    precise = last_logits(merged, inputs)
    improved = [difference(a, b) for a, b in zip(before, precise)]
    save_record(args.output_dir / "fp32_merge_then_bf16.json", {
        "rows_vs_original_unmerged_bf16": improved,
        "passed_original_0_02_limit": all(row["relative_l2"] <= 0.02 for row in improved),
        "scope": "only LoRA target layers merged in FP32 then returned to their original dtype; no other weights cast",
    })
    generation = []
    for left, right in zip(old["before_generation"]["rows"], old["after_generation"]["rows"]):
        a, b = left["generated_ids"], right["generated_ids"]
        common = 0
        for x, y in zip(a, b):
            if x != y:
                break
            common += 1
        generation.append({"row_id": left["row_id"], "equal": a == b, "common_prefix_tokens": common,
                           "before_tokens": len(a), "after_tokens": len(b)})
    save_record(args.output_dir / "summary.json", {
        "native_relative_l2": [r["relative_l2"] for r in normal],
        "fp32_merge_then_bf16_relative_l2": [r["relative_l2"] for r in improved],
        "existing_generation_comparison": generation,
        "fp32_local_reference_max_error": max(r["fp32_native_relative_l2"] for r in reports.values()),
        "note": "diagnostic finished, NOT original experiment completed; no threshold changed or weight files written",
    })
    print(args.output_dir / "summary.json", flush=True)


if __name__ == "__main__":
    main()
