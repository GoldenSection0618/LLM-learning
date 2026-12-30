"""诊断指标与原生PEFT局部FP32对照，不跑完整模型。"""

import torch
from peft import LoraConfig, get_peft_model
from transformers import GPT2Config, GPT2LMHeadModel

from llm_learning.qwen.analyze_merge import difference, layer_audit


def test_constant_logit_shift_does_not_change_distribution():
    scores = torch.tensor([[1., 2., 3., 4.]])
    report = difference(scores, scores + 10)
    assert report["relative_l2"] > 1
    assert report["centered_relative_l2"] == 0
    assert report["probability_total_variation"] < 1e-6
    assert report["top1_equal"]


def test_native_local_fp32_merge_and_rounding_measurement():
    torch.manual_seed(42)
    model = get_peft_model(
        GPT2LMHeadModel(GPT2Config(vocab_size=16, n_embd=8, n_head=2, n_layer=1)),
        LoraConfig(r=2, lora_alpha=4, target_modules=["c_attn"], task_type="CAUSAL_LM"),
    ).eval().bfloat16()
    layer = next(module for module in model.modules() if hasattr(module, "lora_A"))
    with torch.no_grad():
        layer.lora_B["default"].weight.normal_(std=0.0001)
    report = layer_audit(layer, torch.randn(1, 3, 8).bfloat16())
    assert report["fp32_merged_weight_matches_base_plus_delta"]
    assert report["fp32_native_relative_l2"] < 1e-5
    assert 0 <= report["nonzero_delta_rounded_to_no_weight_change_fraction"] <= 1
    assert not layer.merged
