"""固定八条 development，分别测量原路径、融合内核、融合内核加张量停止。"""

import argparse
from pathlib import Path
import time

from llm_learning.qwen.prepare_data import CONFIG_DIR, DATA_DIR, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reference-dir", help="复用已完成的原实现与融合实现对照，只测试停止检查修订")
    args = parser.parse_args()
    output = Path(args.output_dir)
    if output.exists():
        raise FileExistsError(output)
    print("8条固定development；batch=8；512token；三种实现各一轮；另查候选打分及抽样入口", flush=True)
    if args.dry_run:
        return

    import torch
    from llm_learning.qwen.gsm8k_storage import load_gsm8k_split
    from lighteval.models.transformers import transformers_model as upstream
    from lighteval.tasks.requests import LoglikelihoodRequest
    from transformers.models.qwen3_5 import modeling_qwen3_5 as architecture
    from llm_learning.qwen.compare_batch import requests_for
    from llm_learning.qwen.evaluate import load_model
    from llm_learning.qwen.fast_stopping import tensor_stop_sequences_criteria
    from llm_learning.qwen.response_cache import atomic_new_json, plain

    config = read_json(CONFIG_DIR / "evaluation.json")
    original_factory = upstream.stop_sequences_criteria
    model = load_model(config)
    rows = load_gsm8k_split()["development"].select(range(8))
    modules = [module for module in model.model.modules() if hasattr(module, "recurrent_gated_delta_rule")]
    attributes = ("causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule", "recurrent_gated_delta_rule", "norm")
    originals = [{key: getattr(module, key) for key in attributes} for module in modules]
    reports = []
    arms = ("original", "fused", "fused_tensor_stop")
    if args.reference_dir:
        reports = [read_json(Path(args.reference_dir) / f"{arm}.json") for arm in arms[:2]]
        arms = ("fused_tensor_stop",)
    with torch.inference_mode():
        for arm in arms:
            upstream.stop_sequences_criteria = tensor_stop_sequences_criteria if arm == "fused_tensor_stop" else original_factory
            for module, saved in zip(modules, originals):
                for key, value in saved.items():
                    setattr(module, key, value)
                if arm == "original":
                    module.causal_conv1d_fn = None
                    module.causal_conv1d_update = architecture.torch_causal_conv1d_update
                    module.chunk_gated_delta_rule = architecture.torch_chunk_gated_delta_rule
                    module.recurrent_gated_delta_rule = architecture.torch_recurrent_gated_delta_rule
                    norm = architecture.Qwen3_5RMSNormGated(module.head_v_dim, eps=module.layer_norm_epsilon)
                    norm.weight = saved["norm"].weight
                    module.norm = norm
            model.greedy_until(requests_for(rows, 8))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            responses = model.greedy_until(requests_for(rows, 512))
            torch.cuda.synchronize()
            report = {"arm": arm, "seconds": time.perf_counter() - start,
                      "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                      "responses": plain(responses)}
            atomic_new_json(output / f"{arm}.json", report)
            reports.append(report)
            print({key: value for key, value in report.items() if key != "responses"}, flush=True)
        assert [r["result"] for r in reports[1]["responses"]] == [r["result"] for r in reports[2]["responses"]], "停止实现改变了本组生成文字"
        requests = requests_for(rows, 16)
        for request in requests:
            request.do_sample = True
        sampled = model.greedy_until(requests)
        scores = model.loglikelihood([LoglikelihoodRequest(
            task_name=request.task_name, sample_index=request.sample_index, request_index=0,
            context=request.context, metric_categories=[], choice=" 1",
        ) for request in requests])
        assert len(sampled) == len(scores) == 8
        summary = {"config": config, "reference_dir": args.reference_dir, "arms": [{k: v for k, v in r.items() if k != "responses"} for r in reports],
                   "speedup": reports[0]["seconds"] / reports[2]["seconds"],
                   "stopping_texts_equal": True, "sampling_and_scoring_rows": 8,
                   "linear_blocks": len(modules),
                   "recurrent_implementation": modules[0].recurrent_gated_delta_rule.__module__,
                   "scope": "八条development单轮对照，不能外推所有任务；预热8token，未保证覆盖全部JIT形状"}
        atomic_new_json(output / "summary.json", summary)
        print(summary, flush=True)


if __name__ == "__main__":
    main()
