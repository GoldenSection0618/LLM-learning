"""使用固定 development 样本比较原生 LightEval 的 batch 1 和 4。"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import statistics
import time
from pathlib import Path

from llm_learning.qwen.evaluate import load_model
from llm_learning.qwen.prepare_data import CONFIG_DIR, DATA_DIR, PROJECT_ROOT, read_json, write_new_json


def requests_for(rows, max_new_tokens: int):
    """每轮新建请求，避免上游对请求的原地修改影响下一轮。"""
    from lighteval.tasks.default_prompts import gsm8k
    from lighteval.tasks.requests import GreedyUntilRequest

    return [GreedyUntilRequest(
        task_name="gsm8k_development_batch_comparison", sample_index=index, request_index=0,
        context=gsm8k(row, "development").query, metric_categories=[],
        stop_sequence=["Question:"], generation_size=max_new_tokens, num_samples=1,
    ) for index, row in enumerate(rows)]


def main() -> None:
    """只测量推理配置；不写正式 benchmark 分数，不修改冻结配置。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    config = read_json(CONFIG_DIR / "evaluation.json")
    order = [1, 4, 4, 1]
    settings = {"development_indices": list(range(8)), "batch_order": order,
                "max_new_tokens": 512, "warmup_tokens": 8, "config": config,
                "scope": "每种 batch 两轮，同一组8题；模型加载和预热不计时；不自动重启正式评估。"}
    print(settings, flush=True)
    if args.dry_run:
        return
    import torch
    from llm_learning.qwen.gsm8k_storage import load_gsm8k_split

    rows = load_gsm8k_split()["development"].select(range(8))
    split = read_json(PROJECT_ROOT / "docs/stages/08_distillation/configs/gsm8k_split_v1.json")
    settings.update({"row_ids": split["development_row_ids"][:8],
                     "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "lighteval", "bitsandbytes")},
                     "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     "started_at_unix": time.time()})
    write_new_json(output / "run.json", settings)
    model = load_model(config)
    reports = []
    with torch.inference_mode():
        for run_index, batch_size in enumerate(order):
            model.config.batch_size = batch_size
            model.batch_size = batch_size
            model.greedy_until(requests_for(rows.select(range(4)), 8))
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            requests = requests_for(rows, 512)
            start = time.perf_counter()
            responses = model.greedy_until(requests)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            assert len(responses) == len(rows)
            details = []
            for index, response in enumerate(responses):
                token_ids = response.generated_tokens[0].tolist()
                eos = model.tokenizer.eos_token_id
                text = response.result[0]
                details.append({
                    "development_index": index, "row_id": settings["row_ids"][index],
                    "text": text, "generated_tokens": token_ids,
                    "returned_token_slots": len(token_ids),
                    "has_eos": eos in token_ids,
                    "first_eos_index": token_ids.index(eos) if eos in token_ids else None,
                    "visible_text_tokens": len(model.tokenizer.encode(text, add_special_tokens=False)),
                    "input_tokens": response.input_tokens.tolist(),
                    "padding_tokens": response.padded_tokens_count,
                    "upstream_truncated_count": response.truncated_tokens_count,
                })
            report = {"batch_size": batch_size, "seconds": elapsed,
                      "questions_per_second": len(rows) / elapsed,
                      "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                      "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "details": details}
            reports.append(report)
            write_new_json(output / f"run-{run_index + 1}-batch-{batch_size}.json", report)
            print({key: value for key, value in report.items() if key != "details"}, flush=True)
    baseline = [item["text"] for item in reports[0]["details"]]
    summary = {"batches": {}, "text_comparisons_to_first_run": []}
    for batch_size in (1, 4):
        matched = [report for report in reports if report["batch_size"] == batch_size]
        median_seconds = statistics.median(report["seconds"] for report in matched)
        summary["batches"][str(batch_size)] = {
            "median_seconds": median_seconds, "questions_per_second": 8 / median_seconds,
            "peak_allocated_gib": max(report["peak_allocated_bytes"] for report in matched) / 2**30,
            "peak_reserved_gib": max(report["peak_reserved_bytes"] for report in matched) / 2**30,
        }
    for index, report in enumerate(reports):
        differences = [i for i, item in enumerate(report["details"]) if item["text"] != baseline[i]]
        summary["text_comparisons_to_first_run"].append({"run": index+1, "batch": report["batch_size"], "different_development_indices": differences})
    summary["speedup"] = summary["batches"]["1"]["median_seconds"] / summary["batches"]["4"]["median_seconds"]
    summary["scope"] = "8条development、GSM8K greedy生成；不外推到全部任务或承诺逐字一致。返回token槽含批内补齐，不当作有效生成token吞吐。"
    write_new_json(output / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
