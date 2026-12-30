"""固定development请求，比较指定batch档位或按吞吐逐档扩大。"""

import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
from pathlib import Path
import time

from llm_learning.qwen.prepare_data import CONFIG_DIR, DATA_DIR, PROJECT_ROOT, read_json


def should_continue(batch_size: int, reports: list[dict]) -> bool:
    """前三档必测，此后仅在当前最大档最快时继续。"""
    if batch_size < 16:
        return True
    return reports[-1]["questions_per_second"] == max(item["questions_per_second"] for item in reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--batches", default="8,12,16,24,48")
    parser.add_argument("--all-batches", action="store_true")
    parser.add_argument("--reference-dir", help="只复用首档完整落盘的回答和耗时，不恢复缺失的显存峰值")
    args = parser.parse_args()
    count = args.samples
    batches = [int(value) for value in args.batches.split(",")]
    if not 1 <= count <= 500 or not batches or batches != sorted(set(batches)):
        raise ValueError("样本数须在1..500，batch须唯一且递增")
    if any(size <= 0 or count % size for size in batches):
        raise ValueError("每个batch必须为正数并整除样本数")
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    config = read_json(CONFIG_DIR / "evaluation.json")
    print({"development_indices": f"0..{count - 1}", "batch_candidates": batches,
           "max_new_tokens": 512, "warmup_tokens": 8, "output": str(output)}, flush=True)
    if args.dry_run:
        return

    import torch
    from llm_learning.qwen.gsm8k_storage import load_gsm8k_split
    from llm_learning.qwen.compare_batch import requests_for
    from llm_learning.qwen.evaluate import load_model
    from llm_learning.qwen.response_cache import atomic_new_json, plain, request_data

    dataset = load_gsm8k_split()["development"]
    rows = dataset.select(range(count))
    assert len(set(rows["question"])) == count
    split = read_json(PROJECT_ROOT / "docs/stages/08_distillation/configs/gsm8k_split_v1.json")
    settings = {"config": config, "batch_candidates": batches, "all_batches": args.all_batches, "development_row_ids": split["development_row_ids"][:count],
                "dataset_fingerprint": dataset._fingerprint,
                "versions": {name: importlib.metadata.version(name) for name in (
                    "torch", "transformers", "lighteval", "bitsandbytes", "flash-linear-attention", "causal-conv1d", "triton")},
                "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                  for name in ("compare_large_batch.py", "evaluate.py", "fast_stopping.py")},
                "scope": f"同一{count}道development，greedy512token，每档一轮；预热及写盘不计推理耗时；不自动正式评估"}
    settings["reference_dir"] = args.reference_dir
    if args.reference_dir:
        previous = read_json(Path(args.reference_dir) / "run.json")
        for field in ("config", "development_row_ids", "dataset_fingerprint", "versions"):
            if previous[field] != settings[field]:
                raise ValueError(f"首档复用条件不一致：{field}")
    atomic_new_json(output / "run.json", settings)
    model = load_model(config)
    requests = requests_for(rows, 512)
    requests.sort(key=lambda item: (-len(model.tokenizer.encode(item.context, add_special_tokens=False)), item.sample_index))
    atomic_new_json(output / "requests.json", {"requests": [request_data(item) for item in requests]})
    reports = []
    baseline = None
    if args.reference_dir:
        source = Path(args.reference_dir)
        if read_json(source / "requests.json")["requests"] != [request_data(item) for item in requests]:
            raise ValueError("原始请求和排序不一致")
        parts = sorted((source / f"batch-{batches[0]}").glob("part-*.json"))
        records = [record for path in parts for record in read_json(path)["records"]]
        baseline = {item["development_index"]: item["response"]["result"][0] for item in records}
        if len(records) != count or set(baseline) != set(range(count)):
            raise ValueError("首档回答不完整")
        seconds = sum(read_json(path)["seconds"] for path in parts)
        hits = sum(int(len(item["response"]["generated_tokens"][0]) >= 512
                       and model.tokenizer.eos_token_id not in item["response"]["generated_tokens"][0]
                       and "Question:" not in model.tokenizer.decode(item["response"]["generated_tokens"][0]))
                   for item in records)
        reused = {"batch_size": batches[0], "questions": count, "seconds": seconds,
                  "questions_per_second": count / seconds, "warmup_seconds": None,
                  "peak_allocated_gib": None, "peak_reserved_gib": None, "budget_hit_count": hits,
                  f"different_text_indices_vs_batch{batches[0]}": [], "reference_dir": str(source),
                  "note": "首档全部推理已完成；旧汇总断言失败，显存峰值未保存，不猜测或用旧48题峰值替代"}
        atomic_new_json(output / f"batch-{batches[0]}" / "summary.json", reused)
        reports.append(reused)
        print(reused, flush=True)
    stop_reason = "已完成本轮全部指定档位；未证明硬件最优"
    with torch.inference_mode():
        for batch_size in batches:
            if args.reference_dir and batch_size == batches[0]:
                continue
            model.config.batch_size = batch_size
            model.batch_size = batch_size
            chunks = [requests[start:start + batch_size] for start in range(0, count, batch_size)]
            phase = "warmup"
            try:
                warmup_start = time.perf_counter()
                for chunk in chunks:
                    warmup = deepcopy(chunk)
                    for request in warmup:
                        request.generation_size = 8
                    model.greedy_until(warmup)
                torch.cuda.synchronize()
                warmup_seconds = time.perf_counter() - warmup_start
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.manual_seed(config["seed"])
                phase = "measurement"
                seconds = 0.0
                texts = {}
                budget_hits = 0
                for batch_index, chunk in enumerate(chunks):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    responses = model.greedy_until(deepcopy(chunk))
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    seconds += elapsed
                    assert len(responses) == len(chunk)
                    records = []
                    for request, response in zip(chunk, responses):
                        data = plain(response)
                        texts[request.sample_index] = data["result"][0]
                        tokens = data["generated_tokens"][0]
                        stopped = model.tokenizer.eos_token_id in tokens or "Question:" in model.tokenizer.decode(tokens)
                        budget_hits += int(len(tokens) >= 512 and not stopped)
                        records.append({"development_index": request.sample_index, "response": data})
                    atomic_new_json(output / f"batch-{batch_size}" / f"part-{batch_index:03d}.json",
                                    {"batch_size": batch_size, "seconds": elapsed, "records": records})
                    print(f"batch={batch_size} saved={min((batch_index + 1) * batch_size, count)}/{count} seconds={elapsed:.3f}", flush=True)
                assert len(texts) == count
                if baseline is None:
                    baseline = texts
                report = {"batch_size": batch_size, "questions": count, "seconds": seconds,
                          "warmup_seconds": warmup_seconds, "questions_per_second": count / seconds,
                          "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                          "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                          "budget_hit_count": budget_hits,
                          f"different_text_indices_vs_batch{batches[0]}": sorted(i for i in texts if texts[i] != baseline[i])}
                atomic_new_json(output / f"batch-{batch_size}" / "summary.json", report)
                reports.append(report)
                print(report, flush=True)
            except torch.OutOfMemoryError:
                stop_reason = f"batch={batch_size}在{phase}显存不足，停止扩大；已保存结果保留"
                atomic_new_json(output / f"batch-{batch_size}" / "oom.json", {"batch_size": batch_size, "phase": phase})
                break
            if not args.all_batches and not should_continue(batch_size, reports):
                stop_reason = f"batch={batch_size}不是已测最快档，停止扩大"
                break
    summary = {"reports": reports, "stop_reason": stop_reason,
               "fastest_measured_batch": max(reports, key=lambda item: item["questions_per_second"])["batch_size"] if reports else None,
               "scope": settings["scope"],
               "caveat": "单轮小样本；输出长度与批内padding可变化；不能把全部耗时差异归因于相同计算量的加速"}
    atomic_new_json(output / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
