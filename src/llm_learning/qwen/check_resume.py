"""真实 GPU 验证：分进程中断、恢复，再与不中断运行比较。"""

import argparse
from copy import deepcopy
from pathlib import Path

from llm_learning.qwen.compare_batch import requests_for
from llm_learning.qwen.evaluate import load_model
from llm_learning.qwen.prepare_data import CONFIG_DIR, DATA_DIR, read_json
from llm_learning.qwen.response_cache import PlannedInterruption, ResponseCache, atomic_new_json, digest, plain


def main() -> None:
    """只使用固定8条 development，每题32 token，不生成正式能力成绩。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("interrupt", "resume", "reference", "compare"), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = Path(args.output_dir).resolve()
    config = read_json(CONFIG_DIR / "evaluation.json")
    print({"phase": args.phase, "directory": str(root), "batch": 4, "rows": 8, "max_new_tokens": 32}, flush=True)
    if args.dry_run:
        return
    if args.phase == "compare":
        resumed = read_json(root / "resume.json")
        reference = read_json(root / "reference.json")
        summary = {}
        for key, case in resumed.items():
            assert case["responses"] == reference[key]["responses"], key
            assert case["reused_batches"] == 1 and case["computed_batches"] == 1
            summary[key] = {"responses_equal": True, "reused_batches": 1, "computed_batches": 1}
        atomic_new_json(root / "verified.json", summary)
        print(summary, flush=True)
        return
    marker = root / f"{args.phase}.json"
    if marker.exists():
        raise FileExistsError(marker)
    from llm_learning.qwen.gsm8k_storage import load_gsm8k_split
    from lighteval.tasks.requests import LoglikelihoodRequest, LoglikelihoodSingleTokenRequest
    import torch

    rows = load_gsm8k_split()["development"].select(range(8))
    generated = requests_for(rows, 32)
    sampled = deepcopy(generated)
    for request in sampled:
        request.do_sample = True
    scoring = [LoglikelihoodRequest(task_name="resume_dev", sample_index=i, request_index=0,
                                   context=request.context, metric_categories=[], choice=" 1")
               for i, request in enumerate(generated)]
    single = [LoglikelihoodSingleTokenRequest(task_name="resume_dev", sample_index=i, request_index=0,
                                             context=request.context, metric_categories=[], choices=[" A", " B"])
              for i, request in enumerate(generated)]
    cases = {"greedy": ("greedy_until", generated), "sampling": ("greedy_until", sampled),
             "loglikelihood": ("loglikelihood", scoring), "single_token": ("loglikelihood_single_token", single)}
    model = load_model(config)
    result = {}
    interrupted = 0
    for name, (method, requests) in cases.items():
        folder = root / ("reference" if args.phase == "reference" else "resumable") / name
        model.response_cache = ResponseCache(folder, {"config": digest(config), "case": name}, 4, 42,
                                            stop_after=1 if args.phase == "interrupt" else None)
        try:
            with torch.inference_mode():
                responses = getattr(model, method)(requests)
            result[name] = {"responses": plain(responses),
                            "computed_batches": model.response_cache.computed_batches,
                            "reused_batches": model.response_cache.reused_batches}
        except PlannedInterruption:
            if args.phase != "interrupt":
                raise
            interrupted += 1
            result[name] = {"planned_interruption": True, "saved_batches": 1}
    atomic_new_json(marker, result)
    if args.phase == "interrupt":
        assert interrupted == len(cases)
        raise SystemExit(75)


if __name__ == "__main__":
    main()
