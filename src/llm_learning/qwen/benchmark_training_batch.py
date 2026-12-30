"""同一96条训练样本比较micro-batch；前2次更新预热，后4次计时。"""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

from llm_learning.qwen.prepare_data import PROJECT_ROOT, read_json
from llm_learning.qwen.training_checks import save_record


def command_for(root: Path, batch: int) -> list[str]:
    return [
        sys.executable, "-m", "llm_learning.qwen.train", "--config",
        str(PROJECT_ROOT / "docs/stages/10_qwen_post_training/configs/sft_9b.yaml"),
        "--output_dir", str(root / f"batch-{batch}"),
        "--logging_dir", str(root / f"batch-{batch}/tensorboard"),
        "--per_device_train_batch_size", str(batch), "--gradient_accumulation_steps", str(16 // batch),
        "--training_limit", "96", "--development_limit", "2", "--max_steps", "6",
        "--warmup_steps", "1", "--eval_strategy", "no", "--load_best_model_at_end", "false",
        "--save_steps", "6", "--logging_steps", "1",
        "--observation_count", "1", "--observation_tokens", "1",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("/root/autodl-tmp/stage10-runs/train-batch-comparison-v1"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.output_dir.resolve()
    if root.exists():
        raise FileExistsError(root)
    commands = {batch: command_for(root, batch) for batch in (1, 2, 4, 8, 16)}
    env = dict(os.environ, PYTHONPATH=str(PROJECT_ROOT / "src"), OMP_NUM_THREADS="1",
               TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if args.dry_run:
        subprocess.run(commands[1] + ["--dry_run"], env=env, check=True)
        print(json.dumps(commands))
        return
    root.mkdir(parents=True, exist_ok=False)
    save_record(root / "plan.json", {"commands": commands, "effective_batch": 16,
                                     "samples": 96, "warmup_updates": 2, "measured_updates": 4})
    results = []
    for batch, command in commands.items():
        subprocess.run(command + ["--dry_run"], env=env, check=True)
        with (root / f"batch-{batch}.log").open("x") as log:
            status = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        if status:
            failure = root / f"batch-{batch}/failure.json"
            if not failure.exists() or read_json(failure)["kind"] != "cuda_oom":
                raise RuntimeError(f"batch={batch}发生非OOM错误，见日志")
            results.append({"batch": batch, "status": "oom"})
            break
        audit = read_json(root / f"batch-{batch}/training_audit.json")
        records = [json.loads(line) for line in (root / f"batch-{batch}/steps.jsonl").read_text().splitlines()]
        updates = [row for row in records if row["event"] == "update"]
        if len(updates) != 6 or audit["samples_this_attempt"] != 96:
            raise ValueError("比较工作量不同")
        seconds = [row["seconds"] for row in updates[2:]]
        result = {"batch": batch, "accumulation": 16 // batch, "status": "completed",
                  "measured_seconds": seconds, "median_update_seconds": statistics.median(seconds),
                  "samples_per_second": 64 / sum(seconds),
                  "peak_allocated_gib": audit["peak_training_allocated_bytes"] / 2**30,
                  "supervised_tokens_total": audit["supervised_tokens_this_attempt"]}
        save_record(root / f"batch-{batch}/benchmark.json", result)
        results.append(result)
        print(result, flush=True)
    complete = [row for row in results if row["status"] == "completed"]
    fastest = min(complete, key=lambda row: row["median_update_seconds"])
    save_record(root / "summary.json", {
        "rows": results, "selected_batch": fastest["batch"],
        "selection": "lowest median of last four updates; one run, no accuracy tuning",
        "limits": "same sample order and effective batch; padding/dropout/roundoff differ; first-use compilation may remain",
    })


if __name__ == "__main__":
    main()
