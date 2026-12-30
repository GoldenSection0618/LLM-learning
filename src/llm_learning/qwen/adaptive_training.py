"""只在真实CUDA OOM后，以减半batch的新进程从完整checkpoint重试。"""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import yaml

from llm_learning.qwen.prepare_data import PROJECT_ROOT, read_json
from llm_learning.qwen.run_2b_development import dry_command
from llm_learning.qwen.training_backoff import ready_checkpoints, smaller_batch
from llm_learning.qwen.training_checks import save_record


CONFIG = PROJECT_ROOT / "docs/stages/10_qwen_post_training/configs/sft_9b.yaml"


def attempt_command(output: Path, batch: int, checkpoint: Path | None) -> list[str]:
    command = [
        sys.executable, "-m", "accelerate.commands.launch", "--config_file",
        str(CONFIG.with_name("accelerate.yaml")), "-m", "llm_learning.qwen.train",
        "--config", str(CONFIG), "--output_dir", str(output),
        "--logging_dir", str(output / "tensorboard"),
        "--per_device_train_batch_size", str(batch), "--gradient_accumulation_steps", str(16 // batch),
    ]
    if checkpoint is not None:
        command += ["--resume_checkpoint", str(checkpoint), "--allow_batch_change", "true"]
    return command


def execute(root: Path, batch: int, resume: bool, dry_run: bool) -> None:
    env = dict(os.environ, PYTHONPATH=str(PROJECT_ROOT / "src"), OMP_NUM_THREADS="1",
               TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    configuration = yaml.safe_load(CONFIG.read_text())
    if batch not in (1, 2, 4, 8, 16) or batch * configuration["gradient_accumulation_steps"] != 16:
        raise ValueError("冻结配置须保持每次更新16条")
    frozen = {
        "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in ("train.py", "training_checks.py", "training_backoff.py", "adaptive_training.py")},
    }
    if root.exists() and not resume:
        raise FileExistsError(root)
    if resume:
        if read_json(root / "plan.json")["frozen"] != frozen:
            raise ValueError("续跑配置或源码改变，拒绝自动混用")
        if (root / "completed.json").exists():
            raise FileExistsError("训练已完成，不重新启动")
    records = sorted(root.glob("attempt-*.json")) if resume else []
    next_index = len(records) + 1
    checkpoints = ready_checkpoints(root) if resume else []
    checkpoint = checkpoints[-1] if checkpoints else None
    if records:
        last = read_json(records[-1])
        batch = last["batch"]
        failed = root / last["directory"] / "failure.json"
        if failed.exists() and read_json(failed)["kind"] == "cuda_oom":
            batch, _ = smaller_batch(batch, 16 // batch)
    command = attempt_command(root / f"attempt-{next_index:02d}", batch, checkpoint)
    subprocess.run(dry_command(command), cwd=PROJECT_ROOT, env=env, check=True)
    if dry_run:
        print({"batch": batch, "accumulation": 16 // batch,
               "checkpoint": str(checkpoint), "policy": "halve only CUDA OOM; fresh process; no dirty-state reuse"})
        return
    if not resume:
        root.mkdir(parents=True, exist_ok=False)
        save_record(root / "plan.json", {"frozen": frozen, "effective_batch": 16, "initial_batch": batch})
    while True:
        output = root / f"attempt-{next_index:02d}"
        if checkpoint is not None and read_json(checkpoint / "trainer_state.json")["global_step"] >= 436:
            raise RuntimeError("更新已到终点，需单独处理导出，不自动重训")
        command = attempt_command(output, batch, checkpoint)
        if output.exists():
            raise FileExistsError(output)
        subprocess.run(dry_command(command), cwd=PROJECT_ROOT, env=env, check=True)
        save_record(root / f"attempt-{next_index:02d}.json", {
            "directory": output.name, "batch": batch, "accumulation": 16 // batch,
            "source_checkpoint": str(checkpoint) if checkpoint else None, "command": command,
        })
        with (root / f"attempt-{next_index:02d}.log").open("x") as log:
            status = subprocess.run(command, cwd=PROJECT_ROOT, env=env,
                                    stdout=log, stderr=subprocess.STDOUT).returncode
        if status == 0:
            completion = read_json(output / "training_completed.json")
            if completion["global_step"] != 436 or completion["status"] != "training_complete":
                raise ValueError("正式预算未完成")
            save_record(root / "completed.json", {
                "purpose": "formal_training_only_not_full_stage",
                "training_dir": str(output), "global_step": 436,
                "final_batch": batch, "final_accumulation": 16 // batch,
                "checkpoints": [str(path) for path in ready_checkpoints(root)],
            })
            print(root / "completed.json", flush=True)
            return
        if (output / "interrupted.json").exists():
            print("已在更新边界保存并停止；没有自动重启。", flush=True)
            raise SystemExit(130)
        failure = output / "failure.json"
        if not failure.exists() or read_json(failure)["kind"] != "cuda_oom":
            raise RuntimeError(f"非CUDA OOM错误，不降batch；查看{output}")
        smaller, accumulation = smaller_batch(batch, 16 // batch)
        checkpoints = ready_checkpoints(root)
        checkpoint = checkpoints[-1] if checkpoints else None
        save_record(root / f"backoff-{next_index:02d}.json", {
            "from_batch": batch, "to_batch": smaller, "accumulation": accumulation,
            "source_checkpoint": str(checkpoint) if checkpoint else None,
            "reason": read_json(failure), "restart_from_base": checkpoint is None,
        })
        batch = smaller
        next_index += 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    configuration = yaml.safe_load(CONFIG.read_text())
    execute(args.run_dir.resolve(), configuration["per_device_train_batch_size"], args.resume, args.dry_run)


if __name__ == "__main__":
    main()
