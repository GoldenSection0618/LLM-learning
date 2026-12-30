"""仅3步加独立恢复1步的9B兼容测试，不启动完整正式训练。"""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from llm_learning.qwen.prepare_data import PROJECT_ROOT, read_json
from llm_learning.qwen.run_2b_development import dry_command
from llm_learning.qwen.training_checks import save_record


def commands_for(root: Path) -> list[tuple[str, list[str]]]:
    config = PROJECT_ROOT / "docs/stages/10_qwen_post_training/configs/sft_9b.yaml"
    launch = [sys.executable, "-m", "accelerate.commands.launch", "--config_file",
              str(config.with_name("accelerate.yaml")), "-m", "llm_learning.qwen.train",
              "--config", str(config), "--training_limit", "33", "--development_limit", "2",
              "--observation_count", "2", "--observation_tokens", "8",
              "--warmup_steps", "1", "--save_steps", "2", "--eval_steps", "2",
              "--logging_steps", "1"]
    first = launch + ["--output_dir", str(root / "train"),
                      "--logging_dir", str(root / "train/tensorboard")]
    reload = [sys.executable, "-m", "llm_learning.qwen.check_adapter",
              "--training-dir", str(root / "train"), "--output-dir", str(root / "reload"),
              "--development"]
    resume = launch + ["--output_dir", str(root / "resume"),
                       "--logging_dir", str(root / "resume/tensorboard"),
                       "--resume_checkpoint", str(root / "train/checkpoint-2")]
    evaluate = [sys.executable, "-m", "llm_learning.qwen.evaluate",
                "--adapter-dir", str(root / "train"), "--output-dir", str(root / "evaluation"),
                "--smoke-only", "--adaptive-scoring"]
    return [("train", first), ("reload", reload), ("resume", resume), ("evaluation", evaluate)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path,
                        default=Path("/root/autodl-tmp/stage10-runs/qlora-9b-compatibility-v1"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.run_dir.resolve()
    if root.exists():
        raise FileExistsError(root)
    commands = commands_for(root)
    env = dict(os.environ, PYTHONPATH=str(PROJECT_ROOT / "src"), OMP_NUM_THREADS="1",
               TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for name, command in commands:
        print(name + ": " + shlex.join(command), flush=True)
    subprocess.run(dry_command(commands[0][1]), cwd=PROJECT_ROOT, env=env, check=True)
    if args.dry_run:
        return
    root.mkdir(parents=True, exist_ok=False)
    save_record(root / "plan.json", {"purpose": "9b_compatibility_only", "commands": commands})
    for index, (name, command) in enumerate(commands):
        if index:
            subprocess.run(dry_command(command), cwd=PROJECT_ROOT, env=env, check=True)
        with (root / f"{name}.log").open("x") as stream:
            subprocess.run(command, cwd=PROJECT_ROOT, env=env, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
    training = read_json(root / "train/training_completed.json")
    resumed = read_json(root / "resume/training_completed.json")
    audit = read_json(root / "resume/resume_audit.json")
    reload = read_json(root / "reload/completed.json")
    selection = read_json(root / "train/selection.json")
    if training["global_step"] != 3 or resumed["global_step"] != 3:
        raise ValueError("兼容测试步数错误")
    if not all(audit["checks"].values()) or not reload["development_checked"]:
        raise ValueError("恢复或重载未通过")
    read_json(root / "evaluation/smoke.json")
    save_record(root / "completed.json", {
        "purpose": "compatibility_only_not_formal_sft", "first_updates": 3, "resumed_updates": 1,
        "training_samples": 33, "development_samples": 2,
        "best_step": selection["best_step"], "resume_checks": audit["checks"],
        "adapter_reload_and_development": True, "lighteval_adapter_smoke": True,
        "merged": False,
    })
    print(root / "completed.json", flush=True)


if __name__ == "__main__":
    main()
