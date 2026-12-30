"""串行执行2B开发实验；每段先dry-run，失败保留产物并停止。"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

from llm_learning.qwen.prepare_data import PROJECT_ROOT, read_json
from llm_learning.qwen.training_checks import save_record


def build_commands(run_dir: Path, smoke: bool = False) -> list[tuple[str, list[str]]]:
    """正式32+4；兼容性测试使用独立目录的2+2，不改变正式YAML。"""
    config = PROJECT_ROOT / "docs/stages/10_qwen_post_training/configs/sft_2b.yaml"
    launch = [sys.executable, "-m", "accelerate.commands.launch", "--config_file",
              str(config.with_name("accelerate.yaml")), "-m", "llm_learning.qwen.train", "--config", str(config)]
    common = []
    stop = 32
    if smoke:
        stop = 2
        common = ["--max_steps", "4", "--warmup_steps", "1", "--gradient_accumulation_steps", "1",
                  "--training_limit", "4", "--development_limit", "2", "--observation_count", "2",
                  "--observation_tokens", "8", "--max_length", "512", "--save_steps", "2", "--eval_steps", "2"]
    first = launch + common + ["--output_dir", str(run_dir / "train"), "--logging_dir", str(run_dir / "train/tensorboard"),
                              "--stop_after_steps", str(stop)]
    resume = launch + common + ["--output_dir", str(run_dir / "resume"),
                               "--logging_dir", str(run_dir / "resume/tensorboard"),
                               "--resume_checkpoint", str(run_dir / f"train/checkpoint-{stop}")]
    check = [sys.executable, "-m", "llm_learning.qwen.check_adapter"]
    return [
        ("train", first),
        ("reload32" if not smoke else "reload2", check + ["--training-dir", str(run_dir / "train"),
                                                         "--output-dir", str(run_dir / "checks/first")]),
        ("resume", resume),
        ("reload_and_merge", check + ["--training-dir", str(run_dir / "resume"),
                                     "--output-dir", str(run_dir / "checks/final"), "--merge"]),
    ]


def dry_command(command: list[str]) -> list[str]:
    """训练dry-run不必再启动Accelerate子进程；参数保持一致。"""
    if "accelerate.commands.launch" in command:
        index = command.index("llm_learning.qwen.train")
        return [sys.executable, "-m"] + command[index:] + ["--dry_run"]
    return command + ["--dry-run"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("/root/autodl-tmp/stage10-runs/sft-2b-experiment-v1"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="仅2+2更新的独立兼容性测试，不是正式开发实验")
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    if args.run_dir.exists():
        raise FileExistsError(f"拒绝覆盖既有运行：{args.run_dir}")
    config = yaml.safe_load((PROJECT_ROOT / "docs/stages/10_qwen_post_training/configs/sft_2b.yaml").read_text())
    if config["max_steps"] != 36 or "Qwen3.5-2B-Base" not in config["model_name_or_path"]:
        raise ValueError("此入口只支持固定2B/36步配置")
    commands = build_commands(args.run_dir, args.smoke)
    env = dict(os.environ, PYTHONPATH=str(PROJECT_ROOT / "src"), OMP_NUM_THREADS="1",
               TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for name, command in commands:
        print(f"{name}: {shlex.join(command)}", flush=True)
    subprocess.run(dry_command(commands[0][1]), cwd=PROJECT_ROOT, env=env, check=True)
    if args.dry_run:
        print("首段dry-run通过；重载和恢复段将在前置产物存在后分别dry-run。未启动训练。", flush=True)
        return
    args.run_dir.mkdir(parents=True, exist_ok=False)
    save_record(args.run_dir / "plan.json", {"smoke": args.smoke, "commands": commands})
    for index, (name, command) in enumerate(commands):
        if index:
            subprocess.run(dry_command(command), cwd=PROJECT_ROOT, env=env, check=True)
        log = args.run_dir / f"{name}.log"
        print(f"执行 {name}；日志：{log}", flush=True)
        with log.open("x") as stream:
            subprocess.run(command, cwd=PROJECT_ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    first = read_json(args.run_dir / "train/training_completed.json")
    last = read_json(args.run_dir / "resume/training_completed.json")
    resume_audit = read_json(args.run_dir / "resume/resume_audit.json")
    checks = read_json(args.run_dir / "checks/final/completed.json")
    if (first["global_step"], last["global_step"]) != ((2, 4) if args.smoke else (32, 36)):
        raise ValueError("实际训练步数不符合计划")
    if not all(resume_audit["checks"].values()) or not checks["merge_passed"]:
        raise ValueError("验收未完成")
    report = {
        "status": "completed", "purpose": "compatibility_smoke" if args.smoke else "2b_qlora_development",
        "first_step": first["global_step"], "final_step": last["global_step"],
        "resume_checks": resume_audit["checks"], "reload_and_merge_passed": True,
        "run_dir": str(args.run_dir),
    }
    with (args.run_dir / "REPORT.md").open("x") as stream:
        stream.write("# 2B QLoRA运行结果\n\n")
        stream.write(f"用途：{report['purpose']}；先完成{report['first_step']}步，恢复至{report['final_step']}步。\n\n")
        stream.write("恢复状态、adapter重载及BF16合并检查通过。具体指标见train/和resume/的training_audit.json、all_results.json；生成及合并见checks/。\n")
    save_record(args.run_dir / "completed.json", report)
    print(f"全部检查通过：{args.run_dir / 'completed.json'}", flush=True)


if __name__ == "__main__":
    main()
