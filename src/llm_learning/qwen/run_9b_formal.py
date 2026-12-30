"""9B正式实验分段入口；每次只执行明确指定的一段，先dry-run。"""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from llm_learning.qwen.prepare_data import PROJECT_ROOT, read_json
from llm_learning.qwen.run_2b_development import dry_command


def commands_for(root: Path, training_dir: Path | None = None,
                 batch: int | None = None, checkpoint: Path | None = None) -> dict[str, list[str]]:
    config = PROJECT_ROOT / "docs/stages/10_qwen_post_training/configs/sft_9b.yaml"
    launch = [sys.executable, "-m", "accelerate.commands.launch", "--config_file",
              str(config.with_name("accelerate.yaml")), "-m", "llm_learning.qwen.train",
              "--config", str(config)]
    resume = root.with_name(root.name + "-resume-check")
    trained = training_dir or root
    source_checkpoint = checkpoint or trained / "checkpoint-400"
    repartition = ([] if batch is None else ["--per_device_train_batch_size", str(batch),
                   "--gradient_accumulation_steps", str(16 // batch), "--allow_batch_change", "true"])
    return {
        "train": [sys.executable, "-m", "llm_learning.qwen.adaptive_training", "--run-dir", str(root)],
        "reload": [sys.executable, "-m", "llm_learning.qwen.check_adapter",
                   "--training-dir", str(trained), "--output-dir", str(root.with_name(root.name + "-reload")),
                   "--development"],
        "resume": launch + repartition + ["--output_dir", str(resume), "--logging_dir", str(resume / "tensorboard"),
                            "--resume_checkpoint", str(source_checkpoint), "--stop_after_steps", "404"],
        "evaluate": [sys.executable, "-m", "llm_learning.qwen.evaluate",
                     "--adapter-dir", str(trained), "--output-dir", str(root.with_name(root.name + "-evaluation")),
                     "--adaptive-scoring"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("train", "reload", "resume", "evaluate"), required=True)
    parser.add_argument("--run-dir", type=Path, default=Path("/root/autodl-tmp/stage10-runs/sft-9b-v2"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-training", action="store_true", help="仅train段，从本次执行根目录的完整checkpoint续跑")
    args = parser.parse_args()
    root = args.run_dir.resolve()
    trained, batch, checkpoint = None, None, None
    if args.continue_training and args.phase != "train":
        raise ValueError("--continue-training只用于train段")
    if args.phase != "train":
        execution = read_json(root / "completed.json")
        trained = Path(execution["training_dir"])
        batch = execution["final_batch"]
        candidates = [Path(path) for path in execution["checkpoints"] if Path(path).name == "checkpoint-400"]
        checkpoint = candidates[-1] if candidates else None
        if args.phase == "resume" and checkpoint is None:
            raise ValueError("缺少400步完整checkpoint")
        completion = read_json(trained / "training_completed.json")
        selection = read_json(trained / "selection.json")
        if completion["status"] != "training_complete" or completion["global_step"] != 436:
            raise ValueError("须先完成冻结的9B一轮436步训练")
        if selection["development_rows"] != 500:
            raise ValueError("checkpoint必须由完整500条development选择")
    command = commands_for(root, trained, batch, checkpoint)[args.phase]
    if args.continue_training:
        command.append("--resume")
    env = dict(os.environ, PYTHONPATH=str(PROJECT_ROOT / "src"), OMP_NUM_THREADS="1",
               TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    print(shlex.join(command), flush=True)
    subprocess.run(dry_command(command), cwd=PROJECT_ROOT, env=env, check=True)
    if args.dry_run:
        return
    if args.phase == "train":
        subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)
        print("训练段完成；没有自动启动后续评估。", flush=True)
        return
    log = root.with_name(root.name + "-" + args.phase + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    print("本次只执行" + args.phase + "；日志：" + str(log), flush=True)
    with log.open("x") as stream:
        subprocess.run(command, cwd=PROJECT_ROOT, env=env, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    print("本段完成；没有自动启动下一段。", flush=True)


if __name__ == "__main__":
    main()
