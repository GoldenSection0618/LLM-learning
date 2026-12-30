"""只读阶段10现成产物，核对完整性并汇总；不加载模型、不重新评分。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

import pyarrow.parquet as pq

from llm_learning.qwen.prepare_data import PROJECT_ROOT, read_json, write_new_json
from llm_learning.qwen.response_cache import digest

BASE = Path("/root/autodl-tmp/stage10-runs/base-9b-v5-batch96")
RUN = Path("/root/autodl-tmp/stage10-runs/sft-9b-v2")
SFT = RUN.with_name(RUN.name + "-evaluation")
CAPACITY = Path("/root/autodl-tmp/stage10-runs/capacity-35b-a3b-v1")
CONFIG = PROJECT_ROOT / "docs/stages/10_qwen_post_training/configs"
METRICS = {
    "gsm8k": ["extractive_match"],
    "math_500": ["math_pass@1:1_samples"],
    "ifeval": ["prompt_level_strict_acc", "inst_level_strict_acc"],
    "mmlu": ["acc"],
    "truthfulqa": ["truthfulqa_mc1", "truthfulqa_mc2"],
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unique_file(paths: list[Path]) -> Path:
    require(len(paths) == 1, f"结果文件必须唯一，不自动挑选最新文件：{paths}")
    return paths[0]


def effective_identity(root: Path) -> tuple[dict, str]:
    """接受已有明确迁移证据；不修改旧身份或通用续跑规则。"""
    run = read_json(root / "run.json")
    require(digest(run["identity"]) == run["identity_sha256"], "运行身份摘要错误")
    final = read_json(root / "completed.json")
    target = final["execution_identity_sha256"]
    if target == run["identity_sha256"]:
        return run["identity"], run["identity_sha256"]
    migrations = [read_json(p) for p in root.glob("*migration*.json")]
    records = [r for r in migrations if r["to_identity_sha256"] == target]
    require(len(records) == 1, "缺少唯一的最终迁移记录")
    record = records[0]
    require(record["from_identity_sha256"] == run["identity_sha256"], "迁移起点不同")
    require(digest(record["identity"]) == target, "迁移身份摘要错误")
    if "parent_identity_sha256" in record:
        require(any(
            r["to_identity_sha256"] == record["parent_identity_sha256"]
            and r["from_identity_sha256"] == run["identity_sha256"]
            and digest(r["identity"]) == r["to_identity_sha256"]
            for r in migrations
        ), "迁移父记录缺失")
    return record["identity"], run["identity_sha256"]


def compare_conditions(base: dict, sft: dict) -> dict:
    left, right = deepcopy(base["config"]), deepcopy(sft["config"])
    require("adapter" not in left and "adapter" in right, "必须比较Base和SFT")
    adapter = right.pop("adapter")
    require(left == right, "Base/SFT评估配置不同")
    for key in ("data_sha256", "tasks", "smoke_only", "scoring_execution",
                "python", "gpu", "torch_cuda", "cuda_launch_blocking"):
        require(base.get(key) == sft.get(key), f"比较条件不同：{key}")
    require(not sft["smoke_only"], "smoke结果不能作为正式结果")
    for name, version in base["versions"].items():
        require(sft["versions"].get(name) == version, f"软件版本不同：{name}")
    changes = {
        name: {"base": base["source_sha256"].get(name),
               "sft": sft["source_sha256"].get(name)}
        for name in base["source_sha256"].keys() | sft["source_sha256"].keys()
        if base["source_sha256"].get(name) != sft["source_sha256"].get(name)
    }
    return {"adapter": adapter, "source_differences": changes,
            "policy": "比较配置与数据；源码差异如实保留，不宣称执行身份相同"}


def audit_cache(directory: Path, expected_identity: dict) -> dict:
    """检查缓存摘要、批次连续性和请求/响应数量，不调用生成或评分。"""
    plan_path = unique_file(list(directory.glob("*/plan.json")))
    plan = read_json(plan_path)
    require(plan["identity"] == expected_identity, "缓存指向了其他运行")
    count = plan["request_count"]
    files = sorted(plan_path.parent.glob("batch-*.json"))
    require(
        [p.name for p in files] == [
            f"batch-{i:06d}.json" for i in range(math.ceil(count / plan["batch_size"]))
        ], "缓存缺批或出现额外批次",
    )
    identities = set()
    for index, path in enumerate(files):
        record = read_json(path)
        payload = record["payload"]
        require(record["sha256"] == digest(payload), f"缓存摘要错误：{path}")
        requests = payload["requests"]
        expected = min(plan["batch_size"], count - index * plan["batch_size"])
        require(len(requests) == len(payload["responses"]) == expected, "请求和响应数量不符")
        require(payload["key"] == digest({
            "plan": digest(plan), "requests": requests, "batch": index,
        }), "批次与请求计划不符")
        for request in requests:
            key = (request["task_name"], request["sample_index"], request["request_index"])
            require(key not in identities, "存在重复请求")
            identities.add(key)
    return {"requests": count, "batches": len(files), "sha256_checked": True}


def collect(root: Path, identity: dict, cache_identity: str) -> dict:
    final = read_json(root / "completed.json")
    require(final["tasks"] == list(METRICS), "五项任务不齐或顺序不符")
    output = {}
    for task, metrics in METRICS.items():
        directory = root / task
        complete = read_json(directory / "completed.json")
        expected = identity["config"]["tasks"][task]["expected_rows"]
        require(complete["rows"] == expected, f"实际题数错误：{task}")
        result_path = unique_file(list((directory / "results").rglob("results_*.json")))
        result = read_json(result_path)
        scores = result["results"]["all"]
        for metric in metrics:
            require(metric in scores and math.isfinite(scores[metric])
                    and 0 <= scores[metric] <= 1, f"指标缺失或错误：{task}/{metric}")
        details = list((directory / "details").rglob("*.parquet"))
        subjects = identity["config"]["tasks"][task].get("expected_subjects", 1)
        require(len(details) == subjects, f"明细文件/学科数量不符：{task}")
        require(sum(pq.read_metadata(p).num_rows for p in details) == expected, "明细题数不符")
        require(len(result["summary_tasks"]) == subjects, "任务汇总学科不符")
        cache = audit_cache(directory / "responses", {"run": cache_identity, "task": task})
        if task in ("gsm8k", "math_500", "ifeval"):
            require(cache["requests"] == expected, "生成请求数不符")
        elif task == "mmlu":
            require(cache["requests"] == expected * 4, "MMLU候选数不符")
        output[task] = {
            "rows": expected, "scores": scores, "result_file": str(result_path),
            "result_sha256": file_hash(result_path), "details_files": [str(p) for p in sorted(details)],
            "completion": complete, "cache": cache,
            "native_summary": result["summary_general"],
            "oom_events": [
                read_json(p) for p in sorted((directory / "responses").glob("*/oom-events/*.json"))
            ],
        }
    return output


def comparison_rows(base: dict, sft: dict) -> list[dict]:
    return [
        {"task": task, "metric": metric, "rows": base[task]["rows"],
         "base": base[task]["scores"][metric], "sft": sft[task]["scores"][metric],
         "delta_percentage_points": 100 * (sft[task]["scores"][metric] - base[task]["scores"][metric])}
        for task, metrics in METRICS.items() for metric in metrics
    ]


def asset_index(adapter: dict) -> dict:
    training = Path(read_json(RUN / "completed.json")["training_dir"])
    require(Path(adapter["directory"]) == training, "评估使用的不是正式训练adapter")
    selection = read_json(training / "selection.json")
    require(selection["best_step"] == 436 and adapter["training_global_step"] == 436,
            "本次正式所选模型不是436步")
    require(selection["adapter_sha256"] == adapter["tensor_sha256"], "所选adapter摘要不一致")
    for name, expected in adapter["files_sha256"].items():
        require(file_hash(training / name) == expected, f"评估后adapter产物变化：{name}")
    reload_dir = RUN.with_name(RUN.name + "-reload")
    resume_dir = RUN.with_name(RUN.name + "-resume-check")
    require(read_json(reload_dir / "completed.json")["reload_passed"], "重载未通过")
    require(read_json(reload_dir / "development.json")["passed"], "development重算未通过")
    require(read_json(reload_dir / "batch_reload.json")["match"], "批量重载未通过")
    require(read_json(resume_dir / "training_completed.json")["global_step"] == 404, "短恢复未完成")
    require(all(read_json(resume_dir / "resume_audit.json")["checks"].values()), "恢复审计未通过")
    audit = read_json(resume_dir / "training_audit.json")
    require(audit["adapter_changed"] and audit["nonzero_finite_gradient"], "恢复未发生实际更新")
    paths = {
        "split": PROJECT_ROOT / "docs/stages/08_distillation/configs/gsm8k_split_v1.json",
        "data_sources": PROJECT_ROOT / "data/qwen/stage10/sources.json",
        "data_tasks": PROJECT_ROOT / "data/qwen/stage10/evaluation_tasks.json",
        "train_config": CONFIG / "sft_9b.yaml", "accelerate_config": CONFIG / "accelerate.yaml",
        "evaluation_config": CONFIG / "evaluation.json", "model_sources": CONFIG / "models.json",
        "environment": PROJECT_ROOT / "environment.yml", "selection": training / "selection.json",
        "training_record": training / "run.json", "reload": reload_dir / "completed.json",
        "resume": resume_dir / "training_completed.json",
    }
    files = {name: {"path": str(path), "sha256": file_hash(path)} for name, path in paths.items()}
    directory = training / "checkpoint-436"
    names = ["adapter_model.safetensors", "adapter_config.json", "optimizer.pt",
             "scheduler.pt", "rng_state.pth", "trainer_state.json", "checkpoint_ready.json"]
    require(all((directory / name).is_file() for name in names), "保留的checkpoint-436不完整")
    checkpoints = {"436": str(directory)}
    record = read_json(training / "run.json")
    return {
        "project_root": str(PROJECT_ROOT), "git_commit": None,
        "git_note": "当前目录不含Git元数据；保留已有源码摘要，不虚构commit或创建tag",
        "files": files, "base": record["model"], "adapter": adapter,
        "data_directory": record["script"]["dataset_name"],
        "data_fingerprints": record["identity"]["data"],
        "retained_full_checkpoints": checkpoints, "base_results": str(BASE), "sft_results": str(SFT),
        "reload_directory": str(reload_dir), "resume_check_directory": str(resume_dir),
        "selection_rule": "正式评估只用原436步adapter；恢复检查模型不替换它",
        "frozen_training_identity": record["identity"],
        "training_command": record["command"],
        "run_instructions": str(PROJECT_ROOT / "docs/stages/10_qwen_post_training/QLORA_9B_RUN.md"),
        "limits": ["35B容量实测已在RTX 6000D完成，不是能力评估", "2B BF16合并仍未通过原2%阈值",
                   "学习复习待用户确认", "此索引不是备份；移动数据后需更新路径"],
    }


def capacity_index() -> dict:
    """核对35B四步容量实验；不加载模型。"""
    completed = read_json(CAPACITY / "training_completed.json")
    audit = read_json(CAPACITY / "training_audit.json")
    model = read_json(CAPACITY / "model.json")
    run = read_json(CAPACITY / "run.json")
    require(completed["status"] == "training_complete" and completed["global_step"] == 4,
            "35B容量实验未完成4步")
    require(audit["final_step"] == 4 and audit["adapter_changed"]
            and audit["nonzero_finite_gradient"], "35B没有完成有效LoRA更新")
    require(model["trainable_numel"] == 230686720 and model["all_other_parameters_frozen"],
            "35B可训练参数审计不符")
    require(run["identity"]["gpu"] == "NVIDIA RTX 6000D", "35B运行GPU身份不符")
    checkpoint = CAPACITY / "checkpoint-4"
    required = ["adapter_model.safetensors", "adapter_config.json", "optimizer.pt",
                "scheduler.pt", "rng_state.pth", "trainer_state.json", "checkpoint_ready.json"]
    require(all((checkpoint / name).is_file() for name in required), "35B checkpoint-4不完整")
    require(file_hash(CAPACITY / "adapter_model.safetensors")
            == file_hash(checkpoint / "adapter_model.safetensors"), "35B根目录与checkpoint adapter不同")
    records = [json.loads(line) for line in (CAPACITY / "steps.jsonl").read_text().splitlines()]
    updates = [row for row in records if row.get("event") == "update"]
    losses = [row["values"]["loss"] for row in records
              if row.get("event") == "metrics" and "loss" in row.get("values", {})]
    require([row["step"] for row in updates] == [1, 2, 3, 4], "35B更新记录不连续")
    require(len(losses) == 4 and all(math.isfinite(value) for value in losses), "35B loss记录错误")
    return {
        "directory": str(CAPACITY), "gpu": run["identity"]["gpu"], "global_step": 4,
        "trainable_parameters": model["trainable_numel"], "losses": losses,
        "supervised_tokens": audit["supervised_tokens_this_attempt"],
        "peak_training_allocated_bytes": audit["peak_training_allocated_bytes"],
        "adapter_sha256": file_hash(CAPACITY / "adapter_model.safetensors"),
    }


def plot_training_history(output: Path, training: Path) -> None:
    """分图展示已有训练窗口loss与固定development loss，不重算模型。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    history = read_json(training / "trainer_state.json")["log_history"]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3))
    for axis, key, title in zip(
        axes, ("loss", "eval_loss"),
        ("Training loss (logged intervals)", "Development loss (500 fixed rows)"),
    ):
        rows = [row for row in history if key in row]
        axis.plot([r["step"] for r in rows], [r[key] for r in rows], marker=".")
        axis.set(xlabel="Optimizer step", ylabel="Loss", title=title)
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output / "loss.png", dpi=130)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "docs/stages/10_qwen_post_training/results")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    require(not args.output_dir.exists(), "收尾目录已存在，拒绝覆盖")
    base_identity, base_cache = effective_identity(BASE)
    sft_identity, sft_cache = effective_identity(SFT)
    conditions = compare_conditions(base_identity, sft_identity)
    assets = asset_index(conditions["adapter"])
    base, sft = collect(BASE, base_identity, base_cache), collect(SFT, sft_identity, sft_cache)
    rows = comparison_rows(base, sft)
    capacity = capacity_index()
    report = {"base": base, "sft": sft, "conditions": conditions, "comparison": rows,
              "capacity_35b": capacity,
              "scope": "读取LightEval原指标，不重算评分、不加载模型"}
    if args.dry_run:
        print({"dry_run": True, "tasks": len(base), "metrics": len(rows),
               "cache_batches": sum(r["cache"]["batches"] for group in (base, sft) for r in group.values()),
               "capacity_35b_step": capacity["global_step"]})
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_new_json(args.output_dir / "summary.json", report)
    write_new_json(args.output_dir / "assets.json", assets)
    plot_training_history(args.output_dir, Path(assets["adapter"]["directory"]))
    with (args.output_dir / "comparison.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_new_json(args.output_dir / "completed.json", {
        "scope": "closeout_summary_only_not_full_stage_acceptance",
        "files": {name: file_hash(args.output_dir / name)
                  for name in ("summary.json", "assets.json", "comparison.csv", "loss.png")},
    })
    print(args.output_dir)


if __name__ == "__main__":
    main()
