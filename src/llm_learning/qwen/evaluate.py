"""用原生 LightEval 执行固定的 9B Base 评估，逐项保存结果。"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import time
from copy import deepcopy
from pathlib import Path

from llm_learning.qwen.prepare_data import CONFIG_DIR, DATA_DIR, PROJECT_ROOT, read_json, write_new_json


TASK_MODULE = Path(__file__).with_name("eval_tasks.py")


def load_model(config: dict):
    """明确量化设置后，把 Transformers 模型交给 LightEval。"""
    import torch
    from lighteval.models.model_input import GenerationParameters
    from lighteval.models.transformers.transformers_model import TransformersModelConfig
    from llm_learning.qwen.response_cache import DurableTransformersModel
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, set_seed

    set_seed(config["seed"])
    model = AutoModelForCausalLM.from_pretrained(
        config["model_dir"],
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation=config["attention_backend"],
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    if config.get("adapter"):
        from llm_learning.qwen.evaluation_adapter import attach_adapter
        model = attach_adapter(model, config["adapter"])
    model.eval()
    if config.get("fast_linear_attention"):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as architecture
        if not architecture.is_fast_path_available:
            raise RuntimeError("配置要求线性注意力快速路径，但依赖不可用")
    if config.get("tensor_stopping"):
        from llm_learning.qwen.fast_stopping import install_tensor_stopping
        install_tensor_stopping()
    model_config = TransformersModelConfig(
        model_name=config["model_dir"],
        tokenizer=config["model_dir"],
        revision=config["model_revision"],
        batch_size=config["batch_size"],
        max_length=config["max_length"],
        dtype="bfloat16",
        generation_parameters=GenerationParameters(**config["generation"]),
        add_special_tokens=config["add_special_tokens"],
        use_chat_template=config["use_chat_template"],
    )
    wrapped = DurableTransformersModel.from_model(
        model, config=model_config,
        use_chat_template=config["use_chat_template"],
        add_special_tokens=config["add_special_tokens"],
    )
    # 这些任务不读取每个生成位置的完整词表分数，关闭保存可避免无用的显存占用。
    wrapped.generation_config_dict["output_scores"] = False
    wrapped.model_info.model_sha = config["model_revision"] + (
        ":" + config["adapter"]["tensor_sha256"] if config.get("adapter") else ""
    )
    return wrapped


def smoke(model, output: Path) -> None:
    """只用 development 样本检查原生生成和候选文本打分入口。"""
    from llm_learning.qwen.gsm8k_storage import load_gsm8k_split
    from lighteval.tasks.default_prompts import gsm8k
    from lighteval.tasks.requests import GreedyUntilRequest, LoglikelihoodRequest

    rows = load_gsm8k_split()["development"]
    results = []
    for index in range(2):
        doc = gsm8k(rows[index], "development_smoke")
        request = GreedyUntilRequest(
            task_name="development_smoke", sample_index=index, request_index=0,
            context=doc.query, metric_categories=[], stop_sequence=["Question:"],
            generation_size=16, num_samples=1,
        )
        generated = model.greedy_until([request])[0]
        score = model.loglikelihood([LoglikelihoodRequest(
            task_name="development_smoke", sample_index=index, request_index=0,
            context=doc.query, metric_categories=[], choice=" 1",
        )])[0]
        results.append({"development_index": index, "generation": generated.result, "loglikelihood": score.result})
    write_new_json(output / "smoke.json", {"purpose": "入口检查，不形成能力分数", "rows": results})


def resume_identity(output: Path, identity: dict, allow_migration: bool) -> tuple[str, dict | None]:
    """只为已知 v5 运行批准一次评分拆批迁移；其他条件仍须完全一致。"""
    from llm_learning.qwen.response_cache import digest

    saved = read_json(output / "run.json")
    previous = saved["identity_sha256"]
    if digest(saved["identity"]) != previous:
        raise ValueError("原运行身份摘要错误")
    current = digest(identity)
    migration_path = output / "scoring-oom-migration.json"
    if migration_path.exists():
        migration = read_json(migration_path)
        repair_path = output / "model-record-migration.json"
        if repair_path.exists():
            repair = read_json(repair_path)
            if repair["parent_identity_sha256"] != migration["to_identity_sha256"]:
                raise ValueError("模型记录修复的父身份不匹配")
            migration = repair
        elif (allow_migration
                and migration["to_identity_sha256"] == "815575c371250b281a39a14a0a14e3ea5e4967cc059317bcca0e6c77047f7458"):
            if (digest(migration["identity"]) != migration["to_identity_sha256"]
                    or migration["from_identity_sha256"] != previous):
                raise ValueError("评分迁移记录摘要错误")
            expected = deepcopy(migration["identity"])
            key = "src/llm_learning/qwen/evaluate.py"
            expected["source_sha256"][key] = identity["source_sha256"][key]
            if expected != identity:
                raise ValueError("模型记录修复只允许入口代码变更")
            return previous, {
                "migration_file": "model-record-migration.json",
                "from_identity_sha256": previous, "to_identity_sha256": current,
                "parent_identity_sha256": migration["to_identity_sha256"],
                "identity": identity,
                "reason": "模型记录按写盘时相同的 plain 表示比较；不改变模型和评分",
            }
        if (migration["from_identity_sha256"] != previous
                or migration["to_identity_sha256"] != current
                or migration["identity"] != identity):
            raise ValueError("代码或运行条件与已批准迁移不一致")
        return previous, None
    if previous == current:
        return previous, None
    if not allow_migration or previous != "7ddf0aff1403d1da30aa2d4469a4339b2bb94bd775b432b220296ac7c49a0695":
        raise ValueError("配置、代码、数据、软件或设备条件发生变化，拒绝混用已保存回答")
    expected = deepcopy(saved["identity"])
    expected["scoring_execution"] = {"oom_backoff": "halve", "minimum": 1, "scope": "per_task"}
    for name in ("evaluate.py", "response_cache.py"):
        key = f"src/llm_learning/qwen/{name}"
        expected["source_sha256"][key] = identity["source_sha256"][key]
    if expected != identity:
        raise ValueError("迁移只允许评分拆批和对应入口代码变化")
    return previous, {
        "from_identity_sha256": previous, "to_identity_sha256": current,
        "identity": identity,
        "reason": "用户批准：只拆小选择题计算批次，保留原请求分组和已完成结果",
    }


def run(args: argparse.Namespace) -> None:
    """先核对运行身份，再逐批生成或复用回答，最终由原生 Pipeline 评分。"""
    import fcntl
    import torch
    from llm_learning.qwen.response_cache import ResponseCache, atomic_new_json, digest, generation_statistics, plain

    config = read_json(CONFIG_DIR / "evaluation.json")
    if getattr(args, "adapter_dir", None):
        from llm_learning.qwen.evaluation_adapter import adapter_identity
        config["adapter"] = adapter_identity(args.adapter_dir, config)
    selected = args.tasks.split(",") if args.tasks else list(config["tasks"])
    if len(set(selected)) != len(selected) or any(key not in config["tasks"] for key in selected):
        raise ValueError("未知或重复任务")
    output = Path(args.output_dir).resolve()
    if output.exists() and not args.resume:
        raise FileExistsError(f"已有目录须显式 --resume，拒绝覆盖：{output}")
    if args.resume and not (output / "run.json").exists():
        raise FileNotFoundError("无法续跑：缺少 run.json")
    if importlib.metadata.version("lighteval") != config["lighteval_version"]:
        raise RuntimeError("LightEval 版本与冻结配置不同")
    from llm_learning.qwen import response_cache
    source_files = (Path(__file__), TASK_MODULE, Path(response_cache.__file__), Path(__file__).with_name("fast_stopping.py"),
                    Path(__file__).with_name("gsm8k_storage.py"))
    if config.get("adapter"):
        source_files += (Path(__file__).with_name("evaluation_adapter.py"),
                         Path(__file__).with_name("training_checks.py"))
    identity = {
        "config": config,
        "source_sha256": {str(path.relative_to(PROJECT_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files},
        "data_sha256": {name: hashlib.sha256((DATA_DIR / name).read_bytes()).hexdigest() for name in ("sources.json", "evaluation_tasks.json")},
        "versions": {key: importlib.metadata.version(key) for key in ("torch", "transformers", "datasets", "lighteval", "bitsandbytes", "accelerate", "langdetect", "flash-linear-attention", "fla-core", "causal-conv1d", "triton")},
        "python": platform.python_version(), "gpu": torch.cuda.get_device_name(),
        "cuda_launch_blocking": os.getenv("CUDA_LAUNCH_BLOCKING", "unset"),
        "torch_cuda": torch.version.cuda, "tasks": selected, "smoke_only": args.smoke_only,
    }
    if config.get("adapter"):
        identity["versions"]["peft"] = importlib.metadata.version("peft")
    if args.adaptive_scoring:
        identity["scoring_execution"] = {"oom_backoff": "halve", "minimum": 1, "scope": "per_task"}
    identity_sha256 = digest(identity)
    cache_identity = identity_sha256
    migration = None
    if args.migrate_scoring_oom and (not args.resume or not args.adaptive_scoring):
        raise ValueError("评分迁移须同时指定 --resume --adaptive-scoring")
    if args.resume:
        cache_identity, migration = resume_identity(output, identity, args.migrate_scoring_oom)
    print(json.dumps({"output": str(output), "tasks": selected, "resume": args.resume,
                      "identity_sha256": identity_sha256, "batch_size": config["batch_size"],
                      "cache_identity_sha256": cache_identity, "scoring_execution": identity.get("scoring_execution"),
                      "migration": migration is not None,
                      "save_policy": f"每批最多{config['batch_size']}个请求；fsync后原子发布；已保存批次不重算"}, ensure_ascii=False), flush=True)
    if args.dry_run:
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            atomic_new_json(output / "run.json", {"identity": identity, "identity_sha256": identity_sha256,
                                                "started_at_unix": time.time(), "pid": os.getpid()})
        if migration is not None:
            atomic_new_json(output / migration.get("migration_file", "scoring-oom-migration.json"), migration)
        atomic_new_json(output / f"attempt-{time.time_ns()}.json", {
            "resume": args.resume, "pid": os.getpid(), "started_at_unix": time.time(),
            "identity": identity, "identity_sha256": identity_sha256,
            "cache_identity_sha256": cache_identity,
        })
        if (output / "completed.json").exists():
            print("所选任务已全部完成，无需运行模型", flush=True)
            return
        from langdetect import DetectorFactory
        from lighteval.logging.evaluation_tracker import EvaluationTracker
        from lighteval.pipeline import ParallelismManager, Pipeline, PipelineParameters

        DetectorFactory.seed = config["seed"]
        model = load_model(config)
        model_record = {
            "class": type(model.model).__name__,
            "quantization": model.model.config.quantization_config.to_dict(),
            "attention_backend": model.model.config._attn_implementation,
            "linear_implementations": [list(item) for item in sorted({
                (module.recurrent_gated_delta_rule.__module__, module.recurrent_gated_delta_rule.__name__,
                 module.causal_conv1d_update.__module__, module.causal_conv1d_update.__name__)
                for module in model.model.modules() if hasattr(module, "recurrent_gated_delta_rule")
            })],
            "tensor_stopping": config.get("tensor_stopping", False),
        }
        if (output / "model.json").exists():
            if read_json(output / "model.json") != plain(model_record):
                raise ValueError("实际模型加载条件与原运行不同")
        else:
            atomic_new_json(output / "model.json", model_record)
        if args.smoke_only:
            smoke(model, output)
            return
        for key in selected:
            target = output / key
            if (target / "completed.json").exists():
                print(f"跳过已完成任务：{key}", flush=True)
                continue
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            model.response_cache = ResponseCache(
                target / "responses", {"run": cache_identity, "task": key},
                config["batch_size"], config["seed"], adaptive_scoring=args.adaptive_scoring,
            )
            tracker = EvaluationTracker(output_dir=str(target), save_details=True)
            # 上游会尝试清理这两个目录；本入口从不创建它们，不允许误删既有目录。
            for suffix in ("delta", "adapter"):
                cleanup_path = Path(f"{model.model_info.model_name}-{suffix}-applied")
                if cleanup_path.exists():
                    raise FileExistsError(f"上游清理路径已存在，停止运行：{cleanup_path}")
            pipeline = Pipeline(
                tasks=config["tasks"][key]["id"],
                pipeline_parameters=PipelineParameters(
                    launcher_type=ParallelismManager.NONE,
                    custom_tasks_directory="llm_learning.qwen.eval_tasks",
                    use_chat_template=config["use_chat_template"],
                ),
                evaluation_tracker=tracker, model=model,
            )
            count = sum(len(task.eval_docs()) for task in pipeline.task_dict.values())
            assert count == config["tasks"][key]["expected_rows"], (key, count)
            if key == "mmlu":
                assert len(pipeline.task_dict) == config["tasks"][key]["expected_subjects"]
            with torch.inference_mode():
                pipeline.evaluate()
            pipeline.save_and_push_results()
            pipeline.show_results()
            torch.cuda.synchronize()
            atomic_new_json(target / "completed.json", {
                "rows": count, "attempt_seconds": time.monotonic() - start,
                "computed_batches": model.response_cache.computed_batches,
                "reused_batches": model.response_cache.reused_batches,
                "generation_statistics": generation_statistics(target / "responses", model.tokenizer, config["max_length"]),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "scoring_limit": model.response_cache.scoring_limit if args.adaptive_scoring else None,
                "execution_identity_sha256": identity_sha256,
            })
            print(f"完成任务：{key}，结果目录：{target}", flush=True)
        atomic_new_json(output / "completed.json", {"tasks": selected, "finished_at_unix": time.time(),
                                                    "execution_identity_sha256": identity_sha256})


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tasks")
    parser.add_argument("--adapter-dir", help="已完成训练的adapter导出目录；默认只评估Base")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--adaptive-scoring", action="store_true", help="选择题评分遇 CUDA OOM 时减半计算批次")
    parser.add_argument("--migrate-scoring-oom", action="store_true", help="一次性批准已知 v5 运行迁移")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
