"""在 GPU 计分前核对全部现成任务、数据版本、样本数和指纹。"""

import hashlib
import inspect
from pathlib import Path

from lighteval.tasks.registry import Registry, taskinfo_selector
from lighteval.tasks.lighteval_task import LightevalTask

from llm_learning.qwen.prepare_data import CONFIG_DIR, DATA_DIR, read_json, write_new_json


def main() -> None:
    """使用实际任务加载路径，保存可复查的配置记录。"""
    output = DATA_DIR / "evaluation_tasks.json"
    if output.exists():
        raise FileExistsError(output)
    config = read_json(CONFIG_DIR / "evaluation.json")
    registry = Registry(custom_tasks="llm_learning.qwen.eval_tasks")
    result = {}
    for key, settings in config["tasks"].items():
        names, _ = taskinfo_selector(settings["id"], registry)
        tasks = registry.get_task_dict(names)
        LightevalTask.load_datasets(list(tasks.values()), dataset_loading_processes=4)
        records = []
        for name, task in tasks.items():
            docs = task.eval_docs()
            source = Path(inspect.getsourcefile(task.cfg.prompt_function))
            records.append({
                "id": name, "rows": len(docs),
                "dataset": task.dataset_path, "revision": task.dataset_revision,
                "subset": task.dataset_config_name,
                "fingerprints": {split: rows._fingerprint for split, rows in task.dataset.items()},
                "prompt": task.cfg.prompt_function.__name__,
                "prompt_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "metrics": [metric.metric_name for metric in task.metrics],
                "generation_size": task.generation_size,
                "evaluation_splits": task.evaluation_split,
            })
        count = sum(item["rows"] for item in records)
        assert count == settings["expected_rows"], (key, count)
        if key == "mmlu":
            assert len(records) == settings["expected_subjects"]
        result[key] = records
        print(f"{key}: {count} 条，{len(records)} 个任务，核对通过", flush=True)
    write_new_json(output, result)


if __name__ == "__main__":
    main()
