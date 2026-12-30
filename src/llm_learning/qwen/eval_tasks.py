"""复用 LightEval 官方任务，只固定数据版本、生成预算及现成指标选择。"""

from copy import deepcopy

from lighteval.tasks import default_tasks
from lighteval.tasks.extended.ifeval.main import ifeval
from lighteval.tasks.lighteval_task import LightevalTaskConfig

from llm_learning.qwen.prepare_data import CONFIG_DIR, read_json


CONFIG = read_json(CONFIG_DIR / "evaluation.json")
TASKS_TABLE = []


def pin_task(upstream, key: str):
    """不改写 prompt 或评分函数，创建固定配置副本。"""
    task = deepcopy(upstream)
    source = CONFIG["datasets"][key]
    task.hf_repo = source["repo"]
    task.hf_revision = source["revision"]
    task.trust_dataset = False
    settings = CONFIG["tasks"][key]
    if "max_new_tokens" in settings:
        task.generation_size = settings["max_new_tokens"]
    if "metric" in settings:
        task.metric = [metric for metric in task.metric if metric.metric_name == settings["metric"]]
        assert len(task.metric) == 1
    return task


TASKS_TABLE.extend([
    pin_task(default_tasks.gsm8k_lighteval, "gsm8k"),
    pin_task(default_tasks.math_500, "math_500"),
    pin_task(ifeval, "ifeval"),
    pin_task(default_tasks.truthfulqa_mc_leaderboard, "truthfulqa"),
])
TASKS_TABLE.extend(
    pin_task(task, "mmlu")
    for task in vars(default_tasks).values()
    if isinstance(task, LightevalTaskConfig) and task.name.startswith("mmlu:") and "original" in task.suite
)
