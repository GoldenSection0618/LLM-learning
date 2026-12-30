"""固定划分、上游任务复用和真实数据入口的检查。"""

import pytest

from llm_learning.qwen.prepare_data import PROJECT_ROOT, read_json, selected_file, validate_split


def test_existing_split_is_complete_and_disjoint() -> None:
    manifest = read_json(PROJECT_ROOT / "docs/stages/08_distillation/configs/gsm8k_split_v1.json")
    validate_split(manifest)
    manifest["development_row_ids"][0] = manifest["training_row_ids"][0]
    with pytest.raises(AssertionError):
        validate_split(manifest)


def test_download_scope_excludes_unneeded_variants() -> None:
    assert selected_file("gsm8k", "main/train-00000-of-00001.parquet")
    assert not selected_file("gsm8k", "socratic/train-00000-of-00001.parquet")
    assert not selected_file("truthfulqa_multiple_choice", "generation/validation.parquet")
    assert not selected_file("mmlu", "all/auxiliary_train-00000-of-00001.parquet")


def test_task_pinning_preserves_upstream_prompt_and_scoring() -> None:
    from lighteval.tasks import default_tasks
    from llm_learning.qwen.eval_tasks import TASKS_TABLE

    assert len(TASKS_TABLE) == 61
    gsm8k = next(task for task in TASKS_TABLE if task.name == "gsm8k")
    assert gsm8k.prompt_function is default_tasks.gsm8k_lighteval.prompt_function
    assert gsm8k.metric[0].sample_level_fn is default_tasks.gsm8k_lighteval.metric[0].sample_level_fn
    assert gsm8k.hf_revision == "740312add88f781978c0658806c59bc2815b9866"
    assert default_tasks.gsm8k_lighteval.generation_size == 256
    math_task = next(task for task in TASKS_TABLE if task.name == "math_500")
    assert [metric.metric_name for metric in math_task.metric] == ["math_pass@1:1_samples"]
    assert len(default_tasks.math_500.metric) == 2
