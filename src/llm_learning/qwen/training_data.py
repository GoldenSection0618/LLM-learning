"""为现有公开样本附加官方模板选项，不改写问题、答案或模板。"""

from datasets import DatasetDict


def with_template_options(dataset: DatasetDict, enable_thinking: bool) -> DatasetDict:
    """将同一模板选项交给 TRL，避免 9B 默认思考前缀的分词边界差异。"""
    return DatasetDict({
        name: rows.add_column("chat_template_kwargs", [{"enable_thinking": enable_thinking}] * len(rows))
        for name, rows in dataset.items()
    })
