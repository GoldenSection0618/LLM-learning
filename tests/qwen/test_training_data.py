"""官方模板选项只附加配置，不修改公开样本。"""

from datasets import Dataset, DatasetDict

from llm_learning.qwen.training_data import with_template_options


def test_template_options_leave_public_fields_and_source_unchanged() -> None:
    source = DatasetDict({"train": Dataset.from_list([{
        "prompt": [{"role": "user", "content": "1 + 1?"}],
        "completion": [{"role": "assistant", "content": "1 + 1 = 2\n#### 2"}],
    }])})
    result = with_template_options(source, enable_thinking=False)
    assert "chat_template_kwargs" not in source["train"].column_names
    assert result["train"][0]["prompt"] == source["train"][0]["prompt"]
    assert result["train"][0]["completion"] == source["train"][0]["completion"]
    assert result["train"][0]["chat_template_kwargs"] == {"enable_thinking": False}
