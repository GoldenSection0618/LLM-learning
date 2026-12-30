"""阶段 10 Qwen 数据薄适配测试。"""

from llm_learning.qwen.data import gsm8k_to_prompt_completion


def test_gsm8k_to_prompt_completion_preserves_public_fields() -> None:
    record = {
        "question": "A box has 3 red balls and 2 blue balls. How many balls are there?",
        "answer": "There are 3 + 2 = 5 balls.\n#### 5",
    }

    converted = gsm8k_to_prompt_completion(record)

    assert converted == {
        "prompt": [
            {
                "role": "user",
                "content": record["question"],
            }
        ],
        "completion": [
            {
                "role": "assistant",
                "content": record["answer"],
            }
        ],
    }
