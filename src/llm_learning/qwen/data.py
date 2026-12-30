"""将公开数学数据映射为 TRL 支持的对话数据格式。"""

from __future__ import annotations

from typing import Mapping


def gsm8k_to_prompt_completion(
    record: Mapping[str, str],
) -> dict[str, list[dict[str, str]]]:
    """把一条 GSM8K 样本映射为 conversational prompt-completion。"""
    return {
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
