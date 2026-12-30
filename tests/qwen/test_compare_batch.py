"""批量对比只改变执行批次，不复用会被上游修改的请求对象。"""

from llm_learning.qwen.compare_batch import requests_for


def test_comparison_requests_are_fresh_and_keep_budget() -> None:
    rows = [{"question": "What is 2 + 3?", "answer": "2 + 3 = 5\n#### 5"}]
    first = requests_for(rows, 512)
    second = requests_for(rows, 512)
    assert first[0].context == second[0].context
    assert first[0].generation_size == second[0].generation_size == 512
    assert not first[0].do_sample
    first[0].stop_sequence.append("extra")
    assert second[0].stop_sequence == ["Question:"]
