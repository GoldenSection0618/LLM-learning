"""比较上游与张量停止规则，不依赖某个本地模型目录。"""

from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast
from lighteval.models.transformers.transformers_model import MultiTokenEOSCriteria
from llm_learning.qwen.fast_stopping import TensorMultiTokenEOSCriteria


@pytest.fixture(scope="module")
def tokenizer():
    """构造覆盖本测试停止文字的轻量 tokenizer。"""
    vocabulary = {
        "<pad>": 0,
        "<eos>": 1,
        "<unk>": 2,
        "abcdef": 3,
        "answer": 4,
        "Question": 5,
        ":": 6,
        "next": 7,
        "中文答案": 8,
        "x": 9,
        "no": 10,
        "stop": 11,
        "here": 12,
        "<|endoftext|>": 13,
        "<|im_end|>": 14,
        "Question:": 15,
    }
    backend = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
        additional_special_tokens=["Question:", "<|endoftext|>", "<|im_end|>"],
    )


@pytest.mark.parametrize("stop", ["Question:", "<|endoftext|>", "<|im_end|>"])
def test_stopping_matches_upstream(tokenizer, stop):
    texts = ["answer " + stop + " next", "中文答案\n" + stop + "x", "no stop here", stop + stop]
    encoded = [tokenizer.encode(text, add_special_tokens=False) for text in texts]
    batch = SimpleNamespace(input_ids=torch.zeros((len(texts), 2), dtype=torch.long))
    old = MultiTokenEOSCriteria(stop, tokenizer, batch=batch)
    new = TensorMultiTokenEOSCriteria(stop, tokenizer, batch)
    for end in range(1, max(map(len, encoded)) + 1):
        ids = torch.tensor([[0, 0] + (row + [tokenizer.eos_token_id] * end)[:end] for row in encoded])
        expected = old(ids, None)
        actual = new(ids, None)
        assert actual.tolist() == [expected] * len(texts)
        assert new.done.tolist() == old.done_tracker
