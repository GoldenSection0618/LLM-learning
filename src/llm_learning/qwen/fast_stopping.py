"""使用原生张量匹配，保留 LightEval 的窗口、历史命中和整批停止方式。"""

from functools import lru_cache

import torch
from transformers import StopStringCriteria, StoppingCriteria, StoppingCriteriaList


@lru_cache(maxsize=16)
def cached_matcher(tokenizer, sequence, device_type):
    """同一 tokenizer 和停止文字复用匹配器，GPU 上编译合并张量操作。"""
    matcher = StopStringCriteria(tokenizer, [sequence])
    if device_type == "cuda":
        return torch.compile(matcher, fullgraph=True, mode="reduce-overhead")
    return matcher


class TensorMultiTokenEOSCriteria(StoppingCriteria):
    """对原停止窗口的各个前缀匹配，避免逐 token 回 CPU 解码。"""

    def __init__(self, sequence, tokenizer, batch):
        self.start = batch.input_ids.shape[1]
        self.window = len(tokenizer.encode(sequence, add_special_tokens=False))
        self.matcher = cached_matcher(tokenizer, sequence, batch.input_ids.device.type)
        self.done = torch.zeros(batch.input_ids.shape[0], dtype=torch.bool, device=batch.input_ids.device)

    def __call__(self, input_ids, scores, **kwargs):
        recent = input_ids[:, self.start:][:, -self.window:]
        # 原实现匹配窗口内任意位置，原生匹配器只匹配末端；遍历窗口前缀保持该区别。
        for end in range(1, recent.shape[1] + 1):
            self.done |= self.matcher(recent[:, :end].contiguous(), scores)
        return self.done.all().expand_as(self.done)


def tensor_stop_sequences_criteria(tokenizer, stop_sequences, batch):
    """每种停止文字分别累计全批命中，与 LightEval 原组合方式一致。"""
    return StoppingCriteriaList([
        TensorMultiTokenEOSCriteria(sequence, tokenizer, batch)
        for sequence in stop_sequences
    ])


def install_tensor_stopping():
    """仅替换本进程上游工厂入口，不修改 site-packages 或评分代码。"""
    from lighteval.models.transformers import transformers_model

    transformers_model.stop_sequences_criteria = tensor_stop_sequences_criteria
