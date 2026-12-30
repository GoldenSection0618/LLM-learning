"""仅在 CPU 上检查真实样本经 TRL 模板和 collator 后的训练标签。"""

import hashlib
from types import SimpleNamespace

import torch
from llm_learning.qwen.gsm8k_storage import load_gsm8k_split, load_gsm8k_conversational
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

from llm_learning.qwen.prepare_data import DATA_DIR, write_new_json
from llm_learning.qwen.training_data import with_template_options


def main() -> None:
    """直接调用安装版本的预处理函数，不复制模板管线或 collator。"""
    output = DATA_DIR / "training_labels_check.json"
    if output.exists():
        raise FileExistsError(output)
    raw = load_gsm8k_split()
    converted = with_template_options(load_gsm8k_conversational(), enable_thinking=False)
    report = {}
    for size in ("2B", "9B"):
        model_dir = f"/root/autodl-tmp/stage10-models/Qwen3.5-{size}-Base"
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        tokenizer.eos_token = "<|im_end|>"
        args = SFTConfig(output_dir="unused-cpu-check", use_cpu=True, bf16=False, report_to="none", max_length=None, shuffle_dataset=False, completion_only_loss=True)
        collator = DataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id, completion_only_loss=True)
        records = []
        for split in ("train", "development"):
            samples = converted[split].select(range(3))
            prepared = SFTTrainer._prepare_dataset(SimpleNamespace(_is_vlm=False), samples, tokenizer, args, False, None, f"{size}-{split}-cpu-check")
            batch = collator([prepared[index] for index in range(len(prepared))])
            for index, item in enumerate(prepared):
                public = raw[split][index]
                example = samples[index]
                assert example["prompt"][0]["content"] == public["question"]
                assert example["completion"][0]["content"] == public["answer"]
                prompt_ids = tokenizer.apply_chat_template(example["prompt"], tokenize=True, add_generation_prompt=True, return_dict=False, **example["chat_template_kwargs"])
                boundary = len(prompt_ids)
                assert item["input_ids"][:boundary] == prompt_ids
                assert bool(torch.all(batch["labels"][index, :boundary] == -100))
                end = len(item["input_ids"])
                assert bool(torch.equal(batch["labels"][index, boundary:end], batch["input_ids"][index, boundary:end]))
                assert bool(torch.all(batch["labels"][index, end:] == -100))
                assert 0 < boundary < end <= 2048
                text = tokenizer.decode(item["input_ids"])
                assert public["answer"] in text and "####" in text
                records.append({"split": split, "row_in_split": index, "prompt_tokens": boundary, "completion_tokens": end-boundary, "padded_length": batch["input_ids"].shape[1], "prompt_and_padding_labels": -100, "public_answer_preserved": True})
        report[size] = {"template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(), "checks": records}
    report["scope"] = "两种模型各检查 train/development 前3条；CPU模板和标签检查，不证明训练稳定性，也不证明全部样本无截断。"
    write_new_json(output, report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
