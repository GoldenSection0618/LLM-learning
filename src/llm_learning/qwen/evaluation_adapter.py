"""把已完成训练的未合并adapter接入既有评估，冻结产物身份。"""

from pathlib import Path
import hashlib

from llm_learning.qwen.prepare_data import read_json
from llm_learning.qwen.training_checks import adapter_state, state_digest


def adapter_identity(directory: str, config: dict) -> dict:
    """核对基础模型来源；文件内容摘要进入评估缓存身份。"""
    path = Path(directory).resolve()
    run = read_json(path / "run.json")
    completed = read_json(path / "training_completed.json")
    peft = read_json(path / "adapter_config.json")
    model = run["model"]
    if (Path(model["model_name_or_path"]).resolve() != Path(config["model_dir"]).resolve()
            or model["model_revision"] != config["model_revision"]
            or Path(peft["base_model_name_or_path"]).resolve() != Path(config["model_dir"]).resolve()
            or peft.get("revision") != config["model_revision"]):
        raise ValueError("adapter的基础模型或revision与评估不符")
    if completed["status"] not in ("training_complete", "planned_stop"):
        raise ValueError("缺少成功训练记录")
    names = ["adapter_config.json", "adapter_model.safetensors", "adapter_digest.json",
             "run.json", "training_completed.json"]
    expected = read_json(path / "adapter_digest.json")["sha256"]
    if run["training"].get("load_best_model_at_end"):
        selection = read_json(path / "selection.json")
        if selection["adapter_sha256"] != expected:
            raise ValueError("所选adapter摘要不一致")
        names.append("selection.json")
    hashes = {}
    for name in names:
        with (path / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"directory": str(path), "files_sha256": hashes, "tensor_sha256": expected,
            "representation": "unmerged_adapter", "training_global_step": completed["global_step"]}


def attach_adapter(model, snapshot: dict):
    """使用PEFT原生接口；不合并、不让LightEval另建权重副本。"""
    from peft import PeftModel
    model = PeftModel.from_pretrained(
        model, snapshot["directory"], autocast_adapter_dtype=False, is_trainable=False,
    )
    if state_digest(adapter_state(model)) != snapshot["tensor_sha256"]:
        raise ValueError("实际加载adapter与记录不一致")
    # LightEval只接收原生模型类；内部模型保留已注入的LoRA层，没有合并或删除adapter。
    return model.get_base_model()
