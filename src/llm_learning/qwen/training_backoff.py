"""训练batch减半的边界与恢复身份检查；不实现训练循环。"""

from copy import deepcopy
from pathlib import Path

from llm_learning.qwen.prepare_data import read_json
from llm_learning.qwen.training_checks import checkpoint_files


def smaller_batch(batch: int, accumulation: int) -> tuple[int, int]:
    if batch not in (2, 4, 8, 16) or batch * accumulation != 16:
        raise ValueError("batch=1或无效组合不能继续减半；每次更新须固定16条")
    return batch // 2, accumulation * 2


def validate_resume_identity(previous: dict, current: dict, allow_change: bool) -> bool:
    if previous == current:
        return False
    if not allow_change:
        raise ValueError("恢复的代码、模型、数据或训练条件与原运行不同")
    old = previous["training"]
    new = current["training"]
    before, after = old["per_device_train_batch_size"], new["per_device_train_batch_size"]
    if (before not in (2, 4, 8, 16) or after not in (1, 2, 4, 8)
            or after >= before or before % after
            or before * old["gradient_accumulation_steps"] != 16
            or after * new["gradient_accumulation_steps"] != 16):
        raise ValueError("只允许batch减半及对应累积增加，固定每次更新16条")
    normalized = deepcopy(current)
    for key in ("per_device_train_batch_size", "gradient_accumulation_steps"):
        normalized["training"][key] = old[key]
    if normalized != previous:
        raise ValueError("batch以外的恢复条件发生变化")
    return True


def ready_checkpoints(root: Path) -> list[Path]:
    """只使用原生保存完成后发布标记的checkpoint；不接收半写文件。"""
    result = []
    for marker in root.glob("attempt-*/checkpoint-*/checkpoint_ready.json"):
        path = marker.parent
        record = read_json(marker)
        state = read_json(path / "trainer_state.json")
        if record["global_step"] != state["global_step"]:
            raise ValueError("checkpoint完成标记与步数不一致")
        checkpoint_files(path)
        result.append(path)
    return sorted(result, key=lambda path: (read_json(path / "trainer_state.json")["global_step"], str(path)))
