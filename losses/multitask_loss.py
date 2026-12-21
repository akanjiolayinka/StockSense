from .depth_loss import depth_loss
from .normal_loss import normal_loss
from .segmentation_loss import segmentation_loss


def compute_task_losses(predictions, targets, ignore_index=255):
    functions = {
        "segmentation": lambda: segmentation_loss(
            predictions["segmentation"], targets["semantic"], ignore_index
        ),
        "depth": lambda: depth_loss(predictions["depth"], targets["depth"]),
        "normals": lambda: normal_loss(predictions["normals"], targets["normals"]),
    }
    return {task: functions[task]() for task in predictions}


def combine_task_losses(losses, weights):
    if not losses:
        raise ValueError("At least one task loss is required")
    missing = set(losses) - set(weights)
    if missing:
        raise KeyError(f"Missing loss weights for: {sorted(missing)}")
    return sum(loss * float(weights[task]) for task, loss in losses.items())
