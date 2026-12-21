import torch.nn.functional as F


def segmentation_loss(prediction, target, ignore_index=255):
    if not (target != ignore_index).any():
        return prediction.sum() * 0.0
    return F.cross_entropy(prediction, target.long(), ignore_index=ignore_index)
