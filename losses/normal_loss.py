import torch
import torch.nn.functional as F


def normal_loss(prediction, target):
    prediction = F.normalize(prediction, dim=1, eps=1e-6)
    target = F.normalize(target, dim=1, eps=1e-6)
    valid = torch.isfinite(target).all(dim=1) & (target.norm(dim=1) > 0)
    if not valid.any():
        return prediction.sum() * 0.0
    cosine = (prediction * target).sum(dim=1).clamp(-1.0, 1.0)
    return (1.0 - cosine[valid]).mean()
