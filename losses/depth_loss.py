import torch


def depth_loss(prediction, target):
    prediction = prediction.squeeze(1)
    target = target.squeeze(1)
    valid = torch.isfinite(target) & (target > 0)
    if not valid.any():
        return prediction.sum() * 0.0
    return (prediction[valid] - target[valid]).abs().mean()
