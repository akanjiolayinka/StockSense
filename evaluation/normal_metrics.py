import torch
import torch.nn.functional as F


class NormalMetrics:
    def __init__(self):
        self.angle_sum = 0.0
        self.count = 0

    @torch.no_grad()
    def update(self, prediction, target):
        prediction = F.normalize(prediction, dim=1, eps=1e-6)
        valid = torch.isfinite(target).all(dim=1) & (target.norm(dim=1) > 0)
        if valid.any():
            cosine = (prediction * target).sum(dim=1).clamp(-1.0, 1.0)
            self.angle_sum += torch.rad2deg(torch.acos(cosine[valid])).sum().item()
            self.count += int(valid.sum().item())

    def compute(self):
        return {
            "mean_angle_deg": self.angle_sum / self.count if self.count else 0.0
        }
