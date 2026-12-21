import torch


class DepthMetrics:
    def __init__(self):
        self.abs_rel_sum = 0.0
        self.squared_error_sum = 0.0
        self.count = 0

    @torch.no_grad()
    def update(self, prediction, target):
        prediction = prediction.squeeze(1)
        target = target.squeeze(1)
        valid = torch.isfinite(target) & torch.isfinite(prediction) & (target > 0)
        if valid.any():
            raw_prediction = prediction[valid]
            predicted = raw_prediction.clamp_min(1e-6)
            expected = target[valid]
            self.abs_rel_sum += ((predicted - expected).abs() / expected).sum().item()
            self.squared_error_sum += ((raw_prediction - expected) ** 2).sum().item()
            self.count += int(valid.sum().item())

    def compute(self):
        if not self.count:
            return {"AbsRel": 0.0, "RMSE": 0.0}
        return {
            "AbsRel": self.abs_rel_sum / self.count,
            "RMSE": (self.squared_error_sum / self.count) ** 0.5,
        }
