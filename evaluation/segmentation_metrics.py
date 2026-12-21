import torch


class SegmentationMetrics:
    def __init__(self, num_classes, ignore_index=255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    @torch.no_grad()
    def update(self, prediction, target):
        predicted = prediction.argmax(dim=1).reshape(-1).cpu()
        target = target.reshape(-1).cpu()
        valid = (target != self.ignore_index) & (target >= 0) & (target < self.num_classes)
        encoded = target[valid] * self.num_classes + predicted[valid]
        self.confusion += torch.bincount(
            encoded, minlength=self.num_classes**2
        ).reshape(self.num_classes, self.num_classes)

    def compute(self):
        confusion = self.confusion.float()
        true_positive = confusion.diag()
        union = confusion.sum(0) + confusion.sum(1) - true_positive
        valid = union > 0
        return {
            "mIoU": (true_positive[valid] / union[valid]).mean().item()
            if valid.any()
            else 0.0,
            "pixel_accuracy": (true_positive.sum() / confusion.sum()).item()
            if confusion.sum() > 0
            else 0.0,
        }
