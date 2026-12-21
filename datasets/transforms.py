import torch
import torch.nn.functional as F


class JointTransform:
    def __init__(
        self,
        image_size,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        horizontal_flip_probability=0.0,
    ):
        self.image_size = tuple(image_size)
        self.mean = torch.tensor(mean, dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(std, dtype=torch.float32)[:, None, None]
        self.horizontal_flip_probability = horizontal_flip_probability

    def __call__(self, sample):
        image = torch.from_numpy(sample["image"]).permute(2, 0, 1).float() / 255.0
        result = {
            "image": F.interpolate(
                image.unsqueeze(0),
                size=self.image_size,
                mode="bilinear",
                align_corners=False,
            ).squeeze(0),
        }
        for key in ("depth", "normals"):
            if key in sample:
                tensor = torch.from_numpy(sample[key]).float()
                if tensor.ndim == 2:
                    tensor = tensor.unsqueeze(0)
                mode = "nearest" if key == "depth" else "bilinear"
                resized = F.interpolate(
                    tensor.unsqueeze(0),
                    size=self.image_size,
                    mode=mode,
                    align_corners=False if mode == "bilinear" else None,
                ).squeeze(0)
                result[key] = resized

        if "semantic" in sample:
            semantic = torch.from_numpy(sample["semantic"]).long()[None, None].float()
            result["semantic"] = F.interpolate(
                semantic, size=self.image_size, mode="nearest"
            ).squeeze(0).squeeze(0).long()

        if torch.rand(()) < self.horizontal_flip_probability:
            result = {key: value.flip(-1) for key, value in result.items()}
            if "normals" in result:
                result["normals"][0].neg_()

        result["image"] = (result["image"] - self.mean) / self.std
        if "normals" in result:
            norms = result["normals"].norm(dim=0, keepdim=True).clamp_min(1e-6)
            result["normals"] = result["normals"] / norms
        return result
