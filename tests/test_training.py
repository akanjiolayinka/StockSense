import torch
import torch.nn as nn
import torch.nn.functional as F

from training.trainer import run_epoch


class TinyMultiTaskModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv2d(3, 8, 3, padding=1)
        self.heads = nn.ModuleDict(
            {
                "segmentation": nn.Conv2d(8, 4, 1),
                "depth": nn.Conv2d(8, 1, 1),
                "normals": nn.Conv2d(8, 3, 1),
            }
        )

    def forward(self, image):
        features = F.relu(self.encoder(image))
        outputs = {task: head(features) for task, head in self.heads.items()}
        outputs["depth"] = F.softplus(outputs["depth"])
        return outputs


def test_training_epoch_updates_parameters_and_returns_finite_losses():
    model = TinyMultiTaskModel()
    initial_weight = model.encoder.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = {
        "image": torch.randn(2, 3, 16, 16),
        "semantic": torch.randint(0, 4, (2, 16, 16)),
        "depth": torch.ones(2, 1, 16, 16),
        "normals": F.normalize(torch.randn(2, 3, 16, 16), dim=1),
    }

    metrics = run_epoch(
        model,
        [batch],
        ("segmentation", "depth", "normals"),
        {"segmentation": 1.0, "depth": 1.0, "normals": 1.0},
        torch.device("cpu"),
        optimizer=optimizer,
        amp=True,
    )

    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert not torch.equal(initial_weight, model.encoder.weight.detach())
