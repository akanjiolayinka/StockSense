import torch

from losses.multitask_loss import combine_task_losses, compute_task_losses
from models.multitask_model import MultiTaskModel


def test_multitask_model_returns_dense_predictions_at_input_resolution():
    model = MultiTaskModel(
        num_classes=5,
        tasks=("segmentation", "depth", "normals"),
        decoder_channels=32,
    )
    image = torch.randn(2, 3, 64, 96)
    targets = {
        "semantic": torch.randint(0, 5, (2, 64, 96)),
        "depth": torch.ones(2, 1, 64, 96),
        "normals": torch.nn.functional.normalize(
            torch.randn(2, 3, 64, 96), dim=1
        ),
    }
    predictions = model(image)
    losses = compute_task_losses(predictions, targets)
    combine_task_losses(losses, {"segmentation": 1, "depth": 1, "normals": 1}).backward()

    assert predictions["segmentation"].shape == (2, 5, 64, 96)
    assert predictions["depth"].shape == (2, 1, 64, 96)
    assert predictions["normals"].shape == (2, 3, 64, 96)
    assert (predictions["depth"] > 0).all()
    assert model.encoder.layer4[1].conv2.weight.grad is not None
