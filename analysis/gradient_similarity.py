import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from losses.multitask_loss import compute_task_losses
from training.trainer import get_device, make_loader, make_model
from utils.config import load_config


def gradient_cosine_similarity(model, losses):
    tasks = list(losses)
    parameters = [parameter for parameter in model.encoder.parameters() if parameter.requires_grad]
    vectors = {}
    for index, task in enumerate(tasks):
        gradients = torch.autograd.grad(
            losses[task],
            parameters,
            retain_graph=index < len(tasks) - 1,
            allow_unused=True,
        )
        vectors[task] = torch.cat(
            [
                (gradient if gradient is not None else torch.zeros_like(parameter))
                .detach()
                .reshape(-1)
                for gradient, parameter in zip(gradients, parameters)
            ]
        )
    return {
        first: {
            second: float(
                F.cosine_similarity(
                    vectors[first].unsqueeze(0), vectors[second].unsqueeze(0)
                ).item()
            )
            for second in tasks
        }
        for first in tasks
    }


def main():
    parser = argparse.ArgumentParser(
        description="Measure task-gradient cosine similarity on a shared encoder."
    )
    parser.add_argument("--config", default="configs/multitask.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="results/tables/gradient_similarity.json")
    args = parser.parse_args()
    config = load_config(args.config)
    device = get_device(config)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    tasks = tuple(checkpoint["tasks"])
    if len(tasks) < 2:
        raise ValueError("Gradient similarity requires a checkpoint with at least two tasks")
    model = make_model(config, tasks).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    batch = next(iter(make_loader(config, "validation", tasks)))
    batch = {key: value.to(device) for key, value in batch.items()}
    predictions = model(batch["image"])
    losses = compute_task_losses(
        predictions, batch, config["data"].get("ignore_index", 255)
    )
    similarities = gradient_cosine_similarity(model, losses)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(similarities, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(similarities, indent=2))


if __name__ == "__main__":
    main()
