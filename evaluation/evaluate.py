import argparse
import json
import time
from pathlib import Path

import torch

from evaluation.depth_metrics import DepthMetrics
from evaluation.normal_metrics import NormalMetrics
from evaluation.segmentation_metrics import SegmentationMetrics
from training.trainer import get_device, make_loader, make_model
from utils.config import load_config


def evaluate(config, checkpoint_path, split="test"):
    device = get_device(config)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    tasks = tuple(checkpoint["tasks"])
    model = make_model(config, tasks).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    loader = make_loader(config, split, tasks)
    metrics = {}
    if "segmentation" in tasks:
        metrics["segmentation"] = SegmentationMetrics(
            config["data"].get("num_classes", 40),
            config["data"].get("ignore_index", 255),
        )
    if "depth" in tasks:
        metrics["depth"] = DepthMetrics()
    if "normals" in tasks:
        metrics["normals"] = NormalMetrics()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    inference_seconds = 0.0
    image_count = 0

    with torch.inference_mode():
        for batch in loader:
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            predictions = model(batch["image"])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_seconds += time.perf_counter() - started
            image_count += batch["image"].shape[0]
            if "segmentation" in tasks:
                metrics["segmentation"].update(
                    predictions["segmentation"], batch["semantic"]
                )
            if "depth" in tasks:
                metrics["depth"].update(predictions["depth"], batch["depth"])
            if "normals" in tasks:
                metrics["normals"].update(predictions["normals"], batch["normals"])
    return {
        **{task: task_metrics.compute() for task, task_metrics in metrics.items()},
        "efficiency": {
            "trainable_parameters": sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            ),
            "inference_ms_per_image": (
                inference_seconds * 1000 / image_count if image_count else 0.0
            ),
            "peak_gpu_memory_mb": (
                torch.cuda.max_memory_allocated(device) / (1024**2)
                if device.type == "cuda"
                else 0.0
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained NYU model.")
    parser.add_argument("--config", default="configs/multitask.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    results = evaluate(load_config(args.config), args.checkpoint, args.split)
    rendered = json.dumps(results, indent=2)
    print(rendered)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
