import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from datasets import NYUDepthV2Dataset
from datasets.transforms import JointTransform
from losses.multitask_loss import combine_task_losses, compute_task_losses
from models import MultiTaskModel
from utils.config import resolve_path


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(config):
    requested = config["training"].get("device", "auto")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def make_loader(config, split, tasks, augment=False):
    data_config = config["data"]
    transform = JointTransform(
        image_size=data_config["image_size"],
        horizontal_flip_probability=0.5 if augment else 0.0,
    )
    dataset = NYUDepthV2Dataset(
        path=resolve_path(config, data_config["path"]),
        tasks=tasks,
        split_file=resolve_path(config, data_config["split_file"]),
        split=split,
        transform=transform,
        labels_key=data_config.get("labels_key", "auto"),
        class_mapping=(
            resolve_path(config, data_config["class_mapping"])
            if data_config.get("class_mapping")
            else None
        ),
        num_classes=data_config.get("num_classes", 40),
        ignore_index=data_config.get("ignore_index", 255),
    )
    return DataLoader(
        dataset,
        batch_size=data_config["batch_size"],
        shuffle=augment,
        num_workers=data_config.get("workers", 0),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=data_config.get("workers", 0) > 0,
    )


def make_model(config, tasks):
    model_config = config["model"]
    return MultiTaskModel(
        num_classes=config["data"].get("num_classes", 40),
        tasks=tasks,
        pretrained=model_config.get("pretrained", False),
        decoder_channels=model_config.get("decoder_channels", 128),
    )


def _move_batch(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def run_epoch(
    model,
    loader,
    tasks,
    weights,
    device,
    optimizer=None,
    grad_clip=None,
    amp=False,
    scaler=None,
    ignore_index=255,
):
    training = optimizer is not None
    model.train(training)
    amp_enabled = amp and device.type == "cuda"
    totals = {task: 0.0 for task in tasks}
    total_loss = 0.0
    batches = 0

    for batch in loader:
        batch = _move_batch(batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                predictions = model(batch["image"])
                losses = compute_task_losses(
                    predictions, batch, ignore_index=ignore_index
                )
                loss = combine_task_losses(losses, weights)
            if training:
                if scaler is not None and amp_enabled:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                if grad_clip is not None:
                    if scaler is not None and amp_enabled:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                if scaler is not None and amp_enabled:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

        total_loss += loss.detach().item()
        for task, value in losses.items():
            totals[task] += value.detach().item()
        batches += 1

    if batches == 0:
        raise RuntimeError("The selected dataset split is empty")
    return {
        "loss": total_loss / batches,
        **{task: value / batches for task, value in totals.items()},
    }


def train_model(config, tasks, run_name):
    tasks = tuple(tasks)
    set_seed(config.get("seed", 42))
    device = get_device(config)
    model = make_model(config, tasks).to(device)
    training_config = config["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config["learning_rate"],
        weight_decay=training_config.get("weight_decay", 0.0),
    )
    weights = config.get("loss_weights", {})
    train_loader = make_loader(config, "train", tasks, augment=True)
    validation_loader = make_loader(config, "validation", tasks)
    output_dir = resolve_path(config, training_config["output_dir"]) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = resolve_path(config, training_config["log_dir"]) / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    amp_enabled = training_config.get("amp", False) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    writer = SummaryWriter(log_dir=str(log_dir))
    best_loss = float("inf")
    history = []

    try:
        for epoch in range(1, training_config["epochs"] + 1):
            epoch_started = time.perf_counter()
            train_metrics = run_epoch(
                model,
                train_loader,
                tasks,
                weights,
                device,
                optimizer=optimizer,
                grad_clip=training_config.get("gradient_clip_norm"),
                amp=training_config.get("amp", False),
                scaler=scaler,
                ignore_index=config["data"].get("ignore_index", 255),
            )
            validation_metrics = run_epoch(
                model,
                validation_loader,
                tasks,
                weights,
                device,
                amp=training_config.get("amp", False),
                ignore_index=config["data"].get("ignore_index", 255),
            )
            record = {
                "epoch": epoch,
                "train": train_metrics,
                "validation": validation_metrics,
                "epoch_seconds": time.perf_counter() - epoch_started,
            }
            history.append(record)
            for name, value in train_metrics.items():
                writer.add_scalar(f"train/{name}", value, epoch)
            for name, value in validation_metrics.items():
                writer.add_scalar(f"validation/{name}", value, epoch)
            writer.add_scalar("timing/epoch_seconds", record["epoch_seconds"], epoch)
            checkpoint = {
                "epoch": epoch,
                "tasks": tasks,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_loss": validation_metrics["loss"],
                "config": {
                    key: value for key, value in config.items() if not key.startswith("_")
                },
            }
            torch.save(checkpoint, output_dir / "last.pt")
            if validation_metrics["loss"] < best_loss:
                best_loss = validation_metrics["loss"]
                torch.save(checkpoint, output_dir / "best.pt")
            with (output_dir / "history.json").open("w", encoding="utf-8") as file:
                json.dump(history, file, indent=2)
            print(
                f"{run_name} epoch {epoch}/{training_config['epochs']} "
                f"train={train_metrics['loss']:.4f} "
                f"validation={validation_metrics['loss']:.4f}",
                flush=True,
            )
    finally:
        writer.close()
    return output_dir / "best.pt"
