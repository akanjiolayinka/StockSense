import argparse

from training.trainer import train_model
from utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Train a shared-encoder NYU model.")
    parser.add_argument("--config", default="configs/multitask.yaml")
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=("segmentation", "depth", "normals"),
        default=("segmentation", "depth", "normals"),
    )
    parser.add_argument("--name", default="joint")
    args = parser.parse_args()
    train_model(load_config(args.config), args.tasks, args.name)


if __name__ == "__main__":
    main()
