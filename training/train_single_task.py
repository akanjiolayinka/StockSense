import argparse

from training.trainer import train_model
from utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Train an independent NYU task model.")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument(
        "--task", required=True, choices=("segmentation", "depth", "normals")
    )
    args = parser.parse_args()
    train_model(load_config(args.config), (args.task,), f"independent_{args.task}")


if __name__ == "__main__":
    main()
