import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(
        description="Plot train and validation losses from a training history JSON."
    )
    parser.add_argument("--history", required=True)
    parser.add_argument("--output", default="results/figures/loss_curves.png")
    args = parser.parse_args()
    with Path(args.history).open(encoding="utf-8") as file:
        history = json.load(file)
    if not history:
        raise ValueError("Training history is empty")
    epochs = [entry["epoch"] for entry in history]
    train = [entry["train"]["loss"] for entry in history]
    validation = [entry["validation"]["loss"] for entry in history]
    plt.plot(epochs, train, label="train")
    plt.plot(epochs, validation, label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("Weighted loss")
    plt.legend()
    plt.tight_layout()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=160)
    print(f"Saved loss plot to {output}")


if __name__ == "__main__":
    main()
