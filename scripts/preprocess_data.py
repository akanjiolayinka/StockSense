import argparse
import json

from datasets.preprocessing import create_splits, inspect_dataset
from utils.config import load_config, resolve_path


def main():
    parser = argparse.ArgumentParser(
        description="Inspect the NYU v7.3 MAT file and create reproducible splits."
    )
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    data_config = config["data"]
    dataset_path = resolve_path(config, data_config["path"])
    details = inspect_dataset(dataset_path)
    split_path = resolve_path(config, data_config["split_file"])
    splits = create_splits(
        details["sample_count"],
        split_path,
        seed=config.get("seed", 42) if args.seed is None else args.seed,
        train_fraction=data_config.get("train_fraction", 0.7),
        validation_fraction=data_config.get("validation_fraction", 0.15),
    )
    details["split_sizes"] = {name: len(indices) for name, indices in splits.items()}
    details["split_file"] = str(split_path)
    print(json.dumps(details, indent=2))


if __name__ == "__main__":
    main()
