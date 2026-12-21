from pathlib import Path

import yaml


def load_config(path):
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must contain a YAML mapping: {config_path}")
    config["_config_dir"] = str(config_path.parent)
    return config


def resolve_path(config, value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(config["_config_dir"]).parent / path
    return path.resolve()
