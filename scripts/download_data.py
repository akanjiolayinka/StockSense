import argparse
import shutil
from pathlib import Path
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser(
        description="Download a dataset file from an explicitly supplied direct URL."
    )
    parser.add_argument("--url", required=True, help="Direct download URL for the dataset")
    parser.add_argument("--output", default="data/raw/nyu_depth_v2_labeled.mat")
    args = parser.parse_args()
    output = Path(args.output).expanduser()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".part")
    try:
        with urlopen(args.url, timeout=60) as response, temporary.open("wb") as file:
            shutil.copyfileobj(response, file)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Downloaded dataset to {output.resolve()}")


if __name__ == "__main__":
    main()
