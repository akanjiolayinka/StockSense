import argparse
import subprocess
import sys

from utils.config import load_config


def run(command):
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(
        description="Run independent, joint, and pairwise NYU training baselines."
    )
    parser.add_argument("--baseline-config", default="configs/baseline.yaml")
    parser.add_argument("--multitask-config", default="configs/multitask.yaml")
    parser.add_argument("--pairwise-config", default="configs/pairwise.yaml")
    parser.add_argument(
        "--mode", choices=("all", "independent", "joint", "pairwise"), default="all"
    )
    args = parser.parse_args()
    python = sys.executable

    if args.mode in ("all", "independent"):
        for task in ("segmentation", "depth", "normals"):
            run(
                [
                    python,
                    "-m",
                    "training.train_single_task",
                    "--config",
                    args.baseline_config,
                    "--task",
                    task,
                ]
            )
    if args.mode in ("all", "joint"):
        run(
            [
                python,
                "-m",
                "training.train_multitask",
                "--config",
                args.multitask_config,
                "--name",
                "joint",
            ]
        )
    if args.mode in ("all", "pairwise"):
        pairwise_config = load_config(args.pairwise_config)
        pairs = pairwise_config.get("experiments", {}).get("pairwise", [])
        if not pairs:
            raise ValueError("No task pairs configured in the pairwise YAML file")
        for tasks in pairs:
            name = "pair_" + "_".join(tasks)
            run(
                [
                    python,
                    "-m",
                    "training.train_multitask",
                    "--config",
                    args.pairwise_config,
                    "--tasks",
                    *tasks,
                    "--name",
                    name,
                ]
            )


if __name__ == "__main__":
    main()
