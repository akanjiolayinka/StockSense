import argparse
import json
from pathlib import Path


METRICS = {
    "segmentation": ("mIoU", True),
    "depth": ("AbsRel", False),
    "normals": ("mean_angle_deg", False),
}


def compare_transfer(independent, joint, neutral_threshold=0.01):
    report = {}
    for task, (metric, higher_is_better) in METRICS.items():
        if task not in independent or task not in joint:
            continue
        baseline = float(independent[task][metric])
        multi_task = float(joint[task][metric])
        if baseline == 0:
            relative_improvement = 0.0 if multi_task == 0 else None
        elif higher_is_better:
            relative_improvement = (multi_task - baseline) / abs(baseline)
        else:
            relative_improvement = (baseline - multi_task) / abs(baseline)
        if relative_improvement is None:
            result = "undetermined"
        elif relative_improvement > neutral_threshold:
            result = "positive"
        elif relative_improvement < -neutral_threshold:
            result = "negative"
        else:
            result = "neutral"
        report[task] = {
            "metric": metric,
            "independent": baseline,
            "joint": multi_task,
            "relative_improvement": relative_improvement,
            "transfer": result,
        }
    if not report:
        raise ValueError("The evaluation files have no task metrics in common")
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Compare joint-model metrics with independent task baselines."
    )
    parser.add_argument("--independent", required=True)
    parser.add_argument("--joint", required=True)
    parser.add_argument("--neutral-threshold", type=float, default=0.01)
    parser.add_argument("--output", default="results/tables/transfer_analysis.json")
    args = parser.parse_args()
    with Path(args.independent).open(encoding="utf-8") as file:
        independent = json.load(file)
    with Path(args.joint).open(encoding="utf-8") as file:
        joint = json.load(file)
    report = compare_transfer(independent, joint, args.neutral_threshold)
    rendered = json.dumps(report, indent=2)
    print(rendered)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
