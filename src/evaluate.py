"""Compute the F1 score of the detector on the annotated videos of a split."""

import argparse
from pathlib import Path

import torch

from src.model import load_model
from src.predict import add_ablation_arguments, predict_frames, to_intervals
from src.preprocessing import load_labels

Interval = tuple[float, float]
Counts = tuple[int, int, int]


def iou(first: Interval, second: Interval) -> float:
    """Return the temporal intersection over union of two intervals."""
    overlap = max(0.0, min(first[1], second[1]) - max(first[0], second[0]))
    union = (first[1] - first[0]) + (second[1] - second[0]) - overlap
    return overlap / union


def assign(
    index: int,
    candidates: list[list[int]],
    owners: dict[int, int],
    visited: set[int],
) -> bool:
    """Find a match for a prediction, reassigning others if needed."""
    for target in candidates[index]:
        if target in visited:
            continue
        visited.add(target)
        if target not in owners or assign(owners[target], candidates, owners, visited):
            owners[target] = index
            return True
    return False


def count_matches(predicted: list[Interval], annotated: list[Interval]) -> Counts:
    """Return (TP, FP, FN), matching intervals one to one with IoU >= 0.5."""
    candidates = [
        [j for j, truth in enumerate(annotated) if iou(guess, truth) >= 0.5]
        for guess in predicted
    ]
    owners: dict[int, int] = {}
    for index in range(len(predicted)):
        assign(index, candidates, owners, set())
    tp = len(owners)
    return tp, len(predicted) - tp, len(annotated) - tp


def f1_score(tp: int, fp: int, fn: int) -> float:
    """Return the F1 score, or 0 if there is nothing to count."""
    return 2 * tp / max(2 * tp + fp + fn, 1)


def count_split(
    predictions: dict[str, list[tuple[float, float]]],
    labels: dict[str, list[Interval]],
    threshold: float,
    min_duration: float,
    window: int,
) -> Counts:
    """Add up TP, FP and FN over all the videos."""
    tp, fp, fn = 0, 0, 0
    for name, annotated in labels.items():
        predicted = to_intervals(predictions[name], threshold, min_duration, window)
        counts = count_matches(predicted, annotated)
        tp, fp, fn = tp + counts[0], fp + counts[1], fn + counts[2]
    return tp, fp, fn


def evaluate(args: argparse.Namespace) -> None:
    """Print TP, FP, FN and F1 over the split for each threshold."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.weights, device)
    labels = load_labels(args.split / "labels.json")
    height, width = args.image_size
    # The model runs only once per video, whatever the number of thresholds.
    predictions = {
        name: predict_frames(
            model, args.split / "videos" / name, device, (height, width)
        )
        for name in labels
    }
    for threshold in args.thresholds:
        tp, fp, fn = count_split(
            predictions, labels, threshold, args.min_duration, args.smooth_window
        )
        score = f1_score(tp, fp, fn)
        print(f"Threshold {threshold}: TP={tp} FP={fp} FN={fn} F1={score:.3f}")


def main() -> None:
    """Parse the command line and evaluate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=Path("data/val"))
    parser.add_argument("--weights", type=Path, default=Path("models/best.pt"))
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.5])
    add_ablation_arguments(parser)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
