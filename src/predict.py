"""Detect the AI-assisted intervals of a video with a trained model."""

import argparse
import json
import time
from pathlib import Path
from statistics import median_low

import cv2
import torch
from PIL import Image

from src.dataset import IMAGE_SIZE, build_transforms
from src.model import CheatingDetector, load_model
from src.preprocessing import sample_frames

Interval = tuple[float, float]

STEP = 1.0  # seconds between frames, as in preprocessing
MIN_DURATION = 2.0  # shorter detections are discarded
SMOOTH_WINDOW = 3  # frames; 1 disables smoothing


def predict_batch(
    model: CheatingDetector, images: list[torch.Tensor], device: torch.device
) -> list[float]:
    """Return the probability of AI for a batch of transformed frames."""
    with torch.inference_mode():
        logits = model(torch.stack(images).to(device))
    probabilities: list[float] = torch.sigmoid(logits).cpu().tolist()
    return probabilities


def predict_frames(
    model: CheatingDetector,
    video: Path,
    device: torch.device,
    size: tuple[int, int] = IMAGE_SIZE,
    batch_size: int = 16,
) -> list[tuple[float, float]]:
    """Return (time, probability of AI) for each sampled frame of a video."""
    transform = build_transforms(False, size)
    times: list[float] = []
    probabilities: list[float] = []
    batch: list[torch.Tensor] = []
    for timestamp, frame in sample_frames(video, STEP):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        times.append(timestamp)
        batch.append(transform(Image.fromarray(rgb)))
        if len(batch) == batch_size:
            probabilities += predict_batch(model, batch, device)
            batch = []
    if batch:
        probabilities += predict_batch(model, batch, device)
    return list(zip(times, probabilities, strict=True))


def smooth(
    predictions: list[tuple[float, float]], window: int = SMOOTH_WINDOW
) -> list[tuple[float, float]]:
    """Apply a median filter to the probabilities over time."""
    half = window // 2
    values = [probability for _, probability in predictions]
    smoothed = []
    for i, (timestamp, _) in enumerate(predictions):
        neighbours = slice(max(0, i - half), i + half + 1)
        smoothed.append((timestamp, median_low(values[neighbours])))
    return smoothed


def to_intervals(
    predictions: list[tuple[float, float]],
    threshold: float,
    min_duration: float = MIN_DURATION,
    window: int = SMOOTH_WINDOW,
) -> list[Interval]:
    """Merge consecutive positive frames into (start, end) intervals."""
    intervals: list[Interval] = []
    for timestamp, probability in smooth(predictions, window):
        if probability < threshold:
            continue
        if intervals and timestamp - intervals[-1][1] < STEP / 2:
            intervals[-1] = (intervals[-1][0], timestamp + STEP)
        else:
            intervals.append((timestamp, timestamp + STEP))
    return [(start, end) for start, end in intervals if end - start >= min_duration]


def add_ablation_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options shared by prediction and evaluation."""
    parser.add_argument("--image-size", type=int, nargs=2, default=IMAGE_SIZE)
    parser.add_argument("--min-duration", type=float, default=MIN_DURATION)
    parser.add_argument("--smooth-window", type=int, default=SMOOTH_WINDOW)


def main() -> None:
    """Parse the command line and print the detected intervals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("models/best.pt"))
    parser.add_argument("--threshold", type=float, default=0.5)
    add_ablation_arguments(parser)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.weights, device)
    began = time.perf_counter()
    height, width = args.image_size
    predictions = predict_frames(model, args.video, device, (height, width))
    intervals = to_intervals(
        predictions, args.threshold, args.min_duration, args.smooth_window
    )
    print(json.dumps([{"start": s, "end": e} for s, e in intervals]))
    print(f"Runtime: {time.perf_counter() - began:.1f} s")


if __name__ == "__main__":
    main()
