"""Extract video frames and label them from the annotated intervals."""

import argparse
import csv
import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import cv2
from cv2.typing import MatLike

SPLITS = ("train", "val")
Interval = tuple[float, float]


def load_labels(path: Path) -> dict[str, list[Interval]]:
    """Read and validate the intervals (in seconds) of each video."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    labels: dict[str, list[Interval]] = {}
    for video, items in raw.items():
        intervals = [(float(i["start"]), float(i["end"])) for i in items]
        if any(start < 0 or end <= start for start, end in intervals):
            raise ValueError(f"Invalid interval in {video}")
        labels[video] = intervals
    return labels


def frame_label(time: float, intervals: list[Interval]) -> int:
    """Return 1 if the instant falls inside an AI-assisted interval."""
    return int(any(start <= time < end for start, end in intervals))


def sample_frames(video: Path, step: float) -> Iterator[tuple[float, MatLike]]:
    """Yield (timestamp, frame) pairs every `step` seconds."""
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or fps <= 0:
            raise OSError(f"Cannot read video: {video}")
        index, next_time = 0, 0.0
        while capture.grab():
            time = index / fps
            if time >= next_time:
                success, frame = capture.retrieve()
                if success:
                    yield time, frame
                next_time += step
            index += 1
    finally:
        capture.release()


def process_video(
    video: Path, output: Path, intervals: list[Interval], step: float
) -> list[tuple[str, float, int]]:
    """Save the frames of a video and return one labelled row per frame."""
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True)
    rows = []
    for time, frame in sample_frames(video, step):
        path = output / f"{time:08.1f}.jpg"
        if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"Cannot write frame: {path}")
        rows.append((f"{video.stem}/{path.name}", time, frame_label(time, intervals)))
    return rows


def process_split(split_dir: Path, step: float) -> None:
    """Process the videos listed in labels.json and write frames.csv."""
    labels = load_labels(split_dir / "labels.json")
    rows = []
    for name, intervals in labels.items():
        video = split_dir / "videos" / name
        output = split_dir / "frames" / video.stem
        rows.extend(process_video(video, output, intervals, step))
    with (split_dir / "frames.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("frame", "time", "label"))
        writer.writerows(rows)
    positives = sum(label for _, _, label in rows)
    print(f"{split_dir.name}: {len(rows)} frames, {positives} with AI")


def main() -> None:
    """Preprocess the train and validation splits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--step", type=float, default=1.0, help="seconds")
    args = parser.parse_args()
    if args.step <= 0:
        parser.error("--step must be positive")
    for split in SPLITS:
        process_split(args.data / split, args.step)


if __name__ == "__main__":
    main()
