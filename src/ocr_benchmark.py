"""Measure how long OCR takes on some extracted frames."""

import argparse
import statistics
import time
from pathlib import Path

import pytesseract
from PIL import Image


def time_ocr(path: Path) -> tuple[float, int]:
    """Return the seconds and the number of words read from one image."""
    with Image.open(path) as image:
        gray = image.convert("L")
    start = time.perf_counter()
    text = pytesseract.image_to_string(gray)
    return time.perf_counter() - start, len(text.split())


def main() -> None:
    """Time OCR on a sample of frames and extrapolate to a whole video."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, default=Path("data/train/frames"))
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--video-seconds", type=int, default=300)
    parser.add_argument("--tesseract", help="path to tesseract.exe")
    args = parser.parse_args()
    if args.tesseract:
        pytesseract.pytesseract.tesseract_cmd = args.tesseract

    images = sorted(args.frames.rglob("*.jpg"))
    if not images or args.samples < 1:
        parser.error("no frames to measure")
    sample = images[:: max(1, len(images) // args.samples)][: args.samples]
    results = [time_ocr(path) for path in sample]
    mean = statistics.mean(seconds for seconds, _ in results)
    words = statistics.mean(count for _, count in results)
    print(f"Images: {len(results)}, words per image: {words:.0f}")
    print(f"OCR time per image: {mean:.2f} s")
    print(
        f"All frames of a {args.video_seconds} s video at 1 fps, one at a time: "
        f"{mean * args.video_seconds:.0f} s"
    )


if __name__ == "__main__":
    main()
