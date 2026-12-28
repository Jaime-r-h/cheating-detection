import csv
from collections.abc import Callable
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

IMAGE_SIZE = (384, 672) 
MEAN = (0.485, 0.456, 0.406) # Normalizar para ImageNet
STD = (0.229, 0.224, 0.225)

Transform = Callable[[Image.Image], torch.Tensor]


def build_transforms(train: bool, size: tuple[int, int] = IMAGE_SIZE) -> Transform:
    """Build the preprocessing pipeline, with light augmentation for training."""
    steps: list[v2.Transform] = [v2.ToImage(), v2.Resize(size, antialias=True)]
    if train:
        steps += [
            v2.ColorJitter(brightness=0.2, contrast=0.2),
            v2.RandomAffine(degrees=0, translate=(0.02, 0.02), scale=(0.95, 1.05)),
        ]
    steps += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
    pipeline = v2.Compose(steps)

    def apply(image: Image.Image) -> torch.Tensor:
        output: torch.Tensor = pipeline(image)
        return output

    return apply


class FrameDataset(Dataset[tuple[torch.Tensor, int]]):
    """Frames listed in frames.csv, each with a binary label."""

    def __init__(self, split_dir: Path, transform: Transform) -> None:
        with (split_dir / "frames.csv").open(newline="", encoding="utf-8") as file:
            self.samples = [
                (split_dir / "frames" / row["frame"], int(row["label"]))
                for row in csv.DictReader(file)
            ]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label
