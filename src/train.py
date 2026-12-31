"""Train the frame classifier and keep the weights with the best val loss."""

import argparse
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import IMAGE_SIZE, FrameDataset, build_transforms
from src.model import CheatingDetector

Loader = DataLoader[tuple[torch.Tensor, int]]


def positive_weight(split_dir: Path) -> torch.Tensor:
    """Return the negative/positive ratio to compensate class imbalance."""
    dataset = FrameDataset(split_dir, build_transforms(train=False))
    positives = sum(label for _, label in dataset.samples)
    if positives == 0:
        raise ValueError("The training set has no positive frames")
    return torch.tensor((len(dataset) - positives) / positives)


def build_loaders(
    data: Path, batch_size: int, augment: bool, size: tuple[int, int]
) -> tuple[Loader, Loader]:
    """Return the train and validation loaders."""
    train_set = FrameDataset(data / "train", build_transforms(augment, size))
    val_set = FrameDataset(data / "val", build_transforms(False, size))
    if len(val_set) == 0:
        raise ValueError("The validation set is empty")
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    return train_loader, DataLoader(val_set, batch_size=batch_size)


def run_epoch(
    model: nn.Module,
    loader: Loader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    """Run one pass and return the mean loss. Train only if given an optimizer."""
    model.train(optimizer is not None)
    total, count = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels in loader:
            logits = model(images.to(device))
            loss = criterion(logits, labels.float().to(device))
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(labels)
            count += len(labels)
    return total / count


def train_model(
    train_loader: Loader,
    val_loader: Loader,
    pos_weight: torch.Tensor,
    output: Path,
    epochs: int,
) -> None:
    """Train the model and save the weights with the best validation loss."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CheatingDetector().to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight).to(device)
    optimizer = torch.optim.AdamW(model.parameter_groups())
    output.parent.mkdir(parents=True, exist_ok=True)

    best = float("inf")
    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss = run_epoch(model, val_loader, criterion, device)
        print(f"Epoch {epoch}: train {train_loss:.4f}, val {val_loss:.4f}")
        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), output)


def main() -> None:
    """Parse the command line and train."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("models/best.pt"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--image-size", type=int, nargs=2, default=IMAGE_SIZE)
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    height, width = args.image_size
    train_loader, val_loader = build_loaders(
        args.data, args.batch_size, not args.no_augment, (height, width)
    )
    weight = positive_weight(args.data / "train")
    train_model(train_loader, val_loader, weight, args.output, args.epochs)


if __name__ == "__main__":
    main()
