"""Save Grad-CAM heatmaps showing what drives the "AI assistance" logit."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from cv2.typing import MatLike
from PIL import Image
from torch.nn import functional

from src.dataset import IMAGE_SIZE, build_transforms
from src.model import CheatingDetector, load_model
from src.preprocessing import sample_frames


def grad_cam(
    model: CheatingDetector, image: torch.Tensor
) -> tuple[torch.Tensor, float]:
    """Return the heatmap in [0, 1] of one image (3, H, W) and its probability."""
    activations: list[torch.Tensor] = []
    layer = model.backbone.get_submodule("layer4")
    handle = layer.register_forward_hook(
        lambda _module, _inputs, output: activations.append(output)
    )
    try:
        with torch.enable_grad():
            logit = model(image.unsqueeze(0).requires_grad_(True))
            (gradient,) = torch.autograd.grad(logit.sum(), activations[0])
    finally:
        handle.remove()
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = functional.relu((weights * activations[0]).sum(dim=1, keepdim=True))
    cam = functional.interpolate(cam, size=image.shape[1:], mode="bilinear")
    cam = cam.squeeze().detach()
    cam = cam / cam.max().clamp(min=1e-8)
    return cam.cpu(), float(torch.sigmoid(logit).item())


def overlay(frame: MatLike, cam: torch.Tensor) -> MatLike:
    """Blend the heatmap over the original BGR frame."""
    height, width = frame.shape[:2]
    heat = (cam.numpy() * 255).astype(np.uint8)
    colored = cv2.applyColorMap(cv2.resize(heat, (width, height)), cv2.COLORMAP_JET)
    return cv2.addWeighted(frame, 0.6, colored, 0.4, 0.0)


def main() -> None:
    """Parse the command line and save one heatmap per requested second."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--times", type=int, nargs="+", required=True, help="seconds")
    parser.add_argument("--weights", type=Path, default=Path("models/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("outputs/gradcam"))
    parser.add_argument("--image-size", type=int, nargs=2, default=IMAGE_SIZE)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.weights, device)
    height, width = args.image_size
    transform = build_transforms(False, (height, width))
    args.output.mkdir(parents=True, exist_ok=True)
    pending = set(args.times)
    for timestamp, frame in sample_frames(args.video, 1.0):
        second = int(timestamp)
        if second not in pending:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        cam, probability = grad_cam(model, transform(Image.fromarray(rgb)).to(device))
        path = args.output / f"{args.video.stem}_{second}s.jpg"
        if not cv2.imwrite(str(path), overlay(frame, cam)):
            raise OSError(f"Cannot write image: {path}")
        print(f"{path}: probability {probability:.3f}")
        pending.remove(second)
        if not pending:
            break


if __name__ == "__main__":
    main()
