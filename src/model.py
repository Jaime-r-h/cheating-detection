"""ResNet-18 that predicts whether a frame shows AI assistance."""

from pathlib import Path
from typing import cast

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class CheatingDetector(nn.Module):
    """ResNet-18 preentrenado con un logit de output

    Solo se entrenarán el último bloque residual y la cabeza
    """

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        backbone.requires_grad_(False)
        backbone.layer4.requires_grad_(True)
        backbone.fc = nn.Linear(backbone.fc.in_features, 1)
        self.backbone = cast(nn.Module, backbone)

    def train(self, mode: bool = True) -> "CheatingDetector":
        super().train(mode)
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = self.backbone(images)
        return logits.squeeze(1)

    def parameter_groups(
        self, head_lr: float = 1e-3, block_lr: float = 1e-5
    ) -> list[dict[str, object]]:
        named = list(self.backbone.named_parameters())
        head = [p for name, p in named if name.startswith("fc.")]
        block = [p for name, p in named if name.startswith("layer4.")]
        return [{"params": head, "lr": head_lr}, {"params": block, "lr": block_lr}]


def load_model(weights: Path, device: torch.device) -> CheatingDetector:
    model = CheatingDetector(pretrained=False)
    state = torch.load(weights, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()
