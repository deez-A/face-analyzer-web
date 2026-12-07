from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision.models import efficientnet_b0

from .skin_config import TEXTURE_FEATURE_DIM

# Model #########################


class EfficientNetClassifier(nn.Module):
    def __init__(
        self, num_classes: int = 3, texture_dim: int = TEXTURE_FEATURE_DIM
    ) -> None:
        super().__init__()

        self.efficientnet = efficientnet_b0(weights=None)
        in_features = self.efficientnet.classifier[1].in_features
        self.efficientnet.classifier = nn.Identity()

        self.texture_branch = nn.Sequential(
            nn.Linear(texture_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 32),
            nn.ReLU(),
        )

        self.classifier = nn.Sequential(
            nn.Linear(in_features + 32, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, image: torch.Tensor, texture: torch.Tensor) -> torch.Tensor:
        image_features = self.efficientnet(image)
        texture_features = self.texture_branch(texture)
        return self.classifier(torch.cat([image_features, texture_features], dim=1))


def load_skin_model_state(
    model: EfficientNetClassifier, model_path: Path, device: torch.device
) -> None:
    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
