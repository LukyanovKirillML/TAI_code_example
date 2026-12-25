"""Local ResNet18 example for image classification."""

import os
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models as models

from tai_code_example.defences.preprecessing.gausian_blur import gaussian_blur

LossFunction = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
]


class ResNet18(nn.Module):
    """ResNet18 with a classification head for the target classes."""

    def __init__(
        self, num_classes: int = 10, weights_path: str | None = None
    ) -> None:
        """Initialize from a local checkpoint or ImageNet backbone weights."""
        super().__init__()
        default_weights = models.ResNet18_Weights.IMAGENET1K_V1
        self.model = models.resnet18(
            weights=default_weights if weights_path is None else None
        )

        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

        if weights_path is not None:
            state_dict = torch.load(
                weights_path, map_location="cpu", weights_only=True
            )
            self.load_state_dict(state_dict)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits for an image batch."""
        return self.model(x)


class Resnet18Wrapper:
    """Expose the local inference, evaluation, and gradient interfaces."""

    def __init__(self, num_classes: int = 10) -> None:
        """Load the model and initialize evaluation state."""
        self.loss_fn = torch.nn.CrossEntropyLoss()

        model_path = os.environ.get("MODEL_WEIGHTS_PATH")
        weights_path = (
            model_path if model_path and Path(model_path).is_file() else None
        )
        self.model = ResNet18(num_classes, weights_path)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.total = 0
        self.correct = 0

    def get_device(self) -> str:
        """Return the device used by the model."""
        return self.device

    def predict(self, x_tool: torch.Tensor) -> torch.Tensor:
        """Predict class logits for a batch of images."""
        self.model.eval()
        with torch.no_grad():
            x_tool = gaussian_blur(x_tool, sigma=1.0) # Set gaussian blur component
            return self.model(x_tool.to(self.device))

    def get_grad(
        self,
        loss_fn: LossFunction,
        x_tool: torch.Tensor,
        y_tool: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Return the loss gradients for the input and model parameters."""
        self.model.eval()
        x_tool.requires_grad_()
        self.model.zero_grad()
        pred_tool = self.model(x_tool.to(self.device))
        loss = loss_fn(pred_tool, x_tool, y_tool)
        return torch.autograd.grad(loss, [x_tool, *self.model.parameters()])

    def get_loss(
        self,
        pred_tool: torch.Tensor,
        x_tool: torch.Tensor,  # noqa: ARG002 - Required by the TAI interface.
        y_tool: torch.Tensor,
    ) -> torch.Tensor:
        """Compute cross-entropy loss from logits and class labels."""
        pred_tool = pred_tool.to(self.device)
        y_tool = y_tool.to(self.device)
        return self.loss_fn(pred_tool, y_tool)
