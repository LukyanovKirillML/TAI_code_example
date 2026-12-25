"""Gaussian blur filter for PyTorch tensors.

Provides a separable Gaussian blur implementation using reflected boundary
conditions to minimize edge artifacts. The filter decomposes the 2D Gaussian
kernel into horizontal and vertical 1D convolutions for computational efficiency.
"""

import torch
from torch.nn import functional


def gaussian_blur(images: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """Apply separable Gaussian filtering with reflected boundaries.

    Args:
        images: Input tensor of shape (B, C, H, W).
        sigma: Standard deviation of the Gaussian kernel. Must be positive.

    Returns
    -------
        Blurred tensor with the same shape as input.
    """
    if sigma <= 0:
        return images

    radius = max(1, round(3 * sigma))
    coords = torch.arange(
        -radius, radius + 1, dtype=images.dtype, device=images.device
    )
    kernel = torch.exp(-(coords**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()

    channels = images.shape[1]
    horizontal = kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
    vertical = kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1)

    padded = functional.pad(images, (radius, radius, 0, 0), mode="reflect")
    blurred = functional.conv2d(padded, horizontal, groups=channels)
    padded = functional.pad(blurred, (0, 0, radius, radius), mode="reflect")
    return functional.conv2d(padded, vertical, groups=channels)
