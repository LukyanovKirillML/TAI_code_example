"""
Visualization utilities for adversarial examples.

This module provides functions to visualize and save results of adversarial attacks
for ml image classification task.

The module supports:
- Image classification: Shows original vs adversarial images, noise magnitude,
  and important pixels (top 20% of noise)

All visualization functions save their output to the specified artifacts directory
using predefined filenames IMAGE_EXAMPLE_NAME.
"""


from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import torch

IMAGE_EXAMPLE_NAME: Final = "example.png"


def conversion_to_numpy(x: torch.Tensor) -> np.ndarray:
    """
    Convert a PyTorch tensor to a NumPy array.

    Detaches the tensor from the computation graph and moves it to CPU
    before converting to NumPy format.

    Parameters
    ----------
    x: torch.Tensor
        Input PyTorch tensor to be converted.

    Returns
    -------
    np.ndarray
        NumPy array containing the same data as the input tensor.

    Raises
    ------
    TypeError
        If the input is not a PyTorch tensor.
    """
    if not torch.is_tensor(x):
        msg = f"Required torch.Tensor, not {type(x)}"
        raise TypeError(msg)
    return x.detach().cpu().numpy()


def make_image_classification_plots(
    example: torch.Tensor,
    example_adv: torch.Tensor,
    target: torch.Tensor,
    predict: torch.Tensor,
    predict_adv: torch.Tensor,
    num_in_batch: int,
    artifacts_dir: str = ".",
) -> None:
    """
    Save image with image classification results with adversarial examples.

    Creates a 2x2 subplot figure showing:
    - Top left: Original image with its predicted class
    - Top right: Adversarial image with its predicted class
    - Bottom left: Magnitude of noise added (difference between images)
    - Bottom right: Binary mask of the most important pixels (top 20% of noise)

    Parameters
    ----------
    example: torch.Tensor
        Batch of original images. Shape: (batch_size, channels, height, width).
    example_adv: torch.Tensor
        Batch of adversarial images. Shape: (batch_size, channels, height, width).
    target: torch.Tensor
        Batch of true labels. Shape: (batch_size,).
    predict: torch.Tensor
        Batch of model predictions for original images. Shape: (batch_size, n_classes).
    predict_adv: torch.Tensor
        Batch of model predictions for adversarial images. Shape: (batch_size, n_classes).
    num_in_batch: int
        Index of the specific example to visualize from the batch.
    artifacts_dir: str, default='.'
        Directory path where the visualization image will be saved.
    """
    example = conversion_to_numpy(example[num_in_batch])
    example_adv = conversion_to_numpy(example_adv[num_in_batch])
    target = conversion_to_numpy(target[num_in_batch])
    predict = conversion_to_numpy(predict[num_in_batch])
    predict_adv = conversion_to_numpy(predict_adv[num_in_batch])

    f, (ax1, ax2) = plt.subplots(2, 2, sharey=False)

    f.set_figwidth(8)
    f.set_figheight(8)

    ex = example.transpose((1, 2, 0))
    adv_ex = example_adv.transpose((1, 2, 0))
    true_label = target
    lab = predict.argmax().item()
    adv_lab = predict_adv.argmax().item()

    differ = np.abs(ex - adv_ex)

    diff_on_image = differ.sum(2)

    k = int(np.ceil(diff_on_image.size * 0.2))
    theshold = np.partition(diff_on_image.reshape(-1), -k)[-k]

    diff_on_image = np.logical_and(diff_on_image >= theshold, diff_on_image > 1e-9)

    differ /= differ.max()

    ax1[0].imshow(ex)
    ax1[1].imshow(adv_ex)

    plt.suptitle(f"True label = {true_label}")

    ax1[0].set_title(f"Predicted_label = {lab}")
    ax1[1].set_title(f"Adversarial_label = {adv_lab}")

    ax2[0].imshow(differ, cmap="hot")
    ax2[0].set_title("Noise")

    ax2[1].imshow(diff_on_image, cmap="hot")
    ax2[1].set_title("Important pixels")

    f.savefig(f"{artifacts_dir}/{IMAGE_EXAMPLE_NAME}")
