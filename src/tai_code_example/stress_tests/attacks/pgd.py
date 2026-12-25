"""Projected Gradient Descent (PGD) adversarial attack implementation.

Generates adversarial examples by iteratively perturbing input data in the
direction of the loss gradient, constrained within an epsilon neighborhood.
"""

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Callable


class PGDAttack:
    """PGD Attack on model.

    Implements the Projected Gradient Descent method for generating adversarial
    examples. The attack iteratively updates perturbations based on gradients
    of the loss function with respect to the input, projecting them back into
    the allowed epsilon ball after each step.
    """

    def __init__(
        self,
        get_grad: Callable[[Callable, torch.Tensor, torch.Tensor], list[torch.Tensor]],
        get_loss: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        eps: float = 1 / 255,
        eps_step: float = 0.5 / 255,
        max_iter: int = 10,
        clip_min: float = 0.0,
        clip_max: float = 1.0,
        *,
        verbose: bool = False,
    ) -> None:
        """Initialize PGD attack parameters.

        Args:
            get_grad: Callable that returns model gradients. Takes loss
                function, input tensor, and target tensor. Returns list of
                gradient tensors.
            get_loss: Callable that computes loss value. Takes predictions,
                input tensor, and target tensor. Returns scalar loss tensor.
            eps: Maximum allowable magnitude of perturbation added to input
                data (radius of the epsilon-neighborhood).
            eps_step: Step size used to modify input data at each iteration.
            max_iter: Maximum number of iterations for the attack algorithm.
            clip_min: Minimum allowable feature value after adding
                perturbations.
            clip_max: Maximum allowable feature value after adding
                perturbations.
            verbose: Flag indicating whether to output detailed information
                about the attack process.
        """
        self.get_grad = get_grad
        self.get_loss = get_loss
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.eps = eps
        self.eps_step = eps_step
        self.max_iter = max_iter
        self.verbose = verbose

    def generate(
        self,
        examples_tool_format: torch.Tensor,
        targets_tool_format: torch.Tensor,
    ) -> torch.Tensor:
        """Generate adversarial examples for a batch of inputs.

        Performs iterative gradient-based perturbation within epsilon bounds.
        Starts with random initialization and refines perturbations using
        sign of gradients.

        Args:
            examples_tool_format: Input batch of examples with shape
                (batch_size, num_channels, height, width).
            targets_tool_format: Target labels with shape (batch_size,). Each
                element corresponds to the class target for the respective
                example.

        Returns
        -------
            Adversarial examples tensor with shape
            (batch_size, num_channels, height, width), clipped to
            [clip_min, clip_max].
        """
        examples_clean = examples_tool_format.clone().detach()
        perturbation = torch.empty_like(examples_clean).uniform_(
            -self.eps, self.eps
        ).requires_grad_()

        for _ in range(self.max_iter):
            current_input = (examples_clean + perturbation).clamp(
                self.clip_min, self.clip_max
            )
            grad = self.get_grad(
                self.get_loss,
                current_input,
                targets_tool_format,
            )[0]

            perturbation = (perturbation + self.eps_step * grad.sign()).detach()
            perturbation.data.clamp_(-self.eps, self.eps)

        examples_adv = (examples_clean + perturbation).detach()
        examples_adv.data.clamp_(self.clip_min, self.clip_max)
        return examples_adv
