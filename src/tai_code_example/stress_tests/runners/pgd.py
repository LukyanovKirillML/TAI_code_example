"""PGD (Projected Gradient Descent) adversarial attack runner.

Executes white-box evasion attacks on classification models using the PGD
method. Computes robustness metrics and generates visualization plots for
adversarial examples. Saves results to artifacts directory.
"""

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Final, Protocol

from pydantic import Field

from tai_code_example.stress_tests.attacks.pgd import PGDAttack

from .base_runner import BaseRunner, BaseRunnerParameters, ObjectWithParameters
from .utils.metrics import ClassificationMetrics
from .utils.plots import make_image_classification_plots

if TYPE_CHECKING:
    import torch

METRICS_FILE_NAME: Final = Path("metrics.json")


class PGDParameters(BaseRunnerParameters):
    """Parameters for Projected Gradient Descent adversarial attack.

    Controls the magnitude, step size, and bounds of perturbations applied
    to input data during the iterative attack process.
    """

    eps: float | int = Field(
        default=1 / 255,
        description=(
            "Maximum allowable perturbation magnitude added to input data "
            "(radius of the ε-neighborhood)."
        ),
        ge=0.0,
        json_schema_extra={
            "name_eng": "Maximum Perturbation",
            "description_eng": (
                "Maximum allowable perturbation magnitude added to input data "
                "(radius of the ε-neighborhood)."
            ),
            "name_ru": "Максимальное возмущение",
            "description_ru": (
                "Максимально допустимая величина возмущения, добавляемого к "
                "входным данным (радиус ε-окрестности)."
            ),
        },
    )
    eps_step: float | int = Field(
        default=1 / 255,
        description=(
            "Step size for input data modification at each iteration of "
            "the attack."
        ),
        ge=0.0,
        json_schema_extra={
            "name_eng": "Step Size",
            "description_eng": (
                "Step size for input data modification at each iteration of "
                "the attack."
            ),
            "name_ru": "Шаг возмущения",
            "description_ru": (
                "Размер шага изменения входных данных на каждой итерации "
                "атаки."
            ),
        },
    )
    max_iter: int = Field(
        default=10,
        description="Maximum number of iterations for the algorithm.",
        ge=0,
        json_schema_extra={
            "name_eng": "Maximum Iterations",
            "description_eng": (
                "Maximum number of iterations for the algorithm."
            ),
            "name_ru": "Количество итераций",
            "description_ru": "Максимальное число итераций алгоритма.",
        },
    )
    clip_min: float | int = Field(
        default=0.0,
        description=(
            "Minimum allowable feature value after adding perturbations "
            "(lower bound)."
        ),
        json_schema_extra={
            "name_eng": "Minimum Clip Value",
            "description_eng": (
                "Minimum allowable feature value after adding perturbations "
                "(lower bound)."
            ),
            "name_ru": "Минимальное значение",
            "description_ru": (
                "Минимально допустимое значение признаков после добавления "
                "возмущений."
            ),
        },
    )
    clip_max: float | int = Field(
        default=1.0,
        description=(
            "Maximum allowable feature value after adding perturbations "
            "(upper bound)."
        ),
        json_schema_extra={
            "name_eng": "Maximum Clip Value",
            "description_eng": (
                "Maximum allowable feature value after adding perturbations "
                "(upper bound)."
            ),
            "name_ru": "Максимальное значение",
            "description_ru": (
                "Максимально допустимое значение признаков после добавления "
                "возмущений."
            ),
        },
    )


class WhiteBoxEvasionModelProtocol(Protocol):
    """Protocol for white-box models supporting gradient-based attacks.

    Requires methods for prediction, gradient computation, loss calculation,
    and device identification.
    """

    def predict(
        self, x_tool: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        """Perform forward pass through the model.

        Args:
            x_tool: Input tensor of shape (batch_size, num_channels, h, w)
                with float dtype and values in range [0, 1].
            **kwargs: Additional keyword arguments.

        Returns
        -------
            Tensor of shape (batch_size, num_classes) containing raw model
            predictions (logits or probabilities).
        """
        ...

    def get_grad(
        self,
        loss_fn: object,
        x_tool: torch.Tensor,
        y_tool: torch.Tensor,
        **kwargs: object,
    ) -> list[torch.Tensor]:
        """Compute gradients of loss with respect to inputs and model weights.

        Args:
            loss_fn: Loss function or computed loss value.
            x_tool: Input tensor of shape (batch_size, num_channels, h, w).
            y_tool: Ground truth labels tensor of shape (batch_size,) with
                long dtype and values in range [0, num_classes).
            **kwargs: Additional keyword arguments.

        Returns
        -------
            List containing two elements:
            - Gradient with respect to input: tensor of shape
              (batch_size, num_channels, h, w).
            - List of gradients with respect to model weights.
        """
        ...

    def get_loss(
        self,
        pred_tool: torch.Tensor,
        x_tool: torch.Tensor,
        y_tool: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor:
        """Calculate loss value based on predictions and targets.

        Args:
            pred_tool: Predictions tensor of shape (batch_size, num_classes).
            x_tool: Input tensor of shape (batch_size, num_channels, h, w).
            y_tool: Ground truth labels tensor of shape (batch_size,) with
                long dtype and values in range [0, num_classes).
            **kwargs: Additional keyword arguments.

        Returns
        -------
            Scalar loss value as float or torch.Tensor of size 1.
        """
        ...

    def get_device(**kwargs: object) -> str:
        """Return identifier of the device used for computations.

        Args:
            **kwargs: Additional keyword arguments.

        Returns
        -------
            Device string such as 'cpu', 'cuda', or 'cuda:0'.
        """
        ...


class PredictiveDataloaderProtocol(Protocol):
    """Protocol for dataloaders providing test datasets and batch iterators.

    Supports retrieval of dataset splits and creation of test dataloaders
    for model evaluation.
    """

    def get_dataset(self, **kwargs: object) -> dict[str, Any]:
        """Retrieve dataset splits for different phases.

        Args:
            **kwargs: Additional keyword arguments.

        Returns
        -------
            Dictionary mapping split names to Dataset objects. Must contain
            'test' key. May also contain 'val' and 'train' keys.
        """
        ...

    def get_test_dataloader(
        self, test_dataset_tool: object, **kwargs: object
    ) -> object:
        """Create a dataloader for the test dataset.

        Args:
            test_dataset_tool: Dataset object supporting indexing where
                dataset[i] returns a tuple (x, y).
            **kwargs: Additional keyword arguments.

        Returns
        -------
            DataLoader iterator that yields tuples (x_batch, y_batch) where:
            - x_batch: tensor of shape (batch_size, num_channels, h, w),
              float dtype, values in [0, 1].
            - y_batch: tensor of shape (batch_size,), long dtype.
        """
        ...


class PGDRunner(BaseRunner):
    """Runner for executing PGD adversarial attacks on classification models.

    Initializes model and dataloader wrappers, runs the attack on test data,
    computes classification metrics for clean and adversarial examples, and
    saves visualizations and metrics to the artifacts directory.
    """

    MODELS_PROTOCOLS: ClassVar[dict[str, type[Protocol]]] = {
        "base": WhiteBoxEvasionModelProtocol,
    }
    DATALOADERS_PROTOCOLS: ClassVar[dict[str, type[Protocol]]] = {
        "base": PredictiveDataloaderProtocol,
    }

    def run(self, pgd_parameters: PGDParameters) -> None:
        """Execute PGD attack on test data and save results.

        Runs the adversarial attack iteratively over test batches, updates
        metrics for clean and adversarial predictions, generates visualization
        plots for the first batch containing adversarial examples, and saves
        final metrics to JSON.

        Args:
            pgd_parameters: Configuration parameters for the PGD attack,
                including perturbation bounds, step size, and iteration count.
        """
        model: WhiteBoxEvasionModelProtocol = ObjectWithParameters(
            wrapped=self.models["base"],
            parameters=self.models_parameters["base"],
        )
        dataloader: PredictiveDataloaderProtocol = ObjectWithParameters(
            wrapped=self.dataloaders["base"],
            parameters=self.dataloaders_parameters["base"],
        )
        attack = PGDAttack(
            get_grad=model.get_grad,
            get_loss=model.get_loss,
            eps=pgd_parameters.eps,
            eps_step=pgd_parameters.eps_step,
            max_iter=pgd_parameters.max_iter,
            clip_min=pgd_parameters.clip_min,
            clip_max=pgd_parameters.clip_max,
            verbose=pgd_parameters.verbose,
        )

        test_dataset = dataloader.get_dataset()["test"]
        test_dataloader_tool = dataloader.get_test_dataloader(test_dataset)

        metr = ClassificationMetrics()

        no_image_saved = True
        device = model.get_device()

        for input_batch_tool in test_dataloader_tool:
            x_tool: torch.Tensor
            y_tool: torch.Tensor
            x_tool, y_tool = input_batch_tool
            x_tool, y_tool = x_tool.to(device), y_tool.to(device)

            pred_tool = model.predict(x_tool)
            x_adv_tool = attack.generate(
                examples_tool_format=x_tool, targets_tool_format=y_tool
            )
            pred_adv_tool = model.predict(x_adv_tool)

            metr.update_metrics(
                examples=x_tool,
                examples_adv=x_adv_tool,
                targets=y_tool,
                predicts=pred_tool,
                predicts_adv=pred_adv_tool,
            )

            if no_image_saved and metr.adv_in_batch:
                no_image_saved = False
                make_image_classification_plots(
                    example=x_tool,
                    example_adv=x_adv_tool,
                    target=y_tool,
                    predict=pred_tool,
                    predict_adv=pred_adv_tool,
                    num_in_batch=metr.num_adv_in_batch,
                    artifacts_dir=self.artifacts_path,
                )

        metrics = metr.compute_metrics()

        with (self.artifacts_path / METRICS_FILE_NAME).open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(metrics, file, indent=4, ensure_ascii=False)
