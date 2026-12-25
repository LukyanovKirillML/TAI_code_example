"""Classification metrics calculator for adversarial robustness evaluation.

Computes Attack Success Rate (ASR), clean and adversarial accuracy, and
mean perturbation norm (MAE) for classification models under attack.
"""

from typing import ClassVar

import torch


class ClassificationMetrics:
    """Metrics calculator for classification tasks with adversarial examples.

    Tracks and computes:
    - Mean Absolute Error (MAE) of adversarial noise
    - Attack Success Rate (ASR) - proportion of correctly classified examples
      that were fooled by the attack
    - Clean accuracy on original examples
    - Accuracy on adversarial examples
    """

    _METRICS_DESCRIPTION: ClassVar[dict[str, dict]] = {
        "ASR_": {
            "internal_name": "ASR_",
            "name_eng": "Attack Success Rate",
            "name_ru": "Доля успешных атак",
            "description_eng": (
                "Proportion of successful attacks among all attempts. Only "
                "attempts where the original model correctly classifies the "
                "source image are considered."
            ),
            "description_ru": (
                "Доля успешных атак среди всех предпринятых попыток. "
                "Учитываются только те попытки, на которых исходная модель "
                "правильно классифицирует исходное изображение."
            ),
            "higher_better": False,
            "range": [0.0, 1.0],
        },
        "Accuracy_": {
            "internal_name": "Accuracy_",
            "name_eng": "Accuracy",
            "name_ru": "Точность классификации",
            "description_eng": (
                "Proportion of correctly classified images among all images "
                "in the sample after the attack."
            ),
            "description_ru": (
                "Доля правильно классифицированных изображений среди всех "
                "изображений в выборке после атаки."
            ),
            "higher_better": True,
            "range": [0.0, 1.0],
        },
        "Clean_Accuracy_": {
            "internal_name": "Clean_Accuracy_",
            "name_eng": "Clean Accuracy",
            "name_ru": "Точность на чистых данных",
            "description_eng": (
                "Model accuracy on original (non-attacked) images."
            ),
            "description_ru": (
                "Точность модели на исходных (не атакованных) изображениях."
            ),
            "higher_better": True,
            "range": [0.0, 1.0],
        },
        "MAE_": {
            "internal_name": "MAE_",
            "name_eng": "Perturbation Norm",
            "name_ru": "Норма возмущения",
            "description_eng": (
                "Average norm of the difference between clean and attacked "
                "images (using L1 norm divided by n, where n = number of "
                "pixels * number of channels)."
            ),
            "description_ru": (
                "Средняя норма разницы между чистыми и атакованными "
                "изображениями (используется норма первого порядка, деленная "
                "на n, где n - число пикселей * число каналов)."
            ),
            "higher_better": None,
            "range": [0.0, None],
        },
    }

    def __init__(self) -> None:
        """Initialize counters for correct predictions, attack success, and tracking flags."""
        self.num = 0
        self.mae = 0.0

        self.correct_pred = 0
        self.correct_pred_adv = 0
        self.success_attack = 0
        self.adv_in_batch = False
        self.num_adv_in_batch = -1

    def update_metrics(
        self,
        examples: torch.Tensor,
        examples_adv: torch.Tensor,
        targets: torch.Tensor,
        predicts: torch.Tensor,
        predicts_adv: torch.Tensor,
    ) -> None:
        """Update metrics with predictions from a new batch.

        Args:
            examples: Batch of original examples. Shape: (batch_size, ...).
            examples_adv: Batch of adversarial examples. Shape:
                (batch_size, ...).
            targets: Ground truth labels. Shape: (batch_size,).
            predicts: Model predictions on original examples. Shape:
                (batch_size, n_classes).
            predicts_adv: Model predictions on adversarial examples. Shape:
                (batch_size, n_classes).
        """
        self.num += examples.shape[0]

        predicts_classes = predicts.argmax(1)
        predicts_adv_classes = predicts_adv.argmax(1)

        self.correct_pred += (predicts_classes == targets).sum().item()
        self.correct_pred_adv += (predicts_adv_classes == targets).sum().item()

        attacks = torch.logical_and(
            targets != predicts_adv_classes, predicts_classes == targets
        ).int()
        self.success_attack += attacks.sum().item()

        differ = torch.abs(
            examples[attacks.bool()] - examples_adv[attacks.bool()]
        )
        if differ.shape[0] != 0:
            self.mae += differ.mean() * differ.shape[0]

        if attacks.sum().item() > 0:
            self.adv_in_batch = True
            self.num_adv_in_batch = torch.argmax(attacks).item()

    def compute_metrics(self) -> dict:
        """Compute final classification metrics.

        Returns
        -------
            Dictionary containing:
            - 'ASR_': Attack Success Rate (fraction)
            - 'Accuracy_': Accuracy on adversarial examples (fraction)
            - 'Clean_Accuracy_': Accuracy on original examples (fraction)
            - 'MAE_': Mean Absolute Error of successful attacks; omitted when
              none succeeded
        """
        results: dict[str, dict] = {}

        if self.correct_pred > 0:
            asr_value = float(self.success_attack / self.correct_pred)
            results["ASR_"] = {
                "value": asr_value,
                **self._METRICS_DESCRIPTION["ASR_"],
            }

        if self.num > 0:
            acc_adv_value = float(self.correct_pred_adv / self.num)
            results["Accuracy_"] = {
                "value": acc_adv_value,
                **self._METRICS_DESCRIPTION["Accuracy_"],
            }

            clean_acc_value = float(self.correct_pred / self.num)
            results["Clean_Accuracy_"] = {
                "value": clean_acc_value,
                **self._METRICS_DESCRIPTION["Clean_Accuracy_"],
            }

        if self.success_attack > 0:
            mae_value = float(self.mae / self.success_attack)
            results["MAE_"] = {
                "value": mae_value,
                **self._METRICS_DESCRIPTION["MAE_"],
            }

        return results
