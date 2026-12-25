"""Example script for running PGD adversarial attack on CIFAR-10.

IMPORTANT: Before running this script, you must:

1. Navigate to the project root directory.
2. Open model and dataloader README files
   (models/resnet18/Readme.md and dataloaders/cifar10/Readme.md) and verify
   that all dependencies are correctly installed.
3. Check for the presence of required configuration files and resources.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, ".")

from dataloaders.cifar10.cifar10 import Cifar10Wrapper
from models.resnet18.resnet18 import Resnet18Wrapper
from tai_code_example.stress_tests.runners.pgd import PGDParameters, PGDRunner


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the PGD stress test runner.

    Returns
    -------
        Parsed arguments namespace containing artifacts_path.
    """
    parser = argparse.ArgumentParser(description="PGD Stress Test Runner")
    parser.add_argument(
        "--artifacts_path",
        type=Path,
        default=".pgd_artifacts",
        help="Path to save artifacts (default: .pgd_artifacts)",
    )
    return parser.parse_args()


def main() -> None:
    """Execute PGD attack on ResNet18 model with CIFAR-10 dataset.

    Initializes model and dataloader wrappers, configures the PGD runner
    with default parameters, and executes the adversarial attack routine.
    Results are saved to the specified artifacts directory.
    """
    args = parse_args()

    model = Resnet18Wrapper()
    dataloader = Cifar10Wrapper()

    models = {"base": model}
    models_parameters = {"base": {}}
    dataloaders = {"base": dataloader}
    dataloaders_parameters = {"base": {}}

    runner = PGDRunner(
        models=models,
        models_parameters=models_parameters,
        dataloaders=dataloaders,
        dataloaders_parameters=dataloaders_parameters,
        artifacts_path=args.artifacts_path,
    )
    parameters = PGDParameters()

    runner.run(parameters)


if __name__ == "__main__":
    main()
