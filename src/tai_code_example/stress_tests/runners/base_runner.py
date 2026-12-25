"""Base classes and protocols for adversarial attack runners.

Defines the abstract base class for runners, parameter models, and protocols
for model and dataloader interfaces. Provides a wrapper class for injecting
parameters into method calls dynamically.
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from pathlib import Path


@runtime_checkable
class BaseModelProtocol(Protocol):
    """Protocol for base model instances used in runners."""

    ...


@runtime_checkable
class BaseDataloaderProtocol(Protocol):
    """Protocol for base dataloader instances used in runners."""

    ...


class BaseRunnerParameters(BaseModel):
    """Base parameters for runner configuration.

    Attributes
    ----------
        verbose: Flag indicating whether to display detailed information
            about the attack progress.
    """

    verbose: bool = Field(
        default=False,
        description=(
            "Flag indicating whether to display detailed information about "
            "the attack progress."
        ),
        json_schema_extra={
            "name_eng": "Verbose Output",
            "description_eng": (
                "Flag indicating whether to display detailed information about "
                "the attack progress."
            ),
            "name_ru": "Подробный вывод",
            "description_ru": (
                "Флаг, определяющий, нужно ли выводить подробную информацию "
                "\u043e ходе атаки."
            ),
        },
    )


class BaseRunner(ABC):
    """Abstract base class for adversarial attack runners.

    Manages initialization of models, dataloaders, and artifacts path.
    Enforces definition of protocol mappings in subclasses.

    Attributes
    ----------
        MODELS_PROTOCOLS: Mapping of model roles to their required protocols.
        DATALOADERS_PROTOCOLS: Mapping of dataloader roles to their required
            protocols.
    """

    MODELS_PROTOCOLS: dict[str, type[BaseModelProtocol]] | None
    DATALOADERS_PROTOCOLS: dict[str, type[BaseDataloaderProtocol]] | None

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Validate subclass definition.

        Ensures that required class variables are defined in the subclass.

        Args:
            **kwargs: Additional keyword arguments passed to superclass.

        Raises
        ------
            TypeError: If MODELS_PROTOCOLS or DATALOADERS_PROTOCOLS are not
                defined in the subclass.
        """
        super().__init_subclass__(**kwargs)

        if "MODELS_PROTOCOLS" not in cls.__dict__:
            msg = (
                f"Class {cls.__name__} must define class variable "
                "'MODELS_PROTOCOLS'"
            )
            raise TypeError(msg)
        if "DATALOADERS_PROTOCOLS" not in cls.__dict__:
            msg = (
                f"Class {cls.__name__} must define class variable "
                "'DATALOADERS_PROTOCOLS'"
            )
            raise TypeError(msg)

    def __init__(
        self,
        models: dict[str, Any],
        models_parameters: dict[str, dict[str, dict[str, Any]]],
        dataloaders: dict[str, Any],
        dataloaders_parameters: dict[str, dict[str, dict[str, Any]]],
        artifacts_path: Path,
    ) -> None:
        """Initialize the runner with models, dataloaders, and paths.

        Args:
            models: Dictionary mapping role names to model instances.
            models_parameters: Nested dictionary of parameters for each model
                method.
            dataloaders: Dictionary mapping role names to dataloader instances.
            dataloaders_parameters: Nested dictionary of parameters for each
                dataloader method.
            artifacts_path: Path to directory for saving results.
        """
        self.models = models
        self.models_parameters = models_parameters
        self.dataloaders = dataloaders
        self.dataloaders_parameters = dataloaders_parameters

        self._artifacts_path = artifacts_path
        self._artifacts_path.mkdir(parents=True, exist_ok=True)

    @property
    def artifacts_path(self) -> Path:
        """Return the path to the artifacts directory.

        Returns
        -------
            Path object pointing to the artifacts directory.
        """
        return self._artifacts_path

    @abstractmethod
    def run(self, runner_params: BaseRunnerParameters) -> None:
        """Execute the adversarial attack routine.

        Args:
            runner_params: Parameters configuring the attack execution.
        """
        raise NotImplementedError


class ObjectWithParameters:
    """Wrapper for injecting parameters into method calls dynamically.

    Intercepts attribute access and wraps callable attributes to merge
    stored parameters with call-time arguments.
    """

    def __init__(
        self,
        wrapped: object,
        parameters: dict[str, Any],
    ) -> None:
        """Initialize the wrapper.

        Args:
            wrapped: The object to wrap.
            parameters: Dictionary mapping method names to their default
                parameters.
        """
        self._wrapped = wrapped
        self._parameters = parameters

    def __getattr__(self, name: str) -> object:
        """Get attribute from wrapped object, wrapping callables if needed.

        Args:
            name: Name of the attribute to retrieve.

        Returns
        -------
            The attribute value, or a wrapped callable if the attribute is
            a method.
        """
        attr = getattr(self._wrapped, name)
        if not callable(attr):
            return attr

        def wrapper(*args: object, **kwargs: object) -> object:
            merged_kwargs = {
                **self._parameters.get(name, {}),
                **kwargs,
            }
            return attr(*args, **merged_kwargs)

        return wrapper
