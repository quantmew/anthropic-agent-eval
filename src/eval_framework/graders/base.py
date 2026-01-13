"""Base grader interface and result types."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Type
import json


@dataclass
class GraderResult:
    """Result from a grader evaluation.

    Attributes:
        score: Numeric score from 0.0 to 1.0
        passed: Whether this grader considers the task passed
        feedback: Human-readable feedback explaining the result
        details: Additional structured details about the grading
        grader_type: Type of grader that produced this result
    """
    score: float
    passed: bool
    feedback: str
    details: dict[str, Any] = field(default_factory=dict)
    grader_type: str | None = None

    def __post_init__(self):
        # Ensure score is in valid range
        self.score = max(0.0, min(1.0, self.score))

    @classmethod
    def pass_result(cls, score: float = 1.0, feedback: str = "Passed", **details) -> "GraderResult":
        """Create a passing result."""
        return cls(score=score, passed=True, feedback=feedback, details=details)

    @classmethod
    def fail_result(cls, score: float = 0.0, feedback: str = "Failed", **details) -> "GraderResult":
        """Create a failing result."""
        return cls(score=score, passed=False, feedback=feedback, details=details)

    @classmethod
    def partial_result(cls, score: float, feedback: str, passed: bool = False, **details) -> "GraderResult":
        """Create a partial credit result."""
        return cls(score=score, passed=passed, feedback=feedback, details=details)

    def to_dict(self) -> dict:
        """Convert result to dictionary."""
        return {
            "score": self.score,
            "passed": self.passed,
            "feedback": self.feedback,
            "details": self.details,
            "grader_type": self.grader_type,
        }

    def to_json(self, indent: int = 2) -> str:
        """Convert result to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=str)

    @classmethod
    def from_dict(cls, data: dict) -> "GraderResult":
        """Create result from dictionary."""
        return cls(
            score=data["score"],
            passed=data["passed"],
            feedback=data["feedback"],
            details=data.get("details", {}),
            grader_type=data.get("grader_type"),
        )


class BaseGrader(ABC):
    """Abstract base class for all graders.

    Graders evaluate agent performance on a task by examining the
    transcript (interaction history) and/or outcome (final state).

    Subclasses must implement the `grade` method.
    """

    grader_type: str = "base"

    def __init__(self, config: dict[str, Any] | None = None):
        """Initialize the grader.

        Args:
            config: Grader-specific configuration
        """
        self.config = config or {}

    @abstractmethod
    def grade(
        self,
        transcript: "Transcript",
        outcome: "Outcome",
        task: "Task | None" = None
    ) -> GraderResult:
        """Grade the agent's performance.

        Args:
            transcript: Complete record of agent interaction
            outcome: Final state after task execution
            task: Optional task definition for context

        Returns:
            GraderResult with score, pass/fail, and feedback
        """
        pass

    async def grade_async(
        self,
        transcript: "Transcript",
        outcome: "Outcome",
        task: "Task | None" = None
    ) -> GraderResult:
        """Async version of grade. Override for async graders (e.g., LLM-based).

        Default implementation calls the sync version.
        """
        return self.grade(transcript, outcome, task)

    def validate_config(self) -> list[str]:
        """Validate the grader configuration.

        Returns:
            List of validation error messages (empty if valid)
        """
        return []

    def get_required_config_keys(self) -> list[str]:
        """Get list of required configuration keys.

        Returns:
            List of required config key names
        """
        return []

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(config={self.config})"


class GraderRegistry:
    """Registry for grader types.

    Allows registration and lookup of grader classes by name,
    enabling dynamic grader instantiation from configuration.
    """

    _graders: dict[str, Type[BaseGrader]] = {}

    @classmethod
    def register(cls, name: str, grader_class: Type[BaseGrader]) -> None:
        """Register a grader class.

        Args:
            name: Name to register the grader under
            grader_class: The grader class to register
        """
        cls._graders[name] = grader_class

    @classmethod
    def get(cls, name: str) -> Type[BaseGrader] | None:
        """Get a registered grader class.

        Args:
            name: Name of the grader

        Returns:
            Grader class or None if not found
        """
        return cls._graders.get(name)

    @classmethod
    def create(cls, name: str, config: dict[str, Any] | None = None) -> BaseGrader:
        """Create a grader instance.

        Args:
            name: Name of the grader type
            config: Grader configuration

        Returns:
            Grader instance

        Raises:
            ValueError: If grader type is not registered
        """
        grader_class = cls.get(name)
        if grader_class is None:
            raise ValueError(f"Unknown grader type: {name}. Available: {list(cls._graders.keys())}")
        return grader_class(config)

    @classmethod
    def list_graders(cls) -> list[str]:
        """List all registered grader names."""
        return list(cls._graders.keys())

    @classmethod
    def clear(cls) -> None:
        """Clear all registered graders."""
        cls._graders.clear()


def register_grader(name: str):
    """Decorator to register a grader class.

    Usage:
        @register_grader("my_grader")
        class MyGrader(BaseGrader):
            ...
    """
    def decorator(cls: Type[BaseGrader]) -> Type[BaseGrader]:
        GraderRegistry.register(name, cls)
        cls.grader_type = name
        return cls
    return decorator


# Import type hints without circular imports
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from eval_framework.core.transcript import Transcript
    from eval_framework.core.outcome import Outcome
    from eval_framework.core.task import Task
