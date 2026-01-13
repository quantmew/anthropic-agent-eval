"""Outcome tracking for task execution."""

from dataclasses import dataclass, field
from typing import Any
import json


@dataclass
class Outcome:
    """Final state after task execution.

    The outcome captures the end state of the environment after the agent
    has completed (or failed) the task. This includes any changes made
    to the file system, databases, or other persistent state.

    Attributes:
        state: Dictionary capturing the final state (files changed, db records, etc.)
        artifacts: List of paths to artifacts produced (files, logs, etc.)
        error: Error message if the task failed
        success: Whether the task completed without errors (not necessarily passed grading)
        metadata: Additional outcome metadata
    """
    state: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    error: str | None = None
    success: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def failed(cls, error: str, **metadata) -> "Outcome":
        """Create a failed outcome."""
        return cls(
            error=error,
            success=False,
            metadata=metadata,
        )

    @classmethod
    def succeeded(
        cls,
        state: dict[str, Any] | None = None,
        artifacts: list[str] | None = None,
        **metadata
    ) -> "Outcome":
        """Create a successful outcome."""
        return cls(
            state=state or {},
            artifacts=artifacts or [],
            success=True,
            metadata=metadata,
        )

    def add_artifact(self, path: str) -> None:
        """Add an artifact path to the outcome."""
        self.artifacts.append(path)

    def set_state(self, key: str, value: Any) -> None:
        """Set a state value."""
        self.state[key] = value

    def get_state(self, key: str, default: Any = None) -> Any:
        """Get a state value."""
        return self.state.get(key, default)

    def has_error(self) -> bool:
        """Check if the outcome has an error."""
        return self.error is not None

    def to_dict(self) -> dict:
        """Convert outcome to dictionary for serialization."""
        return {
            "state": self.state,
            "artifacts": self.artifacts,
            "error": self.error,
            "success": self.success,
            "metadata": self.metadata,
        }

    def to_json(self, indent: int = 2) -> str:
        """Convert outcome to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=str)

    @classmethod
    def from_dict(cls, data: dict) -> "Outcome":
        """Create outcome from dictionary."""
        return cls(
            state=data.get("state", {}),
            artifacts=data.get("artifacts", []),
            error=data.get("error"),
            success=data.get("success", True),
            metadata=data.get("metadata", {}),
        )


@dataclass
class StateCheck:
    """A check to verify a specific state condition.

    Used by state-checking graders to verify expected outcomes.

    Attributes:
        path: Path to the state value (e.g., "database.users.count")
        expected: Expected value or pattern
        comparator: How to compare (eq, ne, gt, lt, ge, le, contains, matches)
    """
    path: str
    expected: Any
    comparator: str = "eq"

    def check(self, state: dict[str, Any]) -> bool:
        """Check if the state matches the expected condition."""
        # Navigate to the value using dot notation
        value = state
        for key in self.path.split("."):
            if isinstance(value, dict):
                value = value.get(key)
            else:
                return False

        # Compare based on comparator
        if self.comparator == "eq":
            return value == self.expected
        elif self.comparator == "ne":
            return value != self.expected
        elif self.comparator == "gt":
            return value > self.expected
        elif self.comparator == "lt":
            return value < self.expected
        elif self.comparator == "ge":
            return value >= self.expected
        elif self.comparator == "le":
            return value <= self.expected
        elif self.comparator == "contains":
            return self.expected in value
        elif self.comparator == "matches":
            import re
            return bool(re.match(self.expected, str(value)))
        elif self.comparator == "exists":
            return value is not None
        elif self.comparator == "not_exists":
            return value is None
        else:
            raise ValueError(f"Unknown comparator: {self.comparator}")
