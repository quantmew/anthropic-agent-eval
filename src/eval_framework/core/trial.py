"""Trial management for evaluation runs."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, TYPE_CHECKING
import json

if TYPE_CHECKING:
    from eval_framework.graders.base import GraderResult

from eval_framework.core.transcript import Transcript
from eval_framework.core.outcome import Outcome


@dataclass
class Trial:
    """A single trial (attempt) of a task.

    Each task can be run multiple times (trials) to account for model
    variability. Each trial captures the complete transcript, outcome,
    and grading results.

    Attributes:
        task_id: The ID of the task being evaluated
        trial_number: Which attempt this is (1-indexed)
        transcript: Complete record of the agent's interaction
        outcome: Final state after task execution
        grader_results: Results from each grader (keyed by grader type or ID)
        passed: Whether this trial passed all required graders
        score: Aggregate score from all graders (0.0 to 1.0)
        start_time: When this trial started
        end_time: When this trial ended
        metadata: Additional trial metadata
    """
    task_id: str
    trial_number: int
    transcript: Transcript
    outcome: Outcome
    grader_results: dict[str, "GraderResult"] = field(default_factory=dict)
    passed: bool = False
    score: float = 0.0
    start_time: datetime | None = None
    end_time: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_seconds(self) -> float | None:
        """Get the duration of the trial in seconds."""
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return None

    def add_grader_result(self, grader_id: str, result: "GraderResult") -> None:
        """Add a grader result to this trial."""
        self.grader_results[grader_id] = result

    def compute_passed(self, required_graders: list[str] | None = None) -> bool:
        """Compute whether this trial passed based on grader results.

        Args:
            required_graders: List of grader IDs that must pass. If None,
                              all graders must pass.

        Returns:
            True if all required graders passed.
        """
        if not self.grader_results:
            return False

        if required_graders is None:
            required_graders = list(self.grader_results.keys())

        for grader_id in required_graders:
            result = self.grader_results.get(grader_id)
            if result is None or not result.passed:
                return False

        return True

    def compute_score(self, weights: dict[str, float] | None = None) -> float:
        """Compute aggregate score from grader results.

        Args:
            weights: Optional weights for each grader. If None, all graders
                     are weighted equally.

        Returns:
            Weighted average score (0.0 to 1.0).
        """
        if not self.grader_results:
            return 0.0

        if weights is None:
            weights = {k: 1.0 for k in self.grader_results.keys()}

        total_weight = 0.0
        weighted_sum = 0.0

        for grader_id, result in self.grader_results.items():
            weight = weights.get(grader_id, 1.0)
            weighted_sum += result.score * weight
            total_weight += weight

        if total_weight == 0:
            return 0.0

        return weighted_sum / total_weight

    def update_passed_and_score(
        self,
        required_graders: list[str] | None = None,
        weights: dict[str, float] | None = None
    ) -> None:
        """Update the passed and score fields based on grader results."""
        self.passed = self.compute_passed(required_graders)
        self.score = self.compute_score(weights)

    def get_failed_graders(self) -> list[str]:
        """Get list of grader IDs that failed."""
        return [
            grader_id
            for grader_id, result in self.grader_results.items()
            if not result.passed
        ]

    def get_feedback(self) -> dict[str, str]:
        """Get feedback from all graders."""
        return {
            grader_id: result.feedback
            for grader_id, result in self.grader_results.items()
        }

    def to_dict(self) -> dict:
        """Convert trial to dictionary for serialization."""
        return {
            "task_id": self.task_id,
            "trial_number": self.trial_number,
            "transcript": self.transcript.to_dict(),
            "outcome": self.outcome.to_dict(),
            "grader_results": {
                k: v.to_dict() for k, v in self.grader_results.items()
            },
            "passed": self.passed,
            "score": self.score,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "metadata": self.metadata,
        }

    def to_json(self, indent: int = 2) -> str:
        """Convert trial to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=str)

    @classmethod
    def from_dict(cls, data: dict) -> "Trial":
        """Create trial from dictionary."""
        from eval_framework.graders.base import GraderResult

        return cls(
            task_id=data["task_id"],
            trial_number=data["trial_number"],
            transcript=Transcript.from_dict(data["transcript"]),
            outcome=Outcome.from_dict(data["outcome"]),
            grader_results={
                k: GraderResult.from_dict(v)
                for k, v in data.get("grader_results", {}).items()
            },
            passed=data.get("passed", False),
            score=data.get("score", 0.0),
            start_time=datetime.fromisoformat(data["start_time"]) if data.get("start_time") else None,
            end_time=datetime.fromisoformat(data["end_time"]) if data.get("end_time") else None,
            metadata=data.get("metadata", {}),
        )

    def summary(self) -> str:
        """Get a brief summary of this trial."""
        status = "PASSED" if self.passed else "FAILED"
        duration = f"{self.duration_seconds:.2f}s" if self.duration_seconds else "N/A"
        failed = self.get_failed_graders()
        failed_str = f" (failed: {', '.join(failed)})" if failed else ""
        return f"Trial {self.trial_number}: {status} (score: {self.score:.2%}, duration: {duration}){failed_str}"
