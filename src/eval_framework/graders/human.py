"""Human grader interface.

Provides CLI and programmatic interfaces for human evaluation
of agent performance.
"""

from dataclasses import dataclass, field
from typing import Any, Callable
from datetime import datetime
import json

from eval_framework.graders.base import BaseGrader, GraderResult, register_grader
from eval_framework.core.transcript import Transcript
from eval_framework.core.outcome import Outcome
from eval_framework.core.task import Task


@dataclass
class HumanReviewRequest:
    """A request for human review.

    Attributes:
        task_id: ID of the task being reviewed
        trial_number: Trial number
        transcript: Agent transcript
        outcome: Task outcome
        rubric: Optional rubric for scoring
        dimensions: Scoring dimensions
        created_at: When the request was created
        metadata: Additional metadata
    """
    task_id: str
    trial_number: int
    transcript: Transcript
    outcome: Outcome
    rubric: str | None = None
    dimensions: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class HumanReviewResponse:
    """A response from human review.

    Attributes:
        scores: Scores for each dimension
        overall_score: Overall score (0.0 to 1.0)
        passed: Whether the review passed
        feedback: Written feedback
        reviewer_id: ID of the reviewer
        reviewed_at: When the review was completed
        time_spent_seconds: Time spent on review
    """
    scores: dict[str, float]
    overall_score: float
    passed: bool
    feedback: str
    reviewer_id: str | None = None
    reviewed_at: datetime = field(default_factory=datetime.now)
    time_spent_seconds: float | None = None


@register_grader("human")
class HumanGrader(BaseGrader):
    """Grader that requests human evaluation.

    This grader can work in different modes:
    - CLI: Interactive command-line review
    - Callback: Custom callback function for review
    - Queue: Add to review queue for later processing

    Config options:
        - mode: "cli", "callback", or "queue" (default: "cli")
        - rubric: Optional rubric text or path
        - dimensions: List of scoring dimensions
        - pass_threshold: Minimum score to pass (default: 0.7)
        - callback: Callback function for "callback" mode
        - queue_path: Path for queue file in "queue" mode
    """

    grader_type = "human"

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self._callback: Callable | None = config.get("callback") if config else None

    def grade(
        self,
        transcript: Transcript,
        outcome: Outcome,
        task: Task | None = None
    ) -> GraderResult:
        mode = self.config.get("mode", "cli")
        pass_threshold = self.config.get("pass_threshold", 0.7)

        request = HumanReviewRequest(
            task_id=task.id if task else "unknown",
            trial_number=transcript.trial_number or 0,
            transcript=transcript,
            outcome=outcome,
            rubric=self._load_rubric(),
            dimensions=self.config.get("dimensions", []),
        )

        if mode == "cli":
            response = self._cli_review(request)
        elif mode == "callback" and self._callback:
            response = self._callback(request)
        elif mode == "queue":
            return self._queue_review(request)
        else:
            return GraderResult.fail_result(
                feedback=f"Unknown or unconfigured review mode: {mode}"
            )

        # Convert response to GraderResult
        passed = response.overall_score >= pass_threshold

        return GraderResult(
            score=response.overall_score,
            passed=passed,
            feedback=response.feedback,
            details={
                "scores": response.scores,
                "reviewer_id": response.reviewer_id,
                "reviewed_at": response.reviewed_at.isoformat(),
                "time_spent_seconds": response.time_spent_seconds,
                "pass_threshold": pass_threshold,
            },
            grader_type=self.grader_type
        )

    def _load_rubric(self) -> str | None:
        """Load rubric from file or config."""
        rubric = self.config.get("rubric")

        if not rubric:
            return None

        if isinstance(rubric, str) and (rubric.endswith(".md") or rubric.endswith(".txt")):
            try:
                with open(rubric, "r") as f:
                    return f.read()
            except FileNotFoundError:
                return rubric

        return rubric

    def _cli_review(self, request: HumanReviewRequest) -> HumanReviewResponse:
        """Interactive CLI review."""
        start_time = datetime.now()

        print("\n" + "=" * 60)
        print("HUMAN REVIEW REQUESTED")
        print("=" * 60)

        print(f"\nTask ID: {request.task_id}")
        print(f"Trial: {request.trial_number}")

        print("\n--- TRANSCRIPT ---")
        print(request.transcript.format_for_display())

        print("\n--- OUTCOME ---")
        print(request.outcome.to_json())

        if request.rubric:
            print("\n--- RUBRIC ---")
            print(request.rubric)

        # Collect scores
        scores = {}
        dimensions = request.dimensions or ["overall_quality"]

        print("\n--- SCORING ---")
        print("Enter scores from 0.0 to 1.0 for each dimension:")

        for dim in dimensions:
            while True:
                try:
                    score_str = input(f"  {dim}: ")
                    score = float(score_str)
                    if 0.0 <= score <= 1.0:
                        scores[dim] = score
                        break
                    else:
                        print("    Score must be between 0.0 and 1.0")
                except ValueError:
                    print("    Invalid number, try again")

        # Overall score
        if len(dimensions) == 1:
            overall_score = scores[dimensions[0]]
        else:
            while True:
                try:
                    score_str = input("  Overall score (0.0-1.0): ")
                    overall_score = float(score_str)
                    if 0.0 <= overall_score <= 1.0:
                        break
                    else:
                        print("    Score must be between 0.0 and 1.0")
                except ValueError:
                    print("    Invalid number, try again")

        # Pass/fail
        pass_str = input("  Pass? (y/n): ").lower()
        passed = pass_str in ["y", "yes", "1", "true"]

        # Feedback
        print("\nEnter feedback (press Enter twice to finish):")
        feedback_lines = []
        while True:
            line = input()
            if line == "":
                if feedback_lines and feedback_lines[-1] == "":
                    break
            feedback_lines.append(line)
        feedback = "\n".join(feedback_lines).strip()

        # Reviewer ID
        reviewer_id = input("\nReviewer ID (optional): ").strip() or None

        end_time = datetime.now()
        time_spent = (end_time - start_time).total_seconds()

        return HumanReviewResponse(
            scores=scores,
            overall_score=overall_score,
            passed=passed,
            feedback=feedback,
            reviewer_id=reviewer_id,
            reviewed_at=end_time,
            time_spent_seconds=time_spent,
        )

    def _queue_review(self, request: HumanReviewRequest) -> GraderResult:
        """Queue a review for later processing."""
        queue_path = self.config.get("queue_path", "human_review_queue.json")

        # Load existing queue
        try:
            with open(queue_path, "r") as f:
                queue = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            queue = []

        # Add request to queue
        queue_item = {
            "task_id": request.task_id,
            "trial_number": request.trial_number,
            "transcript": request.transcript.to_dict(),
            "outcome": request.outcome.to_dict(),
            "rubric": request.rubric,
            "dimensions": request.dimensions,
            "created_at": request.created_at.isoformat(),
            "metadata": request.metadata,
        }
        queue.append(queue_item)

        # Save queue
        with open(queue_path, "w") as f:
            json.dump(queue, f, indent=2, default=str)

        return GraderResult(
            score=0.0,
            passed=False,
            feedback=f"Review queued for human evaluation (queue: {queue_path})",
            details={
                "queued": True,
                "queue_path": queue_path,
                "queue_position": len(queue),
            },
            grader_type=self.grader_type
        )

    @staticmethod
    def process_queue(
        queue_path: str,
        reviewer_callback: Callable[[HumanReviewRequest], HumanReviewResponse]
    ) -> list[tuple[dict, HumanReviewResponse]]:
        """Process a queue of reviews.

        Args:
            queue_path: Path to the queue file
            reviewer_callback: Function to call for each review

        Returns:
            List of (queue_item, response) tuples
        """
        try:
            with open(queue_path, "r") as f:
                queue = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return []

        results = []

        for item in queue:
            request = HumanReviewRequest(
                task_id=item["task_id"],
                trial_number=item["trial_number"],
                transcript=Transcript.from_dict(item["transcript"]),
                outcome=Outcome.from_dict(item["outcome"]),
                rubric=item.get("rubric"),
                dimensions=item.get("dimensions", []),
                created_at=datetime.fromisoformat(item["created_at"]),
                metadata=item.get("metadata", {}),
            )

            response = reviewer_callback(request)
            results.append((item, response))

        # Clear queue after processing
        with open(queue_path, "w") as f:
            json.dump([], f)

        return results


def compute_inter_annotator_agreement(
    reviews: list[list[HumanReviewResponse]]
) -> dict[str, float]:
    """Compute inter-annotator agreement metrics.

    Args:
        reviews: List of review lists, where each inner list contains
                 multiple reviews for the same item.

    Returns:
        Dictionary with agreement metrics
    """
    if not reviews or not reviews[0]:
        return {"agreement": 0.0}

    # Simple agreement: percentage of items where all reviewers agree
    agreement_count = 0
    total = len(reviews)

    for item_reviews in reviews:
        if len(item_reviews) < 2:
            continue

        # Check if all passed/failed decisions agree
        decisions = [r.passed for r in item_reviews]
        if all(d == decisions[0] for d in decisions):
            agreement_count += 1

    # Score correlation
    all_scores_a = []
    all_scores_b = []

    for item_reviews in reviews:
        if len(item_reviews) >= 2:
            all_scores_a.append(item_reviews[0].overall_score)
            all_scores_b.append(item_reviews[1].overall_score)

    # Simple correlation
    if all_scores_a and all_scores_b:
        mean_a = sum(all_scores_a) / len(all_scores_a)
        mean_b = sum(all_scores_b) / len(all_scores_b)

        covariance = sum(
            (a - mean_a) * (b - mean_b)
            for a, b in zip(all_scores_a, all_scores_b)
        ) / len(all_scores_a)

        var_a = sum((a - mean_a) ** 2 for a in all_scores_a) / len(all_scores_a)
        var_b = sum((b - mean_b) ** 2 for b in all_scores_b) / len(all_scores_b)

        if var_a > 0 and var_b > 0:
            correlation = covariance / (var_a ** 0.5 * var_b ** 0.5)
        else:
            correlation = 0.0
    else:
        correlation = 0.0

    return {
        "agreement": agreement_count / total if total > 0 else 0.0,
        "score_correlation": correlation,
        "items_reviewed": total,
    }
