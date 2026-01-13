"""Tests for metrics calculations."""

import pytest
from datetime import datetime

from eval_framework.core.metrics import (
    pass_at_k,
    pass_power_k,
    weighted_score,
    aggregate_task_metrics,
    aggregate_eval_metrics,
    compute_pass_threshold,
)
from eval_framework.core.trial import Trial
from eval_framework.core.transcript import Transcript
from eval_framework.core.outcome import Outcome
from eval_framework.graders.base import GraderResult


def create_trial(passed: bool, score: float = None) -> Trial:
    """Helper to create a trial with specified pass status."""
    if score is None:
        score = 1.0 if passed else 0.0

    trial = Trial(
        task_id="test_task",
        trial_number=1,
        transcript=Transcript(),
        outcome=Outcome(),
        passed=passed,
        score=score,
    )
    return trial


class TestPassAtK:
    """Tests for pass@k metric."""

    def test_all_passed(self):
        """All trials passed -> pass@k should be 1.0 for any k."""
        trials = [create_trial(True) for _ in range(5)]
        assert pass_at_k(trials, 1) == 1.0
        assert pass_at_k(trials, 3) == 1.0
        assert pass_at_k(trials, 5) == 1.0

    def test_none_passed(self):
        """No trials passed -> pass@k should be 0.0 for any k."""
        trials = [create_trial(False) for _ in range(5)]
        assert pass_at_k(trials, 1) == 0.0
        assert pass_at_k(trials, 3) == 0.0
        assert pass_at_k(trials, 5) == 0.0

    def test_some_passed(self):
        """Some trials passed -> pass@k increases with k."""
        # 3 passed, 2 failed
        trials = [create_trial(True), create_trial(True), create_trial(True),
                  create_trial(False), create_trial(False)]

        # pass@1 should be 3/5 = 0.6
        assert pass_at_k(trials, 1) == pytest.approx(0.6)

        # pass@2 should be higher
        p2 = pass_at_k(trials, 2)
        assert p2 > 0.6

        # pass@3 should be even higher
        p3 = pass_at_k(trials, 3)
        assert p3 > p2

    def test_empty_trials(self):
        """Empty trials list should return 0.0."""
        assert pass_at_k([], 1) == 0.0
        assert pass_at_k([], 3) == 0.0

    def test_k_greater_than_n(self):
        """k > n should return 1.0 if any passed, 0.0 otherwise."""
        trials_with_pass = [create_trial(True), create_trial(False)]
        trials_no_pass = [create_trial(False), create_trial(False)]

        assert pass_at_k(trials_with_pass, 10) == 1.0
        assert pass_at_k(trials_no_pass, 10) == 0.0

    def test_k_zero_or_negative(self):
        """k <= 0 should return 0.0."""
        trials = [create_trial(True), create_trial(True)]
        assert pass_at_k(trials, 0) == 0.0
        assert pass_at_k(trials, -1) == 0.0


class TestPassPowerK:
    """Tests for pass^k metric."""

    def test_all_passed(self):
        """All trials passed -> pass^k should be 1.0 for any k."""
        trials = [create_trial(True) for _ in range(5)]
        assert pass_power_k(trials, 1) == 1.0
        assert pass_power_k(trials, 3) == 1.0
        assert pass_power_k(trials, 5) == 1.0

    def test_none_passed(self):
        """No trials passed -> pass^k should be 0.0 for any k."""
        trials = [create_trial(False) for _ in range(5)]
        assert pass_power_k(trials, 1) == 0.0
        assert pass_power_k(trials, 3) == 0.0

    def test_some_passed(self):
        """Some trials passed -> pass^k decreases with k."""
        # 3 passed, 2 failed -> p = 0.6
        trials = [create_trial(True), create_trial(True), create_trial(True),
                  create_trial(False), create_trial(False)]

        # pass^1 = 0.6
        assert pass_power_k(trials, 1) == pytest.approx(0.6)

        # pass^2 = 0.6^2 = 0.36
        assert pass_power_k(trials, 2) == pytest.approx(0.36)

        # pass^3 = 0.6^3 = 0.216
        assert pass_power_k(trials, 3) == pytest.approx(0.216)

    def test_empty_trials(self):
        """Empty trials list should return 0.0."""
        assert pass_power_k([], 1) == 0.0

    def test_k_zero_or_negative(self):
        """k <= 0 should return 0.0."""
        trials = [create_trial(True)]
        assert pass_power_k(trials, 0) == 0.0
        assert pass_power_k(trials, -1) == 0.0


class TestWeightedScore:
    """Tests for weighted score calculation."""

    def test_equal_weights(self):
        """Equal weights should give simple average."""
        results = {
            "grader1": GraderResult(score=0.8, passed=True, feedback=""),
            "grader2": GraderResult(score=0.6, passed=True, feedback=""),
        }
        # Average of 0.8 and 0.6 = 0.7
        assert weighted_score(results) == pytest.approx(0.7)

    def test_custom_weights(self):
        """Custom weights should affect the average."""
        results = {
            "grader1": GraderResult(score=1.0, passed=True, feedback=""),
            "grader2": GraderResult(score=0.0, passed=False, feedback=""),
        }
        weights = {"grader1": 3.0, "grader2": 1.0}
        # (1.0 * 3 + 0.0 * 1) / 4 = 0.75
        assert weighted_score(results, weights) == pytest.approx(0.75)

    def test_empty_results(self):
        """Empty results should return 0.0."""
        assert weighted_score({}) == 0.0

    def test_missing_weights(self):
        """Missing weights should default to 1.0."""
        results = {
            "grader1": GraderResult(score=0.8, passed=True, feedback=""),
            "grader2": GraderResult(score=0.4, passed=False, feedback=""),
        }
        weights = {"grader1": 2.0}  # grader2 weight missing
        # (0.8 * 2 + 0.4 * 1) / 3 = 0.667
        assert weighted_score(results, weights) == pytest.approx(0.667, rel=0.01)


class TestAggregateMetrics:
    """Tests for aggregate metric calculations."""

    def test_aggregate_task_metrics(self):
        """Test per-task metric aggregation."""
        trials = [
            create_trial(True, 0.9),
            create_trial(True, 0.8),
            create_trial(False, 0.4),
        ]

        metrics = aggregate_task_metrics(trials)

        assert metrics["total_trials"] == 3
        assert metrics["passed_trials"] == 2
        assert metrics["success_rate"] == pytest.approx(2/3)
        assert metrics["mean_score"] == pytest.approx(0.7)
        assert "pass@1" in metrics
        assert "pass@3" in metrics
        assert "pass^3" in metrics

    def test_aggregate_task_metrics_empty(self):
        """Empty trials should return zero metrics."""
        metrics = aggregate_task_metrics([])
        assert metrics["total_trials"] == 0
        assert metrics["success_rate"] == 0.0

    def test_aggregate_eval_metrics(self):
        """Test cross-task metric aggregation."""
        task_trials = {
            "task1": [create_trial(True), create_trial(True)],
            "task2": [create_trial(True), create_trial(False)],
            "task3": [create_trial(False), create_trial(False)],
        }

        metrics = aggregate_eval_metrics(task_trials, k_values=[1, 3])

        assert metrics["total_tasks"] == 3
        assert metrics["total_trials"] == 6
        assert metrics["tasks_with_any_pass"] == 2
        assert "mean_pass@1" in metrics
        assert "mean_pass^1" in metrics


class TestComputePassThreshold:
    """Tests for pass threshold computation."""

    def test_all_mode(self):
        """All mode requires all trials to meet threshold."""
        trials = [
            create_trial(True, 0.8),
            create_trial(True, 0.7),
            create_trial(True, 0.6),
        ]

        assert compute_pass_threshold(trials, 0.5, "all") is True
        assert compute_pass_threshold(trials, 0.7, "all") is False

    def test_any_mode(self):
        """Any mode requires at least one trial to meet threshold."""
        trials = [
            create_trial(True, 0.9),
            create_trial(False, 0.3),
            create_trial(False, 0.2),
        ]

        assert compute_pass_threshold(trials, 0.8, "any") is True
        assert compute_pass_threshold(trials, 0.95, "any") is False

    def test_majority_mode(self):
        """Majority mode requires more than half to meet threshold."""
        trials = [
            create_trial(True, 0.8),
            create_trial(True, 0.7),
            create_trial(False, 0.3),
        ]

        assert compute_pass_threshold(trials, 0.6, "majority") is True
        assert compute_pass_threshold(trials, 0.75, "majority") is False

    def test_empty_trials(self):
        """Empty trials should return False."""
        assert compute_pass_threshold([], 0.5, "all") is False
        assert compute_pass_threshold([], 0.5, "any") is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
