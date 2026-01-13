"""Metrics calculations for evaluation results.

This module implements the key metrics from Anthropic's evaluation framework:
- pass@k: Probability of at least one success in k attempts
- pass^k: Probability that all k attempts succeed
- weighted scoring from multiple graders
"""

from typing import Sequence
from math import comb
import statistics

from eval_framework.core.trial import Trial


def pass_at_k(trials: Sequence[Trial], k: int) -> float:
    """Calculate pass@k metric.

    pass@k represents the probability of obtaining at least one correct
    solution within k attempts. As k increases, scores rise, reflecting
    additional opportunities for success.

    The formula is:
        pass@k = 1 - (C(n-c, k) / C(n, k))

    where:
        n = total number of trials
        c = number of successful trials
        k = number of attempts to consider

    Args:
        trials: List of Trial objects
        k: Number of attempts to consider

    Returns:
        Probability of at least one success in k attempts (0.0 to 1.0)

    Example:
        >>> trials = [Trial(passed=True), Trial(passed=False), Trial(passed=True)]
        >>> pass_at_k(trials, 1)  # Probability of success in 1 attempt
        0.6666...
        >>> pass_at_k(trials, 2)  # Probability of at least 1 success in 2 attempts
        0.9333...
    """
    n = len(trials)
    c = sum(1 for t in trials if t.passed)

    if n == 0 or k <= 0:
        return 0.0

    if k > n:
        # If we're taking more samples than we have,
        # probability is 1 if any passed, 0 otherwise
        return 1.0 if c > 0 else 0.0

    if c == n:
        # All trials passed
        return 1.0

    if c == 0:
        # No trials passed
        return 0.0

    # Calculate using the formula: 1 - C(n-c, k) / C(n, k)
    # This is the probability that at least one of k randomly selected
    # trials is successful
    try:
        # C(n-c, k) / C(n, k) is the probability of selecting k failures
        prob_all_fail = comb(n - c, k) / comb(n, k)
        return 1.0 - prob_all_fail
    except (ValueError, ZeroDivisionError):
        # Handle edge cases
        return 1.0 if c > 0 else 0.0


def pass_power_k(trials: Sequence[Trial], k: int) -> float:
    """Calculate pass^k metric.

    pass^k represents the probability that all k trials succeed. As k
    increases, scores decline since demanding consistency across multiple
    runs represents a stricter standard.

    The formula is:
        pass^k = (c/n)^k

    where:
        n = total number of trials
        c = number of successful trials
        k = number of consecutive successes required

    Args:
        trials: List of Trial objects
        k: Number of consecutive successes required

    Returns:
        Probability that all k attempts succeed (0.0 to 1.0)

    Example:
        >>> trials = [Trial(passed=True), Trial(passed=False), Trial(passed=True)]
        >>> pass_power_k(trials, 1)  # Probability of 1 success
        0.6666...
        >>> pass_power_k(trials, 3)  # Probability of 3 consecutive successes
        0.2963... (0.667^3)
    """
    n = len(trials)
    c = sum(1 for t in trials if t.passed)

    if n == 0 or k <= 0:
        return 0.0

    # Success rate
    p = c / n

    # Probability of k consecutive successes
    return p ** k


def weighted_score(
    grader_results: dict[str, "GraderResult"],
    weights: dict[str, float] | None = None
) -> float:
    """Calculate weighted score from multiple graders.

    Combines scores from multiple graders using optional weights.

    Args:
        grader_results: Dictionary of grader_id -> GraderResult
        weights: Optional weights for each grader. If None, all graders
                 are weighted equally.

    Returns:
        Weighted average score (0.0 to 1.0)
    """
    from eval_framework.graders.base import GraderResult

    if not grader_results:
        return 0.0

    if weights is None:
        weights = {k: 1.0 for k in grader_results.keys()}

    total_weight = 0.0
    weighted_sum = 0.0

    for grader_id, result in grader_results.items():
        weight = weights.get(grader_id, 1.0)
        weighted_sum += result.score * weight
        total_weight += weight

    if total_weight == 0:
        return 0.0

    return weighted_sum / total_weight


def aggregate_task_metrics(trials: Sequence[Trial]) -> dict:
    """Calculate aggregate metrics for a set of trials on a single task.

    Args:
        trials: List of trials for a single task

    Returns:
        Dictionary with various metrics
    """
    if not trials:
        return {
            "total_trials": 0,
            "passed_trials": 0,
            "success_rate": 0.0,
            "pass@1": 0.0,
            "pass@3": 0.0,
            "pass^3": 0.0,
            "mean_score": 0.0,
            "std_score": 0.0,
            "min_score": 0.0,
            "max_score": 0.0,
        }

    scores = [t.score for t in trials]
    passed_count = sum(1 for t in trials if t.passed)

    return {
        "total_trials": len(trials),
        "passed_trials": passed_count,
        "success_rate": passed_count / len(trials),
        "pass@1": pass_at_k(trials, 1),
        "pass@3": pass_at_k(trials, 3),
        "pass^3": pass_power_k(trials, 3),
        "mean_score": statistics.mean(scores),
        "std_score": statistics.stdev(scores) if len(scores) > 1 else 0.0,
        "min_score": min(scores),
        "max_score": max(scores),
    }


def aggregate_eval_metrics(
    task_trials: dict[str, Sequence[Trial]],
    k_values: list[int] | None = None
) -> dict:
    """Calculate aggregate metrics across all tasks in an evaluation.

    Args:
        task_trials: Dictionary of task_id -> list of trials
        k_values: List of k values to calculate pass@k and pass^k for

    Returns:
        Dictionary with aggregate metrics
    """
    if k_values is None:
        k_values = [1, 3, 5]

    if not task_trials:
        return {
            "total_tasks": 0,
            "total_trials": 0,
            "tasks_with_any_pass": 0,
            "overall_pass_rate": 0.0,
        }

    total_trials = sum(len(trials) for trials in task_trials.values())
    total_passed = sum(
        sum(1 for t in trials if t.passed)
        for trials in task_trials.values()
    )

    # Calculate per-task pass@k and pass^k
    task_pass_at_k = {k: [] for k in k_values}
    task_pass_power_k = {k: [] for k in k_values}

    for task_id, trials in task_trials.items():
        for k in k_values:
            task_pass_at_k[k].append(pass_at_k(trials, k))
            task_pass_power_k[k].append(pass_power_k(trials, k))

    # Aggregate
    metrics = {
        "total_tasks": len(task_trials),
        "total_trials": total_trials,
        "tasks_with_any_pass": sum(
            1 for trials in task_trials.values()
            if any(t.passed for t in trials)
        ),
        "overall_pass_rate": total_passed / total_trials if total_trials > 0 else 0.0,
    }

    # Add pass@k metrics
    for k in k_values:
        metrics[f"mean_pass@{k}"] = statistics.mean(task_pass_at_k[k]) if task_pass_at_k[k] else 0.0
        metrics[f"mean_pass^{k}"] = statistics.mean(task_pass_power_k[k]) if task_pass_power_k[k] else 0.0

    return metrics


def compute_pass_threshold(
    trials: Sequence[Trial],
    threshold: float,
    mode: str = "all"
) -> bool:
    """Check if trials meet a pass threshold.

    Args:
        trials: List of trials
        threshold: Score threshold (0.0 to 1.0)
        mode: "all" (all trials must meet threshold), "any" (at least one),
              or "majority" (more than half)

    Returns:
        True if threshold is met according to mode
    """
    if not trials:
        return False

    passing = [t.score >= threshold for t in trials]

    if mode == "all":
        return all(passing)
    elif mode == "any":
        return any(passing)
    elif mode == "majority":
        return sum(passing) > len(trials) / 2
    else:
        raise ValueError(f"Unknown mode: {mode}")
