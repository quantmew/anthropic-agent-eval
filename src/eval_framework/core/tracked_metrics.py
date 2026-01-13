"""Tracked metrics for evaluation framework.

This module implements the tracked_metrics functionality from Anthropic's
evaluation framework, supporting transcript and latency metrics collection.
"""

from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING
from datetime import datetime

if TYPE_CHECKING:
    from eval_framework.core.transcript import Transcript


@dataclass
class TrackedMetricsConfig:
    """Configuration for tracked metrics.

    Attributes:
        type: The type of metrics to track ("transcript" or "latency")
        metrics: List of specific metrics to track

    Example YAML:
        tracked_metrics:
          - type: transcript
            metrics:
              - n_turns
              - n_toolcalls
              - n_total_tokens
          - type: latency
            metrics:
              - time_to_first_token
              - output_tokens_per_sec
              - time_to_last_token
    """
    type: str
    metrics: list[str] = field(default_factory=list)

    def __post_init__(self):
        if self.type not in ("transcript", "latency"):
            raise ValueError(f"Invalid metrics type: {self.type}. Must be 'transcript' or 'latency'")


@dataclass
class TranscriptMetrics:
    """Metrics computed from agent transcript.

    Attributes:
        n_turns: Number of conversation turns (agent outputs)
        n_toolcalls: Number of tool calls made
        n_total_tokens: Approximate total tokens (character-based estimation)
        n_errors: Number of errors in transcript
        n_reasoning_steps: Number of reasoning entries
    """
    n_turns: int = 0
    n_toolcalls: int = 0
    n_total_tokens: int = 0
    n_errors: int = 0
    n_reasoning_steps: int = 0

    def to_dict(self) -> dict[str, int]:
        """Convert to dictionary."""
        return {
            "n_turns": self.n_turns,
            "n_toolcalls": self.n_toolcalls,
            "n_total_tokens": self.n_total_tokens,
            "n_errors": self.n_errors,
            "n_reasoning_steps": self.n_reasoning_steps,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TranscriptMetrics":
        """Create from dictionary."""
        return cls(
            n_turns=data.get("n_turns", 0),
            n_toolcalls=data.get("n_toolcalls", 0),
            n_total_tokens=data.get("n_total_tokens", 0),
            n_errors=data.get("n_errors", 0),
            n_reasoning_steps=data.get("n_reasoning_steps", 0),
        )


@dataclass
class LatencyMetrics:
    """Latency metrics for agent execution.

    Attributes:
        time_to_first_token: Seconds until first response token
        output_tokens_per_sec: Token generation rate (tokens/second)
        time_to_last_token: Total time to complete response (seconds)
        total_duration_sec: Total execution duration in seconds
    """
    time_to_first_token: float = 0.0
    output_tokens_per_sec: float = 0.0
    time_to_last_token: float = 0.0
    total_duration_sec: float = 0.0

    def to_dict(self) -> dict[str, float]:
        """Convert to dictionary."""
        return {
            "time_to_first_token": self.time_to_first_token,
            "output_tokens_per_sec": self.output_tokens_per_sec,
            "time_to_last_token": self.time_to_last_token,
            "total_duration_sec": self.total_duration_sec,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LatencyMetrics":
        """Create from dictionary."""
        return cls(
            time_to_first_token=data.get("time_to_first_token", 0.0),
            output_tokens_per_sec=data.get("output_tokens_per_sec", 0.0),
            time_to_last_token=data.get("time_to_last_token", 0.0),
            total_duration_sec=data.get("total_duration_sec", 0.0),
        )


@dataclass
class CollectedMetrics:
    """All collected metrics for a trial.

    Attributes:
        transcript_metrics: Metrics from transcript analysis
        latency_metrics: Latency timing metrics
        custom_metrics: Any additional custom metrics
    """
    transcript_metrics: TranscriptMetrics | None = None
    latency_metrics: LatencyMetrics | None = None
    custom_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        result = {}
        if self.transcript_metrics:
            result["transcript"] = self.transcript_metrics.to_dict()
        if self.latency_metrics:
            result["latency"] = self.latency_metrics.to_dict()
        if self.custom_metrics:
            result["custom"] = self.custom_metrics
        return result

    @classmethod
    def from_dict(cls, data: dict) -> "CollectedMetrics":
        """Create from dictionary."""
        return cls(
            transcript_metrics=TranscriptMetrics.from_dict(data["transcript"]) if "transcript" in data else None,
            latency_metrics=LatencyMetrics.from_dict(data["latency"]) if "latency" in data else None,
            custom_metrics=data.get("custom", {}),
        )


def estimate_tokens(text: str) -> int:
    """Estimate token count from text.

    Uses a simple character-based estimation (approximately 4 chars per token).
    For more accurate counting, use tiktoken or the API's token counter.

    Args:
        text: Text to estimate tokens for

    Returns:
        Estimated token count
    """
    if not text:
        return 0
    # Rough estimation: ~4 characters per token for English text
    return len(text) // 4


def compute_transcript_metrics(transcript: "Transcript") -> TranscriptMetrics:
    """Compute metrics from a transcript.

    Args:
        transcript: The transcript to analyze

    Returns:
        TranscriptMetrics with computed values
    """
    metrics = TranscriptMetrics()

    # Count by entry type
    for entry in transcript.entries:
        if entry.type == "output":
            metrics.n_turns += 1
            # Estimate tokens in output
            if isinstance(entry.content, str):
                metrics.n_total_tokens += estimate_tokens(entry.content)
        elif entry.type == "tool_call":
            metrics.n_toolcalls += 1
        elif entry.type == "error":
            metrics.n_errors += 1
        elif entry.type == "reasoning":
            metrics.n_reasoning_steps += 1
            if isinstance(entry.content, str):
                metrics.n_total_tokens += estimate_tokens(entry.content)
        elif entry.type == "input":
            if isinstance(entry.content, str):
                metrics.n_total_tokens += estimate_tokens(entry.content)
            elif isinstance(entry.content, dict):
                # Estimate tokens from dict content
                import json
                metrics.n_total_tokens += estimate_tokens(json.dumps(entry.content))

    return metrics


def compute_latency_metrics(transcript: "Transcript") -> LatencyMetrics:
    """Compute latency metrics from a transcript.

    Args:
        transcript: The transcript to analyze

    Returns:
        LatencyMetrics with computed values
    """
    metrics = LatencyMetrics()

    if not transcript.entries:
        return metrics

    # Calculate total duration
    if transcript.start_time and transcript.end_time:
        metrics.total_duration_sec = (transcript.end_time - transcript.start_time).total_seconds()

    # Find first output for time_to_first_token
    first_output_time: datetime | None = None
    last_output_time: datetime | None = None
    total_output_tokens = 0

    for entry in transcript.entries:
        if entry.type == "output":
            if first_output_time is None:
                first_output_time = entry.timestamp
            last_output_time = entry.timestamp
            if isinstance(entry.content, str):
                total_output_tokens += estimate_tokens(entry.content)

    # Calculate time_to_first_token
    if transcript.start_time and first_output_time:
        metrics.time_to_first_token = (first_output_time - transcript.start_time).total_seconds()

    # Calculate time_to_last_token
    if transcript.start_time and last_output_time:
        metrics.time_to_last_token = (last_output_time - transcript.start_time).total_seconds()

    # Calculate output_tokens_per_sec
    if metrics.time_to_last_token > 0 and total_output_tokens > 0:
        # Time from first token to last token
        generation_time = metrics.time_to_last_token - metrics.time_to_first_token
        if generation_time > 0:
            metrics.output_tokens_per_sec = total_output_tokens / generation_time
        else:
            metrics.output_tokens_per_sec = float(total_output_tokens)  # Instant generation

    return metrics


def collect_metrics(
    transcript: "Transcript",
    configs: list[TrackedMetricsConfig] | None = None
) -> CollectedMetrics:
    """Collect all configured metrics from a transcript.

    Args:
        transcript: The transcript to analyze
        configs: List of metric configurations to collect

    Returns:
        CollectedMetrics with all requested metrics
    """
    collected = CollectedMetrics()

    if not configs:
        return collected

    for config in configs:
        if config.type == "transcript":
            collected.transcript_metrics = compute_transcript_metrics(transcript)
        elif config.type == "latency":
            collected.latency_metrics = compute_latency_metrics(transcript)

    return collected
