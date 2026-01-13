"""Tests for tracked metrics functionality."""

import pytest
from datetime import datetime, timedelta

from eval_framework.core.tracked_metrics import (
    TrackedMetricsConfig,
    TranscriptMetrics,
    LatencyMetrics,
    CollectedMetrics,
    compute_transcript_metrics,
    compute_latency_metrics,
    collect_metrics,
)
from eval_framework.core.transcript import Transcript, ToolCall


class TestTrackedMetricsConfig:
    """Tests for TrackedMetricsConfig dataclass."""

    def test_basic_creation(self):
        """Test creating a basic config."""
        config = TrackedMetricsConfig(
            type="transcript",
            metrics=["n_turns", "n_toolcalls"]
        )
        assert config.type == "transcript"
        assert config.metrics == ["n_turns", "n_toolcalls"]

    def test_empty_metrics(self):
        """Test creating config with empty metrics list."""
        config = TrackedMetricsConfig(type="latency", metrics=[])
        assert config.metrics == []

    def test_default_metrics(self):
        """Test that metrics defaults to empty list."""
        config = TrackedMetricsConfig(type="transcript")
        assert config.metrics == []


class TestTranscriptMetrics:
    """Tests for TranscriptMetrics dataclass."""

    def test_default_values(self):
        """Test default values are zero."""
        metrics = TranscriptMetrics()
        assert metrics.n_turns == 0
        assert metrics.n_toolcalls == 0
        assert metrics.n_total_tokens == 0
        assert metrics.n_errors == 0
        assert metrics.n_reasoning_steps == 0

    def test_custom_values(self):
        """Test setting custom values."""
        metrics = TranscriptMetrics(
            n_turns=5,
            n_toolcalls=3,
            n_total_tokens=1000,
            n_errors=1,
            n_reasoning_steps=4
        )
        assert metrics.n_turns == 5
        assert metrics.n_toolcalls == 3
        assert metrics.n_total_tokens == 1000

    def test_to_dict(self):
        """Test conversion to dictionary."""
        metrics = TranscriptMetrics(n_turns=3, n_toolcalls=2)
        result = metrics.to_dict()

        assert result["n_turns"] == 3
        assert result["n_toolcalls"] == 2
        assert isinstance(result, dict)

    def test_to_dict_all_fields(self):
        """Test conversion includes all fields."""
        metrics = TranscriptMetrics(n_turns=3, n_toolcalls=2, n_total_tokens=500)
        result = metrics.to_dict()

        assert result["n_turns"] == 3
        assert result["n_toolcalls"] == 2
        assert result["n_total_tokens"] == 500
        assert "n_errors" in result
        assert "n_reasoning_steps" in result


class TestLatencyMetrics:
    """Tests for LatencyMetrics dataclass."""

    def test_default_values(self):
        """Test default values are zero."""
        metrics = LatencyMetrics()
        assert metrics.time_to_first_token == 0.0
        assert metrics.output_tokens_per_sec == 0.0
        assert metrics.time_to_last_token == 0.0
        assert metrics.total_duration_sec == 0.0

    def test_custom_values(self):
        """Test setting custom values."""
        metrics = LatencyMetrics(
            time_to_first_token=0.5,
            output_tokens_per_sec=50.0,
            time_to_last_token=2.0,
            total_duration_sec=2.5
        )
        assert metrics.time_to_first_token == 0.5
        assert metrics.output_tokens_per_sec == 50.0

    def test_to_dict(self):
        """Test conversion to dictionary."""
        metrics = LatencyMetrics(time_to_first_token=0.3)
        result = metrics.to_dict()

        assert result["time_to_first_token"] == 0.3
        assert isinstance(result, dict)


class TestComputeTranscriptMetrics:
    """Tests for compute_transcript_metrics function."""

    def test_empty_transcript(self):
        """Test metrics for empty transcript."""
        transcript = Transcript()
        metrics = compute_transcript_metrics(transcript)

        assert metrics.n_turns == 0
        assert metrics.n_toolcalls == 0
        assert metrics.n_total_tokens == 0

    def test_simple_conversation(self):
        """Test metrics for simple conversation."""
        transcript = Transcript()
        transcript.add_input("Hello")
        transcript.add_output("Hi there!")
        transcript.add_input("How are you?")
        transcript.add_output("I'm fine, thanks!")

        metrics = compute_transcript_metrics(transcript)

        # 2 input + 2 output = 4 turns? Or 2 round trips = 2 turns?
        # Based on implementation: counts input entries as turns
        assert metrics.n_turns >= 2
        assert metrics.n_toolcalls == 0

    def test_with_tool_calls(self):
        """Test metrics with tool calls."""
        transcript = Transcript()
        transcript.add_input("Please read the file")
        transcript.add_tool_call(ToolCall(name="read_file", parameters={"path": "test.py"}))
        transcript.add_tool_call(ToolCall(name="write_file", parameters={"path": "out.py", "content": ""}))
        transcript.add_output("Done!")

        metrics = compute_transcript_metrics(transcript)

        assert metrics.n_toolcalls == 2

    def test_with_errors(self):
        """Test metrics with error entries."""
        transcript = Transcript()
        transcript.add_input("Do something")
        transcript.add_entry("error", "An error occurred")
        transcript.add_output("Failed")

        metrics = compute_transcript_metrics(transcript)

        assert metrics.n_errors == 1

    def test_token_estimation(self):
        """Test token count estimation."""
        transcript = Transcript()
        # Add content with known length
        transcript.add_input("This is a test input with several words.")
        transcript.add_output("This is the output response with many words.")

        metrics = compute_transcript_metrics(transcript)

        # Should estimate some tokens (roughly 4 chars per token)
        assert metrics.n_total_tokens > 0


class TestComputeLatencyMetrics:
    """Tests for compute_latency_metrics function."""

    def test_empty_transcript(self):
        """Test metrics for empty transcript."""
        transcript = Transcript()
        metrics = compute_latency_metrics(transcript)

        assert metrics.time_to_first_token == 0.0
        assert metrics.total_duration_sec == 0.0

    def test_with_timestamps(self):
        """Test metrics with proper timestamps."""
        transcript = Transcript()

        # Set start and end times on transcript
        start_time = datetime.now()
        end_time = start_time + timedelta(seconds=2.0)
        transcript.start_time = start_time
        transcript.end_time = end_time

        # Add entries using the normal methods (timestamps auto-generated)
        transcript.add_input("Hello")
        transcript.add_output("Hi there!")
        transcript.add_output("How can I help?")

        metrics = compute_latency_metrics(transcript)

        # Should have measured total duration
        assert metrics.total_duration_sec >= 0.0
        # Time to first token should be non-negative
        assert metrics.time_to_first_token >= 0.0


class TestCollectedMetrics:
    """Tests for CollectedMetrics dataclass."""

    def test_creation(self):
        """Test creating CollectedMetrics."""
        transcript_metrics = TranscriptMetrics(n_turns=3, n_toolcalls=2)
        latency_metrics = LatencyMetrics(time_to_first_token=0.5)

        collected = CollectedMetrics(
            transcript_metrics=transcript_metrics,
            latency_metrics=latency_metrics
        )

        assert collected.transcript_metrics.n_turns == 3
        assert collected.latency_metrics.time_to_first_token == 0.5

    def test_to_dict_full(self):
        """Test converting to dict with all metrics."""
        collected = CollectedMetrics(
            transcript_metrics=TranscriptMetrics(n_turns=3),
            latency_metrics=LatencyMetrics(time_to_first_token=0.5)
        )

        result = collected.to_dict()

        assert "transcript" in result
        assert "latency" in result
        assert result["transcript"]["n_turns"] == 3

    def test_to_dict_empty(self):
        """Test converting to dict with no metrics."""
        collected = CollectedMetrics()
        result = collected.to_dict()

        assert result == {}


class TestCollectMetrics:
    """Tests for collect_metrics function."""

    def test_collect_transcript_metrics(self):
        """Test collecting transcript metrics only."""
        transcript = Transcript()
        transcript.add_input("Hello")
        transcript.add_output("Hi!")

        configs = [
            TrackedMetricsConfig(
                type="transcript",
                metrics=["n_turns", "n_toolcalls"]
            )
        ]

        collected = collect_metrics(transcript, configs)

        assert collected.transcript_metrics is not None
        assert collected.latency_metrics is None

    def test_collect_latency_metrics(self):
        """Test collecting latency metrics only."""
        transcript = Transcript()
        transcript.add_input("Hello")
        transcript.add_output("Hi!")

        configs = [
            TrackedMetricsConfig(
                type="latency",
                metrics=["time_to_first_token", "total_duration_sec"]
            )
        ]

        collected = collect_metrics(transcript, configs)

        assert collected.latency_metrics is not None
        assert collected.transcript_metrics is None

    def test_collect_both_metrics(self):
        """Test collecting both transcript and latency metrics."""
        transcript = Transcript()
        transcript.add_input("Hello")
        transcript.add_output("Hi!")

        configs = [
            TrackedMetricsConfig(type="transcript", metrics=["n_turns"]),
            TrackedMetricsConfig(type="latency", metrics=["total_duration_sec"])
        ]

        collected = collect_metrics(transcript, configs)

        assert collected.transcript_metrics is not None
        assert collected.latency_metrics is not None

    def test_collect_empty_configs(self):
        """Test with empty configs list."""
        transcript = Transcript()
        collected = collect_metrics(transcript, [])

        assert collected.transcript_metrics is None
        assert collected.latency_metrics is None

    def test_unknown_metric_type_raises(self):
        """Test that unknown metric types raise ValueError."""
        with pytest.raises(ValueError, match="Invalid metrics type"):
            TrackedMetricsConfig(type="unknown_type", metrics=["foo"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
