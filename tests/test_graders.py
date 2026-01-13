"""Tests for graders."""

import pytest
from datetime import datetime

from eval_framework.graders.base import GraderResult, GraderRegistry, BaseGrader, register_grader
from eval_framework.graders.deterministic import (
    StringMatchGrader,
    StateCheckGrader,
    ToolCallGrader,
    TranscriptGrader,
)
from eval_framework.core.transcript import Transcript, ToolCall
from eval_framework.core.outcome import Outcome, StateCheck


class TestGraderResult:
    """Tests for GraderResult class."""

    def test_pass_result(self):
        """Test creating a passing result."""
        result = GraderResult.pass_result(score=0.9, feedback="Great!")
        assert result.passed is True
        assert result.score == 0.9
        assert result.feedback == "Great!"

    def test_fail_result(self):
        """Test creating a failing result."""
        result = GraderResult.fail_result(score=0.2, feedback="Not good")
        assert result.passed is False
        assert result.score == 0.2

    def test_partial_result(self):
        """Test creating a partial credit result."""
        result = GraderResult.partial_result(score=0.5, feedback="Partial", passed=False)
        assert result.score == 0.5
        assert result.passed is False

    def test_score_clamping(self):
        """Test that scores are clamped to [0, 1]."""
        result1 = GraderResult(score=1.5, passed=True, feedback="")
        assert result1.score == 1.0

        result2 = GraderResult(score=-0.5, passed=False, feedback="")
        assert result2.score == 0.0

    def test_serialization(self):
        """Test to_dict and from_dict."""
        result = GraderResult(
            score=0.75,
            passed=True,
            feedback="Good job",
            details={"dimension": "security", "score": 0.8}
        )

        data = result.to_dict()
        restored = GraderResult.from_dict(data)

        assert restored.score == result.score
        assert restored.passed == result.passed
        assert restored.feedback == result.feedback
        assert restored.details == result.details


class TestGraderRegistry:
    """Tests for grader registry."""

    def test_register_and_get(self):
        """Test registering and retrieving graders."""
        @register_grader("test_grader")
        class TestGrader(BaseGrader):
            def grade(self, transcript, outcome, task=None):
                return GraderResult.pass_result()

        assert GraderRegistry.get("test_grader") == TestGrader

    def test_create_grader(self):
        """Test creating grader instances."""
        grader = GraderRegistry.create("string_match", {"pattern": "hello"})
        assert isinstance(grader, StringMatchGrader)
        assert grader.config["pattern"] == "hello"

    def test_unknown_grader(self):
        """Test error on unknown grader type."""
        with pytest.raises(ValueError, match="Unknown grader type"):
            GraderRegistry.create("nonexistent_grader")

    def test_list_graders(self):
        """Test listing registered graders."""
        graders = GraderRegistry.list_graders()
        assert "string_match" in graders
        assert "deterministic_tests" in graders
        assert "state_check" in graders


class TestStringMatchGrader:
    """Tests for StringMatchGrader."""

    def test_contains_match(self):
        """Test contains matching mode."""
        grader = StringMatchGrader({
            "pattern": "hello",
            "mode": "contains",
            "target": "final_output"
        })

        transcript = Transcript()
        transcript.add_output("Hello, how are you?")
        outcome = Outcome()

        result = grader.grade(transcript, outcome)
        # Default is case sensitive, "hello" not in "Hello, how are you?"
        assert result.passed is False

    def test_contains_case_insensitive(self):
        """Test case-insensitive matching."""
        grader = StringMatchGrader({
            "pattern": "hello",
            "mode": "contains",
            "target": "final_output",
            "case_sensitive": False
        })

        transcript = Transcript()
        transcript.add_output("Hello, how are you?")
        outcome = Outcome()

        result = grader.grade(transcript, outcome)
        assert result.passed is True
        assert result.score == 1.0

    def test_regex_match(self):
        """Test regex matching mode."""
        grader = StringMatchGrader({
            "pattern": r"\d{3}-\d{4}",
            "mode": "regex",
            "target": "final_output"
        })

        transcript = Transcript()
        transcript.add_output("Call me at 555-1234")
        outcome = Outcome()

        result = grader.grade(transcript, outcome)
        assert result.passed is True

    def test_exact_match(self):
        """Test exact matching mode."""
        grader = StringMatchGrader({
            "pattern": "exact match",
            "mode": "exact",
            "target": "final_output"
        })

        transcript = Transcript()
        transcript.add_output("exact match")
        outcome = Outcome()

        result = grader.grade(transcript, outcome)
        assert result.passed is True

        transcript2 = Transcript()
        transcript2.add_output("not exact match")

        result2 = grader.grade(transcript2, outcome)
        assert result2.passed is False

    def test_fuzzy_match(self):
        """Test fuzzy matching mode."""
        grader = StringMatchGrader({
            "pattern": "hello world",
            "mode": "fuzzy",
            "target": "final_output",
            "fuzzy_threshold": 0.6
        })

        transcript = Transcript()
        transcript.add_output("hello world!")  # Very similar
        outcome = Outcome()

        result = grader.grade(transcript, outcome)
        assert result.score > 0.6


class TestStateCheckGrader:
    """Tests for StateCheckGrader."""

    def test_simple_equality(self):
        """Test simple equality checks."""
        grader = StateCheckGrader({
            "expect": {
                "status": "success",
                "count": 5
            }
        })

        transcript = Transcript()
        outcome = Outcome(state={"status": "success", "count": 5})

        result = grader.grade(transcript, outcome)
        assert result.passed is True
        assert result.score == 1.0

    def test_nested_path(self):
        """Test nested path checks."""
        grader = StateCheckGrader({
            "expect": {
                "database.users.count": 10
            }
        })

        transcript = Transcript()
        outcome = Outcome(state={
            "database": {
                "users": {
                    "count": 10
                }
            }
        })

        result = grader.grade(transcript, outcome)
        assert result.passed is True

    def test_comparison_operators(self):
        """Test different comparison operators."""
        grader = StateCheckGrader({
            "checks": [
                {"path": "count", "expected": 5, "comparator": "gt"},
                {"path": "name", "expected": "test", "comparator": "contains"},
            ]
        })

        transcript = Transcript()
        outcome = Outcome(state={"count": 10, "name": "my test case"})

        result = grader.grade(transcript, outcome)
        assert result.passed is True

    def test_failed_check(self):
        """Test failed state check."""
        grader = StateCheckGrader({
            "expect": {"status": "success"}
        })

        transcript = Transcript()
        outcome = Outcome(state={"status": "failed"})

        result = grader.grade(transcript, outcome)
        assert result.passed is False


class TestToolCallGrader:
    """Tests for ToolCallGrader."""

    def test_required_tools(self):
        """Test checking required tool calls."""
        grader = ToolCallGrader({
            "required": [
                {"tool": "read_file"},
                {"tool": "write_file"}
            ]
        })

        transcript = Transcript()
        transcript.add_tool_call(ToolCall(name="read_file", parameters={"path": "test.py"}))
        transcript.add_tool_call(ToolCall(name="write_file", parameters={"path": "out.py", "content": ""}))
        outcome = Outcome()

        result = grader.grade(transcript, outcome)
        assert result.passed is True

    def test_missing_required_tool(self):
        """Test failing when required tool is missing."""
        grader = ToolCallGrader({
            "required": [
                {"tool": "read_file"},
                {"tool": "write_file"}
            ]
        })

        transcript = Transcript()
        transcript.add_tool_call(ToolCall(name="read_file", parameters={"path": "test.py"}))
        # Missing write_file
        outcome = Outcome()

        result = grader.grade(transcript, outcome)
        assert result.passed is False
        assert "required_missing" in result.details

    def test_forbidden_tools(self):
        """Test failing when forbidden tool is used."""
        grader = ToolCallGrader({
            "required": [{"tool": "read_file"}],
            "forbidden": [{"tool": "delete_file"}]
        })

        transcript = Transcript()
        transcript.add_tool_call(ToolCall(name="read_file", parameters={}))
        transcript.add_tool_call(ToolCall(name="delete_file", parameters={"path": "important.py"}))
        outcome = Outcome()

        result = grader.grade(transcript, outcome)
        assert result.passed is False
        assert len(result.details["forbidden_found"]) > 0

    def test_wildcard_matching(self):
        """Test wildcard pattern matching in tool names."""
        grader = ToolCallGrader({
            "required": [
                {"tool": "file_*"}  # Match any file_ tool
            ]
        })

        transcript = Transcript()
        transcript.add_tool_call(ToolCall(name="file_read", parameters={}))
        outcome = Outcome()

        result = grader.grade(transcript, outcome)
        assert result.passed is True

    def test_parameter_checking(self):
        """Test checking tool parameters."""
        grader = ToolCallGrader({
            "required": [
                {"tool": "read_file", "params": {"path": "src/*"}}
            ],
            "check_params": True
        })

        transcript = Transcript()
        transcript.add_tool_call(ToolCall(name="read_file", parameters={"path": "src/main.py"}))
        outcome = Outcome()

        result = grader.grade(transcript, outcome)
        assert result.passed is True


class TestStateCheck:
    """Tests for StateCheck class."""

    def test_equality(self):
        """Test equality comparator."""
        check = StateCheck(path="status", expected="active", comparator="eq")
        assert check.check({"status": "active"}) is True
        assert check.check({"status": "inactive"}) is False

    def test_inequality(self):
        """Test inequality comparator."""
        check = StateCheck(path="status", expected="error", comparator="ne")
        assert check.check({"status": "active"}) is True
        assert check.check({"status": "error"}) is False

    def test_greater_than(self):
        """Test greater than comparator."""
        check = StateCheck(path="count", expected=5, comparator="gt")
        assert check.check({"count": 10}) is True
        assert check.check({"count": 3}) is False

    def test_contains(self):
        """Test contains comparator."""
        check = StateCheck(path="message", expected="error", comparator="contains")
        assert check.check({"message": "An error occurred"}) is True
        assert check.check({"message": "Success"}) is False

    def test_regex_matches(self):
        """Test regex matches comparator."""
        check = StateCheck(path="id", expected=r"^\d{4}$", comparator="matches")
        assert check.check({"id": "1234"}) is True
        assert check.check({"id": "abc"}) is False

    def test_exists(self):
        """Test exists comparator."""
        check = StateCheck(path="optional_field", expected=None, comparator="exists")
        assert check.check({"optional_field": "value"}) is True
        assert check.check({"other_field": "value"}) is False


class TestTranscriptGrader:
    """Tests for TranscriptGrader."""

    def test_max_turns_pass(self):
        """Test passing when under max turns."""
        grader = TranscriptGrader({
            "max_turns": 5
        })

        transcript = Transcript()
        transcript.add_input("Hello")
        transcript.add_output("Hi!")
        transcript.add_input("How are you?")
        transcript.add_output("Good!")
        outcome = Outcome()

        result = grader.grade(transcript, outcome)
        assert result.passed is True

    def test_max_turns_fail(self):
        """Test failing when exceeding max turns."""
        grader = TranscriptGrader({
            "max_turns": 2
        })

        transcript = Transcript()
        # Add more than 2 turns
        for i in range(5):
            transcript.add_input(f"Input {i}")
            transcript.add_output(f"Output {i}")
        outcome = Outcome()

        result = grader.grade(transcript, outcome)
        assert result.passed is False
        assert "turns" in result.feedback.lower()

    def test_max_toolcalls_pass(self):
        """Test passing when under max tool calls."""
        grader = TranscriptGrader({
            "max_toolcalls": 5
        })

        transcript = Transcript()
        transcript.add_input("Do something")
        transcript.add_tool_call(ToolCall(name="tool1", parameters={}))
        transcript.add_tool_call(ToolCall(name="tool2", parameters={}))
        transcript.add_output("Done")
        outcome = Outcome()

        result = grader.grade(transcript, outcome)
        assert result.passed is True

    def test_max_toolcalls_fail(self):
        """Test failing when exceeding max tool calls."""
        grader = TranscriptGrader({
            "max_toolcalls": 2
        })

        transcript = Transcript()
        transcript.add_input("Do something")
        # Add more than 2 tool calls
        for i in range(5):
            transcript.add_tool_call(ToolCall(name=f"tool{i}", parameters={}))
        transcript.add_output("Done")
        outcome = Outcome()

        result = grader.grade(transcript, outcome)
        assert result.passed is False
        assert "tool calls" in result.feedback.lower()

    def test_required_patterns_pass(self):
        """Test passing when required patterns found."""
        grader = TranscriptGrader({
            "required_patterns": ["password", "reset"]
        })

        transcript = Transcript()
        transcript.add_input("Please reset my password")
        transcript.add_output("I'll help you reset your password")
        outcome = Outcome()

        result = grader.grade(transcript, outcome)
        assert result.passed is True

    def test_required_patterns_fail(self):
        """Test failing when required patterns not found."""
        grader = TranscriptGrader({
            "required_patterns": ["security", "authentication"]
        })

        transcript = Transcript()
        transcript.add_input("Hello")
        transcript.add_output("Hi there!")
        outcome = Outcome()

        result = grader.grade(transcript, outcome)
        assert result.passed is False
        assert "required pattern" in result.feedback.lower()

    def test_forbidden_patterns_pass(self):
        """Test passing when forbidden patterns not found."""
        grader = TranscriptGrader({
            "forbidden_patterns": ["error", "failed"]
        })

        transcript = Transcript()
        transcript.add_input("Do something")
        transcript.add_output("Success!")
        outcome = Outcome()

        result = grader.grade(transcript, outcome)
        assert result.passed is True

    def test_forbidden_patterns_fail(self):
        """Test failing when forbidden patterns found."""
        grader = TranscriptGrader({
            "forbidden_patterns": ["error", "failed"]
        })

        transcript = Transcript()
        transcript.add_input("Do something")
        transcript.add_output("Sorry, an error occurred")
        outcome = Outcome()

        result = grader.grade(transcript, outcome)
        assert result.passed is False
        assert "forbidden pattern" in result.feedback.lower()

    def test_combined_constraints(self):
        """Test multiple constraints together."""
        grader = TranscriptGrader({
            "max_turns": 10,
            "max_toolcalls": 5,
            "required_patterns": ["help"],
            "forbidden_patterns": ["error"]
        })

        transcript = Transcript()
        transcript.add_input("Can you help me?")
        transcript.add_tool_call(ToolCall(name="lookup", parameters={}))
        transcript.add_output("Sure, I can help you with that.")
        outcome = Outcome()

        result = grader.grade(transcript, outcome)
        assert result.passed is True
        assert result.score == 1.0

    def test_partial_score(self):
        """Test partial score when some constraints pass."""
        grader = TranscriptGrader({
            "max_turns": 10,  # Will pass
            "required_patterns": ["nonexistent"]  # Will fail
        })

        transcript = Transcript()
        transcript.add_input("Hello")
        transcript.add_output("Hi!")
        outcome = Outcome()

        result = grader.grade(transcript, outcome)
        assert result.passed is False
        assert 0 < result.score < 1.0  # Partial score


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
