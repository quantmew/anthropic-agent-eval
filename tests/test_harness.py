"""Tests for evaluation harness."""

import pytest
import asyncio
from datetime import datetime
from pathlib import Path

from eval_framework.harness.agent_harness import (
    AgentHarness,
    MockAgentHarness,
    Tool,
    AgentConfig,
)
from eval_framework.harness.user_simulator import (
    UserSimulator,
    SimulatorConfig,
    ConversationTurn,
)
from eval_framework.harness.eval_harness import EvalHarness, EvalResults
from eval_framework.core.task import Task, GraderConfig
from eval_framework.core.transcript import Transcript, ToolCall
from eval_framework.core.outcome import Outcome
from eval_framework.core.trial import Trial
from eval_framework.graders.base import GraderResult


class TestTool:
    """Tests for Tool class."""

    def test_tool_creation(self):
        """Test creating a tool."""
        tool = Tool(
            name="test_tool",
            description="A test tool",
            parameters={"type": "object", "properties": {"arg1": {"type": "string"}}},
            function=lambda arg1: f"Result: {arg1}"
        )

        assert tool.name == "test_tool"
        assert tool.description == "A test tool"

    def test_tool_anthropic_format(self):
        """Test converting tool to Anthropic API format."""
        tool = Tool(
            name="read_file",
            description="Read a file",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"}
                },
                "required": ["path"]
            }
        )

        api_format = tool.to_anthropic_tool()
        assert api_format["name"] == "read_file"
        assert api_format["description"] == "Read a file"
        assert "input_schema" in api_format

    @pytest.mark.asyncio
    async def test_tool_execution(self):
        """Test executing a tool."""
        tool = Tool(
            name="add",
            description="Add two numbers",
            function=lambda a, b: a + b
        )

        result = await tool.execute(a=2, b=3)
        assert result == 5

    @pytest.mark.asyncio
    async def test_async_tool_execution(self):
        """Test executing an async tool."""
        async def async_add(a, b):
            await asyncio.sleep(0.01)
            return a + b

        tool = Tool(
            name="async_add",
            description="Add two numbers asynchronously",
            async_function=async_add
        )

        result = await tool.execute(a=2, b=3)
        assert result == 5


class TestMockAgentHarness:
    """Tests for MockAgentHarness."""

    @pytest.mark.asyncio
    async def test_mock_responses(self):
        """Test that mock harness returns predefined responses."""
        responses = [
            {"output": "Response 1", "success": True},
            {"output": "Response 2", "success": True},
        ]

        harness = MockAgentHarness(responses=responses)

        transcript1, outcome1 = await harness.run({"prompt": "Test 1"})
        assert transcript1.get_final_output() == "Response 1"
        assert outcome1.success is True

        transcript2, outcome2 = await harness.run({"prompt": "Test 2"})
        assert transcript2.get_final_output() == "Response 2"

    @pytest.mark.asyncio
    async def test_mock_with_tool_calls(self):
        """Test mock harness with simulated tool calls."""
        responses = [{
            "output": "Done",
            "success": True,
            "tool_calls": [
                {"name": "read_file", "parameters": {"path": "test.py"}, "result": "file content"}
            ]
        }]

        harness = MockAgentHarness(responses=responses)
        transcript, outcome = await harness.run({"prompt": "Read file"})

        tool_calls = transcript.get_tool_calls()
        assert len(tool_calls) == 1
        assert tool_calls[0]["name"] == "read_file"

    @pytest.mark.asyncio
    async def test_mock_failed_response(self):
        """Test mock harness with failed response."""
        responses = [{"output": "", "success": False, "error": "Test error"}]

        harness = MockAgentHarness(responses=responses)
        transcript, outcome = await harness.run({"prompt": "Fail"})

        assert outcome.success is False
        assert outcome.error == "Test error"


class TestEvalHarness:
    """Tests for EvalHarness."""

    @pytest.fixture
    def sample_tasks(self):
        """Create sample tasks for testing."""
        return [
            Task(
                id="task1",
                description="Test task 1",
                input={"prompt": "Hello"},
                graders=[
                    GraderConfig(
                        type="string_match",
                        params={"pattern": "hello", "mode": "contains", "case_sensitive": False}
                    )
                ]
            ),
            Task(
                id="task2",
                description="Test task 2",
                input={"prompt": "Goodbye"},
                graders=[
                    GraderConfig(
                        type="string_match",
                        params={"pattern": "bye", "mode": "contains", "case_sensitive": False}
                    )
                ]
            ),
        ]

    @pytest.fixture
    def mock_agent(self):
        """Create mock agent with appropriate responses."""
        responses = [
            {"output": "Hello there!", "success": True},
            {"output": "Hello again!", "success": True},
            {"output": "Goodbye!", "success": True},
            {"output": "Bye bye!", "success": True},
        ]
        return MockAgentHarness(responses=responses)

    @pytest.mark.asyncio
    async def test_run_evaluation(self, sample_tasks, mock_agent):
        """Test running a complete evaluation."""
        harness = EvalHarness(sample_tasks, mock_agent)
        results = await harness.run_evaluation(trials_per_task=2, max_concurrent=2)

        assert results.total_tasks == 2
        assert results.total_trials == 4
        assert "task1" in results.task_trials
        assert "task2" in results.task_trials
        assert len(results.task_trials["task1"]) == 2

    @pytest.mark.asyncio
    async def test_evaluation_metrics(self, sample_tasks, mock_agent):
        """Test that metrics are computed correctly."""
        harness = EvalHarness(sample_tasks, mock_agent)
        results = await harness.run_evaluation(trials_per_task=2)

        assert "mean_pass@1" in results.metrics
        assert "mean_pass^1" in results.metrics
        assert "overall_pass_rate" in results.metrics

    @pytest.mark.asyncio
    async def test_specific_task_ids(self, sample_tasks, mock_agent):
        """Test running specific tasks by ID."""
        harness = EvalHarness(sample_tasks, mock_agent)
        results = await harness.run_evaluation(
            trials_per_task=1,
            task_ids=["task1"]
        )

        assert results.total_tasks == 1
        assert "task1" in results.task_trials
        assert "task2" not in results.task_trials


class TestEvalResults:
    """Tests for EvalResults class."""

    def test_results_summary(self):
        """Test generating results summary."""
        results = EvalResults(
            task_trials={
                "task1": [
                    Trial(
                        task_id="task1",
                        trial_number=1,
                        transcript=Transcript(),
                        outcome=Outcome(),
                        passed=True,
                        score=0.9
                    )
                ]
            },
            metrics={"mean_pass@1": 1.0},
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        summary = results.summary()
        assert "EVALUATION RESULTS" in summary
        assert "Tasks: 1" in summary

    def test_results_serialization(self, tmp_path):
        """Test saving and loading results."""
        results = EvalResults(
            task_trials={
                "task1": [
                    Trial(
                        task_id="task1",
                        trial_number=1,
                        transcript=Transcript(),
                        outcome=Outcome(),
                        passed=True,
                        score=0.85
                    )
                ]
            },
            metrics={"overall_pass_rate": 1.0},
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        # Save
        path = tmp_path / "results.json"
        results.save(str(path))
        assert path.exists()

        # Load
        loaded = EvalResults.load(str(path))
        assert loaded.total_tasks == results.total_tasks
        assert loaded.metrics == results.metrics

    def test_failed_tasks(self):
        """Test getting failed tasks."""
        results = EvalResults(
            task_trials={
                "task1": [
                    Trial(task_id="task1", trial_number=1, transcript=Transcript(),
                          outcome=Outcome(), passed=True, score=1.0)
                ],
                "task2": [
                    Trial(task_id="task2", trial_number=1, transcript=Transcript(),
                          outcome=Outcome(), passed=False, score=0.0)
                ],
            }
        )

        failed = results.get_failed_tasks()
        assert "task2" in failed
        assert "task1" not in failed


class TestTrial:
    """Tests for Trial class."""

    def test_trial_compute_passed(self):
        """Test computing pass status from grader results."""
        trial = Trial(
            task_id="test",
            trial_number=1,
            transcript=Transcript(),
            outcome=Outcome(),
        )

        trial.grader_results = {
            "grader1": GraderResult(score=1.0, passed=True, feedback=""),
            "grader2": GraderResult(score=0.8, passed=True, feedback=""),
        }

        assert trial.compute_passed() is True
        assert trial.compute_passed(["grader1"]) is True

    def test_trial_compute_score(self):
        """Test computing aggregate score."""
        trial = Trial(
            task_id="test",
            trial_number=1,
            transcript=Transcript(),
            outcome=Outcome(),
        )

        trial.grader_results = {
            "grader1": GraderResult(score=1.0, passed=True, feedback=""),
            "grader2": GraderResult(score=0.5, passed=False, feedback=""),
        }

        score = trial.compute_score()
        assert score == pytest.approx(0.75)  # Average of 1.0 and 0.5

    def test_trial_serialization(self):
        """Test trial to_dict and from_dict."""
        trial = Trial(
            task_id="test",
            trial_number=1,
            transcript=Transcript(),
            outcome=Outcome(state={"key": "value"}),
            passed=True,
            score=0.9,
        )
        trial.grader_results = {
            "grader1": GraderResult(score=0.9, passed=True, feedback="Good")
        }

        data = trial.to_dict()
        restored = Trial.from_dict(data)

        assert restored.task_id == trial.task_id
        assert restored.passed == trial.passed
        assert restored.score == trial.score


class TestSimulatorConfig:
    """Tests for SimulatorConfig dataclass."""

    def test_basic_config(self):
        """Test creating basic config."""
        config = SimulatorConfig(
            scenario="Customer support for password reset"
        )
        assert config.scenario == "Customer support for password reset"
        assert config.persona is None
        assert config.goal is None
        assert config.max_turns == 10

    def test_full_config(self):
        """Test creating full config."""
        config = SimulatorConfig(
            scenario="Technical support",
            persona="Frustrated user",
            goal="Get help with login",
            max_turns=5,
            end_conditions=["thank you", "goodbye"],
            model="claude-sonnet-4-20250514",
            temperature=0.5
        )
        assert config.scenario == "Technical support"
        assert config.persona == "Frustrated user"
        assert config.goal == "Get help with login"
        assert config.max_turns == 5
        assert len(config.end_conditions) == 2


class TestConversationTurn:
    """Tests for ConversationTurn dataclass."""

    def test_user_turn(self):
        """Test creating user turn."""
        turn = ConversationTurn(
            role="user",
            content="Hello, I need help"
        )
        assert turn.role == "user"
        assert turn.content == "Hello, I need help"
        assert turn.timestamp is not None

    def test_assistant_turn(self):
        """Test creating assistant turn."""
        turn = ConversationTurn(
            role="assistant",
            content="How can I help you?"
        )
        assert turn.role == "assistant"

    def test_to_dict(self):
        """Test converting turn to dict."""
        turn = ConversationTurn(
            role="user",
            content="Test message",
            metadata={"key": "value"}
        )
        result = turn.to_dict()

        assert result["role"] == "user"
        assert result["content"] == "Test message"
        assert result["metadata"] == {"key": "value"}
        assert "timestamp" in result


class TestUserSimulator:
    """Tests for UserSimulator class."""

    def test_initialization(self):
        """Test basic initialization."""
        simulator = UserSimulator(
            scenario="Customer support",
            persona="Helpful user",
            goal="Ask about product"
        )

        assert simulator.config.scenario == "Customer support"
        assert simulator.config.persona == "Helpful user"
        assert simulator.config.goal == "Ask about product"
        assert simulator.conversation == []
        assert simulator.turn_count == 0
        assert simulator.is_complete() is False

    def test_end_conditions(self):
        """Test end condition detection."""
        simulator = UserSimulator(
            scenario="Support call",
            end_conditions=["thank you", "resolved"]
        )

        # Manually trigger end condition check
        assert simulator._check_end_conditions("Thank you for your help!") is True
        assert simulator.is_complete() is True
        assert "end_condition_met" in simulator.completion_reason

    def test_end_conditions_no_match(self):
        """Test that non-matching messages don't trigger end."""
        simulator = UserSimulator(
            scenario="Support call",
            end_conditions=["thank you", "resolved"]
        )

        assert simulator._check_end_conditions("I have another question") is False
        assert simulator.is_complete() is False

    def test_completion_markers(self):
        """Test completion phrase detection."""
        simulator = UserSimulator(scenario="Test")

        # Check common completion phrases
        simulator._check_completion_markers("Thank you for your help!")
        assert simulator.is_complete() is True
        assert simulator.completion_reason == "user_satisfied"

    def test_reset(self):
        """Test resetting simulator."""
        simulator = UserSimulator(scenario="Test")

        # Add some state
        simulator.conversation.append(ConversationTurn(role="user", content="Hello"))
        simulator.turn_count = 5
        simulator._completed = True
        simulator._completion_reason = "test"

        # Reset
        simulator.reset()

        assert simulator.conversation == []
        assert simulator.turn_count == 0
        assert simulator.is_complete() is False
        assert simulator.completion_reason is None

    def test_get_summary(self):
        """Test getting conversation summary."""
        simulator = UserSimulator(
            scenario="Test scenario",
            persona="Test persona",
            goal="Test goal"
        )

        # Add some turns
        simulator.conversation.append(ConversationTurn(role="user", content="Hello"))
        simulator.conversation.append(ConversationTurn(role="assistant", content="Hi!"))

        summary = simulator.get_summary()

        assert summary["total_turns"] == 2
        assert summary["user_turns"] == 1
        assert summary["assistant_turns"] == 1
        assert summary["scenario"] == "Test scenario"
        assert summary["persona"] == "Test persona"
        assert summary["goal"] == "Test goal"

    def test_get_conversation_history(self):
        """Test getting conversation history."""
        simulator = UserSimulator(scenario="Test")

        simulator.conversation.append(ConversationTurn(role="user", content="Hello"))
        simulator.conversation.append(ConversationTurn(role="assistant", content="Hi!"))

        history = simulator.get_conversation_history()

        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[0]["content"] == "Hello"
        assert history[1]["role"] == "assistant"

    def test_last_messages(self):
        """Test getting last user/assistant messages."""
        simulator = UserSimulator(scenario="Test")

        # Initially None
        assert simulator.last_user_message is None
        assert simulator.last_assistant_message is None

        # Add turns
        simulator.conversation.append(ConversationTurn(role="user", content="User 1"))
        simulator.conversation.append(ConversationTurn(role="assistant", content="Assistant 1"))
        simulator.conversation.append(ConversationTurn(role="user", content="User 2"))

        assert simulator.last_user_message == "User 2"
        assert simulator.last_assistant_message == "Assistant 1"

    def test_max_turns_limit(self):
        """Test max turns limit check."""
        simulator = UserSimulator(scenario="Test", max_turns=2)
        simulator.turn_count = 2

        # Simulate the respond logic
        if simulator.turn_count >= simulator.config.max_turns:
            simulator._completed = True
            simulator._completion_reason = "max_turns_reached"

        assert simulator.is_complete() is True
        assert simulator.completion_reason == "max_turns_reached"

    def test_build_system_prompt(self):
        """Test system prompt building."""
        simulator = UserSimulator(
            scenario="Customer support for a software product",
            persona="Frustrated user experiencing login issues",
            goal="Get help resetting password"
        )

        prompt = simulator._build_system_prompt()

        assert "Customer support for a software product" in prompt
        assert "Frustrated user experiencing login issues" in prompt
        assert "Get help resetting password" in prompt
        assert "Guidelines:" in prompt

    def test_build_conversation_context_empty(self):
        """Test conversation context when empty."""
        simulator = UserSimulator(scenario="Test")
        context = simulator._build_conversation_context()

        assert "start of the conversation" in context.lower()

    def test_build_conversation_context_with_history(self):
        """Test conversation context with history."""
        simulator = UserSimulator(scenario="Test")
        simulator.conversation.append(ConversationTurn(role="user", content="Hello"))
        simulator.conversation.append(ConversationTurn(role="assistant", content="Hi there!"))

        context = simulator._build_conversation_context()

        assert "User: Hello" in context
        assert "Assistant: Hi there!" in context


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
