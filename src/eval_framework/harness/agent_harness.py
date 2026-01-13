"""Agent harness for wrapping and executing agents.

The agent harness provides a standardized interface for running agents
and capturing their interactions as transcripts.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable
from datetime import datetime
import asyncio
import traceback

from eval_framework.core.transcript import Transcript, ToolCall, ToolResult
from eval_framework.core.outcome import Outcome


@dataclass
class Tool:
    """Definition of a tool available to the agent.

    Attributes:
        name: Tool name
        description: Tool description for the agent
        parameters: JSON schema for tool parameters
        function: The actual function to execute
        async_function: Async version of the function
    """
    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
    function: Callable[..., Any] | None = None
    async_function: Callable[..., Awaitable[Any]] | None = None

    def to_anthropic_tool(self) -> dict:
        """Convert to Anthropic API tool format."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters or {"type": "object", "properties": {}},
        }

    async def execute(self, **kwargs) -> Any:
        """Execute the tool with given parameters."""
        if self.async_function:
            return await self.async_function(**kwargs)
        elif self.function:
            return self.function(**kwargs)
        else:
            raise ValueError(f"No function defined for tool {self.name}")


@dataclass
class AgentConfig:
    """Configuration for the agent harness.

    Attributes:
        model: Model to use (default: claude-sonnet-4-20250514)
        max_tokens: Maximum tokens per response
        max_turns: Maximum conversation turns
        temperature: Sampling temperature
        system_prompt: System prompt for the agent
        timeout: Timeout for the entire execution
    """
    model: str = "claude-sonnet-4-20250514"
    max_tokens: int = 4096
    max_turns: int = 20
    temperature: float = 0.0
    system_prompt: str | None = None
    timeout: int = 300


class AgentHarness:
    """Harness for executing AI agents with tool use.

    The harness wraps an agent function or uses the Anthropic API directly
    to run agents, capturing all interactions in a transcript.

    Example:
        ```python
        # Using custom agent function
        harness = AgentHarness(
            agent_fn=my_agent_function,
            tools=[read_file_tool, write_file_tool]
        )
        transcript, outcome = await harness.run({"task": "Fix the bug"})

        # Using Anthropic API directly
        harness = AgentHarness(
            tools=[read_file_tool, write_file_tool],
            config=AgentConfig(model="claude-sonnet-4-20250514")
        )
        transcript, outcome = await harness.run({"task": "Fix the bug"})
        ```
    """

    def __init__(
        self,
        agent_fn: Callable[..., Any] | None = None,
        tools: list[Tool] | None = None,
        config: AgentConfig | None = None,
    ):
        """Initialize the agent harness.

        Args:
            agent_fn: Custom agent function. If None, uses Anthropic API.
            tools: List of tools available to the agent
            config: Agent configuration
        """
        self.agent_fn = agent_fn
        self.tools = {t.name: t for t in (tools or [])}
        self.config = config or AgentConfig()
        self._client = None

    @property
    def client(self):
        """Lazy-load Anthropic client."""
        if self._client is None:
            try:
                from anthropic import Anthropic
                self._client = Anthropic()
            except ImportError:
                raise ImportError("anthropic package required for AgentHarness")
        return self._client

    async def run(
        self,
        input_data: dict[str, Any],
        task_id: str | None = None,
        trial_number: int | None = None,
    ) -> tuple[Transcript, Outcome]:
        """Run the agent on the given input.

        Args:
            input_data: Input data for the agent
            task_id: Optional task ID for transcript
            trial_number: Optional trial number for transcript

        Returns:
            Tuple of (transcript, outcome)
        """
        transcript = Transcript(
            task_id=task_id,
            trial_number=trial_number,
            start_time=datetime.now(),
        )

        # Record input
        transcript.add_input(input_data)

        try:
            if self.agent_fn:
                # Use custom agent function
                outcome = await self._run_custom_agent(input_data, transcript)
            else:
                # Use Anthropic API
                outcome = await self._run_anthropic_agent(input_data, transcript)

        except asyncio.TimeoutError:
            transcript.add_error(f"Agent timed out after {self.config.timeout}s")
            outcome = Outcome.failed(f"Timeout after {self.config.timeout}s")

        except Exception as e:
            error_msg = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
            transcript.add_error(error_msg)
            outcome = Outcome.failed(str(e))

        transcript.end_time = datetime.now()
        return transcript, outcome

    async def _run_custom_agent(
        self,
        input_data: dict[str, Any],
        transcript: Transcript
    ) -> Outcome:
        """Run a custom agent function."""
        # Create tool executor for the agent
        async def execute_tool(name: str, **params) -> Any:
            tool = self.tools.get(name)
            if not tool:
                raise ValueError(f"Unknown tool: {name}")

            call_id = f"call_{len(transcript.get_tool_calls())}"
            transcript.add_tool_call(ToolCall(name=name, parameters=params, call_id=call_id))

            start = datetime.now()
            try:
                result = await tool.execute(**params)
                duration = int((datetime.now() - start).total_seconds() * 1000)
                transcript.add_tool_result(ToolResult(
                    call_id=call_id,
                    result=result,
                    duration_ms=duration
                ))
                return result
            except Exception as e:
                duration = int((datetime.now() - start).total_seconds() * 1000)
                transcript.add_tool_result(ToolResult(
                    call_id=call_id,
                    result=None,
                    error=str(e),
                    duration_ms=duration
                ))
                raise

        # Run the agent
        if asyncio.iscoroutinefunction(self.agent_fn):
            result = await asyncio.wait_for(
                self.agent_fn(input_data, execute_tool, transcript),
                timeout=self.config.timeout
            )
        else:
            result = await asyncio.wait_for(
                asyncio.to_thread(self.agent_fn, input_data, execute_tool, transcript),
                timeout=self.config.timeout
            )

        # Convert result to outcome
        if isinstance(result, Outcome):
            return result
        elif isinstance(result, dict):
            return Outcome.succeeded(state=result)
        else:
            return Outcome.succeeded(state={"result": result})

    async def _run_anthropic_agent(
        self,
        input_data: dict[str, Any],
        transcript: Transcript
    ) -> Outcome:
        """Run agent using Anthropic API with tool use loop."""
        messages = []

        # Build initial user message
        if isinstance(input_data, str):
            user_content = input_data
        elif "prompt" in input_data:
            user_content = input_data["prompt"]
        elif "task" in input_data:
            user_content = input_data["task"]
        else:
            user_content = str(input_data)

        messages.append({"role": "user", "content": user_content})

        # Build tools list
        api_tools = [t.to_anthropic_tool() for t in self.tools.values()]

        # Agent loop
        for turn in range(self.config.max_turns):
            # Call API
            kwargs = {
                "model": self.config.model,
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
                "messages": messages,
            }

            if self.config.system_prompt:
                kwargs["system"] = self.config.system_prompt

            if api_tools:
                kwargs["tools"] = api_tools

            response = self.client.messages.create(**kwargs)

            # Process response
            assistant_content = []
            tool_calls_to_execute = []

            for block in response.content:
                if block.type == "text":
                    transcript.add_output(block.text)
                    assistant_content.append({"type": "text", "text": block.text})

                elif block.type == "tool_use":
                    tool_call = ToolCall(
                        name=block.name,
                        parameters=block.input,
                        call_id=block.id
                    )
                    transcript.add_tool_call(tool_call)
                    assistant_content.append({
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": block.input
                    })
                    tool_calls_to_execute.append(tool_call)

            messages.append({"role": "assistant", "content": assistant_content})

            # Check if we're done
            if response.stop_reason == "end_turn" and not tool_calls_to_execute:
                break

            # Execute tool calls
            if tool_calls_to_execute:
                tool_results_content = []

                for tool_call in tool_calls_to_execute:
                    tool = self.tools.get(tool_call.name)

                    if not tool:
                        result = ToolResult(
                            call_id=tool_call.call_id,
                            result=None,
                            error=f"Unknown tool: {tool_call.name}"
                        )
                    else:
                        start = datetime.now()
                        try:
                            tool_output = await tool.execute(**tool_call.parameters)
                            duration = int((datetime.now() - start).total_seconds() * 1000)
                            result = ToolResult(
                                call_id=tool_call.call_id,
                                result=tool_output,
                                duration_ms=duration
                            )
                        except Exception as e:
                            duration = int((datetime.now() - start).total_seconds() * 1000)
                            result = ToolResult(
                                call_id=tool_call.call_id,
                                result=None,
                                error=str(e),
                                duration_ms=duration
                            )

                    transcript.add_tool_result(result)

                    tool_results_content.append({
                        "type": "tool_result",
                        "tool_use_id": tool_call.call_id,
                        "content": str(result.result) if result.result else result.error or "No result"
                    })

                messages.append({"role": "user", "content": tool_results_content})

        # Build outcome from final state
        final_output = transcript.get_final_output()
        return Outcome.succeeded(
            state={
                "final_output": final_output,
                "turns": turn + 1,
                "tool_calls": len(transcript.get_tool_calls()),
            }
        )

    def run_sync(
        self,
        input_data: dict[str, Any],
        task_id: str | None = None,
        trial_number: int | None = None,
    ) -> tuple[Transcript, Outcome]:
        """Synchronous version of run."""
        return asyncio.run(self.run(input_data, task_id, trial_number))


class MockAgentHarness(AgentHarness):
    """Mock agent harness for testing.

    Returns predefined responses instead of calling an actual agent.
    """

    def __init__(
        self,
        responses: list[dict[str, Any]] | None = None,
        tools: list[Tool] | None = None,
    ):
        """Initialize mock harness.

        Args:
            responses: List of mock responses to return in order
            tools: List of tools (for recording purposes)
        """
        super().__init__(tools=tools)
        self.responses = responses or []
        self._response_index = 0

    async def run(
        self,
        input_data: dict[str, Any],
        task_id: str | None = None,
        trial_number: int | None = None,
    ) -> tuple[Transcript, Outcome]:
        """Return mock response."""
        transcript = Transcript(
            task_id=task_id,
            trial_number=trial_number,
            start_time=datetime.now(),
        )

        transcript.add_input(input_data)

        if self._response_index < len(self.responses):
            response = self.responses[self._response_index]
            self._response_index += 1
        else:
            response = {"output": "Mock response", "success": True}

        transcript.add_output(response.get("output", ""))

        if response.get("tool_calls"):
            for tc in response["tool_calls"]:
                transcript.add_tool_call(ToolCall(
                    name=tc["name"],
                    parameters=tc.get("parameters", {}),
                    call_id=tc.get("call_id")
                ))
                transcript.add_tool_result(ToolResult(
                    call_id=tc.get("call_id"),
                    result=tc.get("result", "mock result")
                ))

        transcript.end_time = datetime.now()

        if response.get("success", True):
            outcome = Outcome.succeeded(state=response.get("state", {}))
        else:
            outcome = Outcome.failed(response.get("error", "Mock failure"))

        return transcript, outcome
