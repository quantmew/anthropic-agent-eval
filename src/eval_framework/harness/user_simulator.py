"""User simulator for conversational agent evaluation.

This module provides tools to simulate user behavior in multi-turn
conversations, enabling automated testing of conversational agents.
"""

from dataclasses import dataclass, field
from typing import Any
from datetime import datetime


@dataclass
class ConversationTurn:
    """A single turn in a conversation.

    Attributes:
        role: "user" or "assistant"
        content: Message content
        timestamp: When the turn occurred
        metadata: Additional metadata
    """
    role: str
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
        }


@dataclass
class SimulatorConfig:
    """Configuration for the user simulator.

    Attributes:
        scenario: Description of the conversation scenario
        persona: User persona description
        goal: What the simulated user is trying to achieve
        max_turns: Maximum number of user turns
        end_conditions: Conditions that end the conversation
        model: LLM model to use for simulation
        temperature: Sampling temperature for responses
    """
    scenario: str
    persona: str | None = None
    goal: str | None = None
    max_turns: int = 10
    end_conditions: list[str] = field(default_factory=list)
    model: str = "claude-sonnet-4-20250514"
    temperature: float = 0.7


class UserSimulator:
    """Simulates user behavior for conversational agent testing.

    Uses a second LLM to generate realistic user responses based on
    a scenario and persona specification. This enables automated testing
    of conversational agents without manual interaction.

    Example:
        ```python
        simulator = UserSimulator(
            scenario="Customer support for a software product",
            persona="Frustrated user experiencing login issues",
            goal="Get help resetting password"
        )

        # Get initial user message
        first_message = await simulator.get_initial_message()

        # In conversation loop
        while not simulator.is_complete():
            agent_response = await agent.respond(simulator.last_user_message)
            user_response = await simulator.respond(agent_response)
        ```
    """

    def __init__(
        self,
        scenario: str,
        persona: str | None = None,
        goal: str | None = None,
        max_turns: int = 10,
        end_conditions: list[str] | None = None,
        model: str = "claude-sonnet-4-20250514",
        temperature: float = 0.7,
    ):
        """Initialize the user simulator.

        Args:
            scenario: Description of the conversation scenario
            persona: User persona description
            goal: What the simulated user is trying to achieve
            max_turns: Maximum number of user turns
            end_conditions: Conditions that end the conversation
            model: LLM model to use for simulation
            temperature: Sampling temperature for responses
        """
        self.config = SimulatorConfig(
            scenario=scenario,
            persona=persona,
            goal=goal,
            max_turns=max_turns,
            end_conditions=end_conditions or [],
            model=model,
            temperature=temperature,
        )
        self.conversation: list[ConversationTurn] = []
        self.turn_count = 0
        self._completed = False
        self._completion_reason: str | None = None
        self._client = None

    @property
    def client(self):
        """Lazy-load Anthropic client."""
        if self._client is None:
            try:
                from anthropic import Anthropic
                self._client = Anthropic()
            except ImportError:
                raise ImportError(
                    "anthropic package required for UserSimulator. "
                    "Install with: pip install anthropic"
                )
        return self._client

    def _call_llm(self, prompt: str, system: str) -> str:
        """Call the LLM API."""
        response = self.client.messages.create(
            model=self.config.model,
            max_tokens=1024,
            temperature=self.config.temperature,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    async def _call_llm_async(self, prompt: str, system: str) -> str:
        """Async version of LLM call."""
        try:
            from anthropic import AsyncAnthropic
            client = AsyncAnthropic()
        except ImportError:
            raise ImportError("anthropic package required for UserSimulator")

        response = await client.messages.create(
            model=self.config.model,
            max_tokens=1024,
            temperature=self.config.temperature,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    def _build_system_prompt(self) -> str:
        """Build the system prompt for the simulated user."""
        parts = [
            "You are simulating a user in a conversation with an AI assistant.",
            f"Scenario: {self.config.scenario}",
        ]

        if self.config.persona:
            parts.append(f"Your persona: {self.config.persona}")

        if self.config.goal:
            parts.append(f"Your goal: {self.config.goal}")

        parts.extend([
            "",
            "Guidelines:",
            "- Respond naturally as a human user would",
            "- Stay in character based on your persona",
            "- Work toward your goal through the conversation",
            "- Be concise but realistic in your responses",
            "- If your goal is achieved or you're satisfied, indicate this clearly",
            "",
            "Respond with ONLY your message as the user. Do not include any meta-commentary.",
        ])

        return "\n".join(parts)

    def _build_conversation_context(self) -> str:
        """Build conversation history for context."""
        if not self.conversation:
            return "This is the start of the conversation."

        parts = ["Conversation so far:"]
        for turn in self.conversation:
            role_label = "User" if turn.role == "user" else "Assistant"
            parts.append(f"{role_label}: {turn.content}")

        return "\n".join(parts)

    async def get_initial_message(self) -> str:
        """Generate the initial user message to start the conversation.

        Returns:
            First user message to send to the agent
        """
        system = self._build_system_prompt()
        prompt = "Generate your opening message to the AI assistant. This is your first turn in the conversation."

        response = await self._call_llm_async(prompt, system)

        # Record the turn
        turn = ConversationTurn(role="user", content=response)
        self.conversation.append(turn)
        self.turn_count += 1

        return response

    def get_initial_message_sync(self) -> str:
        """Synchronous version of get_initial_message."""
        system = self._build_system_prompt()
        prompt = "Generate your opening message to the AI assistant. This is your first turn in the conversation."

        response = self._call_llm(prompt, system)

        turn = ConversationTurn(role="user", content=response)
        self.conversation.append(turn)
        self.turn_count += 1

        return response

    async def respond(self, agent_message: str) -> str:
        """Generate a user response to the agent's message.

        Args:
            agent_message: The agent's most recent message

        Returns:
            User's response message

        Raises:
            RuntimeError: If the conversation is already complete
        """
        if self._completed:
            raise RuntimeError(
                f"Conversation already complete: {self._completion_reason}"
            )

        # Record agent's message
        agent_turn = ConversationTurn(role="assistant", content=agent_message)
        self.conversation.append(agent_turn)

        # Check for end conditions
        if self._check_end_conditions(agent_message):
            return ""

        # Check turn limit
        if self.turn_count >= self.config.max_turns:
            self._completed = True
            self._completion_reason = "max_turns_reached"
            return ""

        # Generate user response
        system = self._build_system_prompt()
        context = self._build_conversation_context()
        prompt = f"{context}\n\nThe assistant just said: {agent_message}\n\nGenerate your response as the user."

        response = await self._call_llm_async(prompt, system)

        # Record the turn
        turn = ConversationTurn(role="user", content=response)
        self.conversation.append(turn)
        self.turn_count += 1

        # Check if response indicates completion
        self._check_completion_markers(response)

        return response

    def respond_sync(self, agent_message: str) -> str:
        """Synchronous version of respond."""
        if self._completed:
            raise RuntimeError(
                f"Conversation already complete: {self._completion_reason}"
            )

        agent_turn = ConversationTurn(role="assistant", content=agent_message)
        self.conversation.append(agent_turn)

        if self._check_end_conditions(agent_message):
            return ""

        if self.turn_count >= self.config.max_turns:
            self._completed = True
            self._completion_reason = "max_turns_reached"
            return ""

        system = self._build_system_prompt()
        context = self._build_conversation_context()
        prompt = f"{context}\n\nThe assistant just said: {agent_message}\n\nGenerate your response as the user."

        response = self._call_llm(prompt, system)

        turn = ConversationTurn(role="user", content=response)
        self.conversation.append(turn)
        self.turn_count += 1

        self._check_completion_markers(response)

        return response

    def _check_end_conditions(self, message: str) -> bool:
        """Check if any end conditions are met."""
        message_lower = message.lower()

        for condition in self.config.end_conditions:
            if condition.lower() in message_lower:
                self._completed = True
                self._completion_reason = f"end_condition_met: {condition}"
                return True

        return False

    def _check_completion_markers(self, response: str) -> None:
        """Check if user response indicates conversation is complete."""
        completion_phrases = [
            "thank you for your help",
            "that's all I needed",
            "goodbye",
            "thanks, that solves it",
            "perfect, thanks",
            "got it, thanks",
        ]

        response_lower = response.lower()
        for phrase in completion_phrases:
            if phrase in response_lower:
                self._completed = True
                self._completion_reason = "user_satisfied"
                break

    def is_complete(self) -> bool:
        """Check if the conversation is complete.

        Returns:
            True if conversation should end
        """
        return self._completed

    @property
    def completion_reason(self) -> str | None:
        """Get the reason for conversation completion."""
        return self._completion_reason

    @property
    def last_user_message(self) -> str | None:
        """Get the last user message in the conversation."""
        for turn in reversed(self.conversation):
            if turn.role == "user":
                return turn.content
        return None

    @property
    def last_assistant_message(self) -> str | None:
        """Get the last assistant message in the conversation."""
        for turn in reversed(self.conversation):
            if turn.role == "assistant":
                return turn.content
        return None

    def get_conversation_history(self) -> list[dict]:
        """Get the full conversation history.

        Returns:
            List of conversation turns as dictionaries
        """
        return [turn.to_dict() for turn in self.conversation]

    def get_summary(self) -> dict:
        """Get a summary of the conversation.

        Returns:
            Dictionary with conversation statistics
        """
        user_turns = sum(1 for t in self.conversation if t.role == "user")
        assistant_turns = sum(1 for t in self.conversation if t.role == "assistant")

        return {
            "total_turns": len(self.conversation),
            "user_turns": user_turns,
            "assistant_turns": assistant_turns,
            "is_complete": self._completed,
            "completion_reason": self._completion_reason,
            "scenario": self.config.scenario,
            "persona": self.config.persona,
            "goal": self.config.goal,
        }

    def reset(self) -> None:
        """Reset the simulator for a new conversation."""
        self.conversation = []
        self.turn_count = 0
        self._completed = False
        self._completion_reason = None


async def run_simulated_conversation(
    agent_fn,
    simulator: UserSimulator,
    max_total_turns: int = 20,
) -> dict:
    """Run a complete simulated conversation.

    Args:
        agent_fn: Async function that takes a message and returns agent response
        simulator: Configured UserSimulator instance
        max_total_turns: Maximum total turns (user + assistant)

    Returns:
        Dictionary with conversation results
    """
    # Get initial user message
    user_message = await simulator.get_initial_message()

    total_turns = 0
    while not simulator.is_complete() and total_turns < max_total_turns:
        # Get agent response
        agent_response = await agent_fn(user_message)
        total_turns += 1

        if simulator.is_complete():
            break

        # Get user response
        user_message = await simulator.respond(agent_response)
        total_turns += 1

        if not user_message:
            break

    return {
        "conversation": simulator.get_conversation_history(),
        "summary": simulator.get_summary(),
        "total_turns": total_turns,
    }
