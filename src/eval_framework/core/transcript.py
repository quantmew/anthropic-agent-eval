"""Transcript recording for agent interactions."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal
import json


EntryType = Literal["input", "output", "tool_call", "tool_result", "reasoning", "error", "system"]


@dataclass
class TranscriptEntry:
    """A single entry in the transcript.

    Attributes:
        timestamp: When this entry was recorded
        type: The type of entry (input, output, tool_call, tool_result, reasoning, error, system)
        content: The content of the entry (can be any JSON-serializable data)
        metadata: Additional metadata for the entry
    """
    timestamp: datetime
    type: EntryType
    content: Any
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert entry to dictionary for serialization."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "type": self.type,
            "content": self.content,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TranscriptEntry":
        """Create entry from dictionary."""
        return cls(
            timestamp=datetime.fromisoformat(data["timestamp"]),
            type=data["type"],
            content=data["content"],
            metadata=data.get("metadata", {}),
        )


@dataclass
class ToolCall:
    """Represents a tool/function call made by the agent.

    Attributes:
        name: Name of the tool being called
        parameters: Parameters passed to the tool
        call_id: Unique identifier for this call (for matching results)
    """
    name: str
    parameters: dict[str, Any]
    call_id: str | None = None


@dataclass
class ToolResult:
    """Represents the result of a tool call.

    Attributes:
        call_id: Identifier of the corresponding tool call
        result: The result returned by the tool
        error: Error message if the tool call failed
        duration_ms: How long the tool call took in milliseconds
    """
    call_id: str | None
    result: Any
    error: str | None = None
    duration_ms: int | None = None


@dataclass
class Transcript:
    """Complete record of an agent's interaction during a task.

    The transcript captures all inputs, outputs, tool calls, reasoning,
    and other events during task execution. This provides full visibility
    for debugging and evaluation.

    Attributes:
        entries: List of transcript entries in chronological order
        task_id: The task this transcript belongs to
        trial_number: Which trial attempt this is
        start_time: When the task execution started
        end_time: When the task execution ended
    """
    entries: list[TranscriptEntry] = field(default_factory=list)
    task_id: str | None = None
    trial_number: int | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None

    def add_entry(
        self,
        entry_type: EntryType,
        content: Any,
        metadata: dict[str, Any] | None = None
    ) -> TranscriptEntry:
        """Add a new entry to the transcript.

        Args:
            entry_type: Type of the entry
            content: Content of the entry
            metadata: Optional metadata

        Returns:
            The created TranscriptEntry
        """
        entry = TranscriptEntry(
            timestamp=datetime.now(),
            type=entry_type,
            content=content,
            metadata=metadata or {},
        )
        self.entries.append(entry)
        return entry

    def add_input(self, content: Any, **metadata) -> TranscriptEntry:
        """Add an input entry."""
        return self.add_entry("input", content, metadata)

    def add_output(self, content: Any, **metadata) -> TranscriptEntry:
        """Add an output entry."""
        return self.add_entry("output", content, metadata)

    def add_tool_call(self, tool_call: ToolCall, **metadata) -> TranscriptEntry:
        """Add a tool call entry."""
        content = {
            "name": tool_call.name,
            "parameters": tool_call.parameters,
            "call_id": tool_call.call_id,
        }
        return self.add_entry("tool_call", content, metadata)

    def add_tool_result(self, tool_result: ToolResult, **metadata) -> TranscriptEntry:
        """Add a tool result entry."""
        content = {
            "call_id": tool_result.call_id,
            "result": tool_result.result,
            "error": tool_result.error,
            "duration_ms": tool_result.duration_ms,
        }
        return self.add_entry("tool_result", content, metadata)

    def add_reasoning(self, content: str, **metadata) -> TranscriptEntry:
        """Add a reasoning/thinking entry."""
        return self.add_entry("reasoning", content, metadata)

    def add_error(self, error: str, **metadata) -> TranscriptEntry:
        """Add an error entry."""
        return self.add_entry("error", error, metadata)

    def add_system(self, message: str, **metadata) -> TranscriptEntry:
        """Add a system message entry."""
        return self.add_entry("system", message, metadata)

    def get_entries_by_type(self, entry_type: EntryType) -> list[TranscriptEntry]:
        """Get all entries of a specific type."""
        return [e for e in self.entries if e.type == entry_type]

    def get_tool_calls(self) -> list[dict]:
        """Get all tool calls from the transcript."""
        tool_call_entries = self.get_entries_by_type("tool_call")
        return [e.content for e in tool_call_entries]

    def get_tool_results(self) -> list[dict]:
        """Get all tool results from the transcript."""
        tool_result_entries = self.get_entries_by_type("tool_result")
        return [e.content for e in tool_result_entries]

    def get_outputs(self) -> list[Any]:
        """Get all output content from the transcript."""
        output_entries = self.get_entries_by_type("output")
        return [e.content for e in output_entries]

    def get_final_output(self) -> Any | None:
        """Get the last output from the transcript."""
        outputs = self.get_outputs()
        return outputs[-1] if outputs else None

    def get_errors(self) -> list[str]:
        """Get all error messages from the transcript."""
        error_entries = self.get_entries_by_type("error")
        return [e.content for e in error_entries]

    def has_errors(self) -> bool:
        """Check if the transcript contains any errors."""
        return len(self.get_entries_by_type("error")) > 0

    @property
    def duration_seconds(self) -> float | None:
        """Get the duration of the task execution in seconds."""
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return None

    def to_dict(self) -> dict:
        """Convert transcript to dictionary for serialization."""
        return {
            "task_id": self.task_id,
            "trial_number": self.trial_number,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "entries": [e.to_dict() for e in self.entries],
        }

    def to_json(self, indent: int = 2) -> str:
        """Convert transcript to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=str)

    @classmethod
    def from_dict(cls, data: dict) -> "Transcript":
        """Create transcript from dictionary."""
        entries = [TranscriptEntry.from_dict(e) for e in data.get("entries", [])]
        return cls(
            entries=entries,
            task_id=data.get("task_id"),
            trial_number=data.get("trial_number"),
            start_time=datetime.fromisoformat(data["start_time"]) if data.get("start_time") else None,
            end_time=datetime.fromisoformat(data["end_time"]) if data.get("end_time") else None,
        )

    def format_for_display(self) -> str:
        """Format transcript for human-readable display."""
        lines = []
        lines.append(f"=== Transcript for Task: {self.task_id} (Trial {self.trial_number}) ===")
        if self.start_time:
            lines.append(f"Started: {self.start_time.isoformat()}")
        if self.end_time:
            lines.append(f"Ended: {self.end_time.isoformat()}")
        if self.duration_seconds:
            lines.append(f"Duration: {self.duration_seconds:.2f}s")
        lines.append("")

        for entry in self.entries:
            timestamp = entry.timestamp.strftime("%H:%M:%S.%f")[:-3]
            type_label = entry.type.upper().ljust(12)

            if entry.type == "tool_call":
                content_str = f"{entry.content['name']}({json.dumps(entry.content['parameters'])})"
            elif entry.type == "tool_result":
                result = entry.content.get("result", "")
                if len(str(result)) > 100:
                    result = str(result)[:100] + "..."
                content_str = f"[{entry.content.get('call_id', 'N/A')}] -> {result}"
            elif isinstance(entry.content, str):
                content_str = entry.content[:200] + "..." if len(entry.content) > 200 else entry.content
            else:
                content_str = json.dumps(entry.content, default=str)[:200]

            lines.append(f"[{timestamp}] {type_label} {content_str}")

        return "\n".join(lines)
