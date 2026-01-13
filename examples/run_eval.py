#!/usr/bin/env python3
"""
Example script demonstrating how to run evaluations using the framework.

This script shows:
1. Loading tasks from YAML files
2. Setting up an agent with tools
3. Running evaluations with multiple trials
4. Computing and displaying metrics
5. Saving results

Usage:
    python run_eval.py
    python run_eval.py --tasks tasks/simple_task.yaml
    python run_eval.py --trials 5 --concurrent 3
"""

import argparse
import asyncio
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from eval_framework.config.loader import load_task, load_task_suite
from eval_framework.harness.agent_harness import AgentHarness, Tool, AgentConfig, MockAgentHarness
from eval_framework.harness.eval_harness import EvalHarness, EvalResults
from eval_framework.core.transcript import Transcript
from eval_framework.core.outcome import Outcome


# Example tools for the agent
def read_file(path: str) -> str:
    """Read contents of a file."""
    try:
        with open(path, "r") as f:
            return f.read()
    except FileNotFoundError:
        return f"Error: File not found: {path}"
    except Exception as e:
        return f"Error reading file: {e}"


def write_file(path: str, content: str) -> str:
    """Write content to a file."""
    try:
        with open(path, "w") as f:
            f.write(content)
        return f"Successfully wrote to {path}"
    except Exception as e:
        return f"Error writing file: {e}"


def edit_file(path: str, old_content: str, new_content: str) -> str:
    """Edit a file by replacing content."""
    try:
        with open(path, "r") as f:
            content = f.read()

        if old_content not in content:
            return f"Error: Content to replace not found in {path}"

        new_file_content = content.replace(old_content, new_content)

        with open(path, "w") as f:
            f.write(new_file_content)

        return f"Successfully edited {path}"
    except Exception as e:
        return f"Error editing file: {e}"


def run_command(command: str, cwd: str = ".") -> str:
    """Run a shell command."""
    import subprocess

    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=60
        )
        return f"Exit code: {result.returncode}\nStdout: {result.stdout}\nStderr: {result.stderr}"
    except subprocess.TimeoutExpired:
        return "Error: Command timed out"
    except Exception as e:
        return f"Error running command: {e}"


# Define available tools
TOOLS = [
    Tool(
        name="read_file",
        description="Read the contents of a file at the given path",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to read"}
            },
            "required": ["path"]
        },
        function=read_file
    ),
    Tool(
        name="write_file",
        description="Write content to a file at the given path",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to write"},
                "content": {"type": "string", "description": "Content to write to the file"}
            },
            "required": ["path", "content"]
        },
        function=write_file
    ),
    Tool(
        name="edit_file",
        description="Edit a file by replacing specific content",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to edit"},
                "old_content": {"type": "string", "description": "Content to replace"},
                "new_content": {"type": "string", "description": "New content"}
            },
            "required": ["path", "old_content", "new_content"]
        },
        function=edit_file
    ),
    Tool(
        name="run_command",
        description="Run a shell command",
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Command to run"},
                "cwd": {"type": "string", "description": "Working directory", "default": "."}
            },
            "required": ["command"]
        },
        function=run_command
    ),
]


async def run_demo_evaluation():
    """Run a demonstration evaluation with mock responses."""
    print("=" * 60)
    print("DEMO EVALUATION (using mock agent)")
    print("=" * 60)

    # Load example task
    task_path = Path(__file__).parent / "tasks" / "simple_task.yaml"

    if task_path.exists():
        tasks = [load_task(task_path)]
        print(f"\nLoaded task: {tasks[0].id}")
    else:
        # Create a simple task inline
        from eval_framework.core.task import Task, GraderConfig

        tasks = [
            Task(
                id="demo-task_1",
                description="Demo task for testing the framework",
                input={"prompt": "Say hello!"},
                graders=[
                    GraderConfig(
                        type="string_match",
                        params={"pattern": "hello", "mode": "contains", "case_sensitive": False}
                    )
                ]
            )
        ]
        print(f"\nCreated demo task: {tasks[0].id}")

    # Create mock agent with predefined responses
    mock_responses = [
        {"output": "Hello! How can I help you today?", "success": True},
        {"output": "Hi there! Nice to meet you!", "success": True},
        {"output": "Greetings! What would you like to discuss?", "success": True},
    ]

    agent = MockAgentHarness(responses=mock_responses, tools=TOOLS)

    # Create eval harness
    harness = EvalHarness(tasks, agent)

    # Run evaluation
    print("\nRunning evaluation with 3 trials per task...")
    results = await harness.run_evaluation(trials_per_task=3, max_concurrent=2)

    # Display results
    print("\n" + results.summary())

    # Save results
    output_path = Path(__file__).parent / "demo_results.json"
    results.save(str(output_path))
    print(f"\nResults saved to: {output_path}")

    return results


async def run_full_evaluation(
    task_path: str | None = None,
    trials: int = 3,
    concurrent: int = 5,
    model: str = "claude-sonnet-4-20250514"
):
    """Run a full evaluation with the Anthropic API."""
    print("=" * 60)
    print("FULL EVALUATION (using Anthropic API)")
    print("=" * 60)

    # Load tasks
    if task_path:
        path = Path(task_path)
        if path.is_dir():
            tasks = load_task_suite(path)
        else:
            tasks = [load_task(path)]
    else:
        task_dir = Path(__file__).parent / "tasks"
        if task_dir.exists():
            tasks = load_task_suite(task_dir)
        else:
            print("No tasks found. Please specify a task path.")
            return None

    print(f"\nLoaded {len(tasks)} task(s)")
    for task in tasks:
        print(f"  - {task.id}: {task.description[:50]}...")

    # Create agent with Anthropic API
    config = AgentConfig(
        model=model,
        max_tokens=4096,
        temperature=0.0,
        system_prompt="You are a helpful AI assistant that can read and modify files.",
        timeout=300
    )

    agent = AgentHarness(tools=TOOLS, config=config)

    # Create eval harness
    harness = EvalHarness(tasks, agent)

    # Run evaluation
    print(f"\nRunning evaluation with {trials} trial(s) per task...")
    results = await harness.run_evaluation(
        trials_per_task=trials,
        max_concurrent=concurrent
    )

    # Display results
    print("\n" + results.summary())

    # Save results
    output_path = Path(__file__).parent / "eval_results.json"
    results.save(str(output_path))
    print(f"\nResults saved to: {output_path}")

    return results


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run AI agent evaluations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_eval.py                     # Run demo with mock agent
  python run_eval.py --full              # Run with Anthropic API
  python run_eval.py --tasks tasks/      # Load all tasks from directory
  python run_eval.py --trials 5          # Run 5 trials per task
        """
    )

    parser.add_argument(
        "--full",
        action="store_true",
        help="Run full evaluation with Anthropic API (requires ANTHROPIC_API_KEY)"
    )
    parser.add_argument(
        "--tasks",
        type=str,
        help="Path to task file or directory"
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=3,
        help="Number of trials per task (default: 3)"
    )
    parser.add_argument(
        "--concurrent",
        type=int,
        default=5,
        help="Maximum concurrent trials (default: 5)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="claude-sonnet-4-20250514",
        help="Model to use (default: claude-sonnet-4-20250514)"
    )

    args = parser.parse_args()

    if args.full:
        # Run full evaluation with Anthropic API
        asyncio.run(run_full_evaluation(
            task_path=args.tasks,
            trials=args.trials,
            concurrent=args.concurrent,
            model=args.model
        ))
    else:
        # Run demo evaluation with mock agent
        asyncio.run(run_demo_evaluation())


if __name__ == "__main__":
    main()
