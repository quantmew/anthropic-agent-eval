"""Configuration and task loading utilities.

Handles loading tasks and evaluation configurations from YAML files.
"""

import os
from pathlib import Path
from typing import Any
import yaml

from eval_framework.core.task import Task, GraderConfig, EnvironmentConfig


def load_task(path: str | Path) -> Task:
    """Load a task from a YAML file.

    Args:
        path: Path to the YAML file

    Returns:
        Task object

    Raises:
        FileNotFoundError: If the file doesn't exist
        yaml.YAMLError: If the YAML is invalid
        ValueError: If the task configuration is invalid

    Example YAML format:
        ```yaml
        task:
          id: "fix-auth-bypass_1"
          description: "Fix authentication bypass vulnerability"
          input:
            repo_path: "/tmp/test-repo"
            issue: "Empty password accepted"
          graders:
            - type: deterministic_tests
              params:
                required: [test_empty_pw_rejected.py]
            - type: llm_rubric
              params:
                rubric: prompts/code_quality.md
          environment:
            isolation: true
            timeout: 300
          metadata:
            category: security
            difficulty: medium
        ```
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Task file not found: {path}")

    with open(path, "r") as f:
        data = yaml.safe_load(f)

    # Handle both nested and flat formats
    if "task" in data:
        task_data = data["task"]
    else:
        task_data = data

    # Validate required fields
    errors = validate_task_yaml(task_data)
    if errors:
        raise ValueError(f"Invalid task configuration: {'; '.join(errors)}")

    # Process graders
    graders = []
    for g in task_data.get("graders", []):
        if isinstance(g, dict):
            grader_type = g.get("type")
            weight = g.get("weight", 1.0)
            required = g.get("required", True)
            params = g.get("params", {})

            # Some YAML formats put params at top level
            for key in list(g.keys()):
                if key not in ["type", "weight", "required", "params"]:
                    params[key] = g[key]

            graders.append(GraderConfig(
                type=grader_type,
                weight=weight,
                required=required,
                params=params
            ))
        else:
            raise ValueError(f"Invalid grader configuration: {g}")

    # Process environment
    env_data = task_data.get("environment")
    environment = None
    if env_data:
        environment = EnvironmentConfig(
            isolation=env_data.get("isolation", True),
            timeout=env_data.get("timeout", 300),
            working_dir=env_data.get("working_dir"),
            env_vars=env_data.get("env_vars", {}),
            setup_commands=env_data.get("setup_commands", []),
            teardown_commands=env_data.get("teardown_commands", []),
            docker_image=env_data.get("docker_image"),
        )

    return Task(
        id=task_data["id"],
        description=task_data.get("description", ""),
        input=task_data.get("input", {}),
        graders=graders,
        metadata=task_data.get("metadata", {}),
        environment=environment,
    )


def load_task_suite(directory: str | Path) -> list[Task]:
    """Load all tasks from a directory.

    Args:
        directory: Path to directory containing task YAML files

    Returns:
        List of Task objects

    Raises:
        FileNotFoundError: If the directory doesn't exist
    """
    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(f"Task directory not found: {directory}")

    if not directory.is_dir():
        raise ValueError(f"Path is not a directory: {directory}")

    tasks = []
    errors = []

    # Find all YAML files
    yaml_files = list(directory.glob("*.yaml")) + list(directory.glob("*.yml"))

    for yaml_file in sorted(yaml_files):
        try:
            task = load_task(yaml_file)
            tasks.append(task)
        except Exception as e:
            errors.append(f"{yaml_file.name}: {e}")

    if errors and not tasks:
        raise ValueError(f"Failed to load any tasks:\n" + "\n".join(errors))

    return tasks


def load_eval_config(path: str | Path) -> dict[str, Any]:
    """Load evaluation configuration from a YAML file.

    Args:
        path: Path to the configuration file

    Returns:
        Configuration dictionary

    Example YAML format:
        ```yaml
        evaluation:
          trials_per_task: 3
          max_concurrent: 5
          k_values: [1, 3, 5]

          agent:
            model: claude-sonnet-4-20250514
            max_tokens: 4096
            temperature: 0.0
            system_prompt: |
              You are a helpful AI assistant.

          grader_defaults:
            llm_rubric:
              model: claude-sonnet-4-20250514
              pass_threshold: 0.7

          output:
            results_path: results/
            save_transcripts: true
        ```
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r") as f:
        data = yaml.safe_load(f)

    # Handle nested format
    if "evaluation" in data:
        return data["evaluation"]

    return data


def save_task(task: Task, path: str | Path) -> None:
    """Save a task to a YAML file.

    Args:
        task: Task to save
        path: Output path
    """
    path = Path(path)

    # Convert task to dictionary
    task_data = {
        "task": {
            "id": task.id,
            "description": task.description,
            "input": task.input,
            "graders": [
                {
                    "type": g.type,
                    "weight": g.weight,
                    "required": g.required,
                    "params": g.params,
                }
                for g in task.graders
            ],
            "metadata": task.metadata,
        }
    }

    if task.environment:
        task_data["task"]["environment"] = {
            "isolation": task.environment.isolation,
            "timeout": task.environment.timeout,
            "working_dir": task.environment.working_dir,
            "env_vars": task.environment.env_vars,
            "setup_commands": task.environment.setup_commands,
            "teardown_commands": task.environment.teardown_commands,
            "docker_image": task.environment.docker_image,
        }

    # Write YAML
    with open(path, "w") as f:
        yaml.dump(task_data, f, default_flow_style=False, sort_keys=False)


def validate_task_yaml(data: dict) -> list[str]:
    """Validate task YAML data.

    Args:
        data: Task data dictionary

    Returns:
        List of validation error messages (empty if valid)
    """
    errors = []

    # Required fields
    if not data.get("id"):
        errors.append("Missing required field: id")

    # Validate graders
    graders = data.get("graders", [])
    if not graders:
        errors.append("At least one grader is required")

    for i, g in enumerate(graders):
        if not isinstance(g, dict):
            errors.append(f"Grader {i}: must be a dictionary")
            continue

        if not g.get("type"):
            errors.append(f"Grader {i}: missing required field 'type'")

        # Validate weight
        weight = g.get("weight")
        if weight is not None:
            if not isinstance(weight, (int, float)) or weight < 0:
                errors.append(f"Grader {i}: weight must be a non-negative number")

    # Validate environment
    env = data.get("environment")
    if env:
        timeout = env.get("timeout")
        if timeout is not None and (not isinstance(timeout, int) or timeout <= 0):
            errors.append("environment.timeout must be a positive integer")

    return errors


def create_task_template(
    task_id: str,
    description: str = "",
    grader_types: list[str] | None = None
) -> dict:
    """Create a task configuration template.

    Args:
        task_id: Task ID
        description: Task description
        grader_types: List of grader types to include

    Returns:
        Task configuration dictionary
    """
    if grader_types is None:
        grader_types = ["deterministic_tests"]

    graders = []
    for gtype in grader_types:
        grader = {"type": gtype, "params": {}}

        # Add common params based on type
        if gtype == "deterministic_tests":
            grader["params"]["test_files"] = ["test_example.py"]
        elif gtype == "llm_rubric":
            grader["params"]["rubric"] = "path/to/rubric.md"
            grader["params"]["pass_threshold"] = 0.7
        elif gtype == "static_analysis":
            grader["params"]["commands"] = ["ruff check .", "mypy ."]
        elif gtype == "state_check":
            grader["params"]["expect"] = {"key": "expected_value"}
        elif gtype == "tool_calls":
            grader["params"]["required"] = [{"tool": "tool_name"}]

        graders.append(grader)

    return {
        "task": {
            "id": task_id,
            "description": description,
            "input": {
                "prompt": "Task prompt here",
            },
            "graders": graders,
            "metadata": {
                "category": "general",
                "difficulty": "medium",
                "tags": [],
            },
            "environment": {
                "isolation": True,
                "timeout": 300,
            },
        }
    }
