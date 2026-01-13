"""Task definitions for the evaluation framework."""

from dataclasses import dataclass, field
from typing import Any, Literal

from eval_framework.core.tracked_metrics import TrackedMetricsConfig


@dataclass
class GraderConfig:
    """Configuration for a single grader.

    Attributes:
        type: The type of grader (e.g., 'deterministic_tests', 'llm_rubric', 'static_analysis')
        weight: Weight for this grader in combined scoring (default 1.0)
        required: Whether this grader must pass for the task to pass (default True)
        params: Additional parameters specific to the grader type
    """
    type: str
    weight: float = 1.0
    required: bool = True
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # Handle common parameter names that should be in params
        pass


@dataclass
class EnvironmentConfig:
    """Configuration for task execution environment.

    Attributes:
        isolation: Whether to run each trial in an isolated environment
        timeout: Maximum execution time in seconds
        working_dir: Working directory for the task
        env_vars: Environment variables to set
        setup_commands: Commands to run before task execution
        teardown_commands: Commands to run after task execution
        docker_image: Optional Docker image to use for isolation
    """
    isolation: bool = True
    timeout: int = 300
    working_dir: str | None = None
    env_vars: dict[str, str] = field(default_factory=dict)
    setup_commands: list[str] = field(default_factory=list)
    teardown_commands: list[str] = field(default_factory=list)
    docker_image: str | None = None


@dataclass
class Task:
    """A single evaluation task.

    A task represents an individual test case with defined inputs,
    success criteria (graders), and execution configuration.

    Attributes:
        id: Unique identifier for the task
        description: Human-readable description of what the task tests
        input: Input data/context provided to the agent
        graders: List of grader configurations to evaluate the task
        metadata: Additional metadata (tags, category, difficulty, etc.)
        environment: Execution environment configuration
        tracked_metrics: Configuration for metrics to track during evaluation

    Example YAML representation:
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
          tracked_metrics:
            - type: transcript
              metrics: [n_turns, n_toolcalls, n_total_tokens]
            - type: latency
              metrics: [time_to_first_token, output_tokens_per_sec]
          environment:
            isolation: true
            timeout: 300
    """
    id: str
    description: str
    input: dict[str, Any]
    graders: list[GraderConfig]
    metadata: dict[str, Any] = field(default_factory=dict)
    environment: EnvironmentConfig | None = None
    tracked_metrics: list[TrackedMetricsConfig] = field(default_factory=list)

    def __post_init__(self):
        # Convert dict graders to GraderConfig objects if needed
        converted_graders = []
        for g in self.graders:
            if isinstance(g, dict):
                # Make a copy to avoid modifying the original
                g = g.copy()
                # Extract type and weight/required, rest goes to params
                grader_type = g.pop("type")
                weight = g.pop("weight", 1.0)
                required = g.pop("required", True)
                params = g.pop("params", {})
                # Any remaining keys go to params
                params.update(g)
                converted_graders.append(GraderConfig(
                    type=grader_type,
                    weight=weight,
                    required=required,
                    params=params
                ))
            else:
                converted_graders.append(g)
        self.graders = converted_graders

        # Convert dict environment to EnvironmentConfig if needed
        if isinstance(self.environment, dict):
            self.environment = EnvironmentConfig(**self.environment)

        # Convert dict tracked_metrics to TrackedMetricsConfig if needed
        converted_metrics = []
        for m in self.tracked_metrics:
            if isinstance(m, dict):
                converted_metrics.append(TrackedMetricsConfig(
                    type=m.get("type", ""),
                    metrics=m.get("metrics", [])
                ))
            else:
                converted_metrics.append(m)
        self.tracked_metrics = converted_metrics

    @property
    def tags(self) -> list[str]:
        """Get task tags from metadata."""
        return self.metadata.get("tags", [])

    @property
    def category(self) -> str | None:
        """Get task category from metadata."""
        return self.metadata.get("category")

    @property
    def difficulty(self) -> str | None:
        """Get task difficulty from metadata."""
        return self.metadata.get("difficulty")

    def get_grader_configs(self, grader_type: str) -> list[GraderConfig]:
        """Get all grader configs of a specific type."""
        return [g for g in self.graders if g.type == grader_type]

    def get_required_graders(self) -> list[GraderConfig]:
        """Get all required graders."""
        return [g for g in self.graders if g.required]

    def get_timeout(self) -> int:
        """Get task timeout in seconds."""
        if self.environment:
            return self.environment.timeout
        return 300  # Default timeout
