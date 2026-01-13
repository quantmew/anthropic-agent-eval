"""Evaluation harness for running complete evaluations.

The eval harness orchestrates running multiple tasks and trials,
managing concurrency, isolation, and result aggregation.
"""

from dataclasses import dataclass, field
from typing import Any, Sequence
from datetime import datetime
import asyncio
import json

from eval_framework.core.task import Task
from eval_framework.core.trial import Trial
from eval_framework.core.transcript import Transcript
from eval_framework.core.outcome import Outcome
from eval_framework.core.metrics import (
    aggregate_task_metrics,
    aggregate_eval_metrics,
    pass_at_k,
    pass_power_k,
)
from eval_framework.core.tracked_metrics import (
    collect_metrics,
    CollectedMetrics,
)
from eval_framework.graders.base import GraderRegistry, GraderResult
from eval_framework.harness.agent_harness import AgentHarness


@dataclass
class EvalResults:
    """Results from an evaluation run.

    Attributes:
        task_trials: Dictionary of task_id -> list of trials
        metrics: Computed metrics
        start_time: When evaluation started
        end_time: When evaluation ended
        config: Evaluation configuration used
    """
    task_trials: dict[str, list[Trial]] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    start_time: datetime | None = None
    end_time: datetime | None = None
    config: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tasks(self) -> int:
        """Total number of tasks evaluated."""
        return len(self.task_trials)

    @property
    def total_trials(self) -> int:
        """Total number of trials run."""
        return sum(len(trials) for trials in self.task_trials.values())

    @property
    def passed_trials(self) -> int:
        """Number of trials that passed."""
        return sum(
            sum(1 for t in trials if t.passed)
            for trials in self.task_trials.values()
        )

    @property
    def duration_seconds(self) -> float | None:
        """Duration of evaluation in seconds."""
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return None

    def get_task_metrics(self, task_id: str) -> dict:
        """Get metrics for a specific task."""
        trials = self.task_trials.get(task_id, [])
        return aggregate_task_metrics(trials)

    def get_failed_tasks(self) -> list[str]:
        """Get list of task IDs where no trials passed."""
        failed = []
        for task_id, trials in self.task_trials.items():
            if not any(t.passed for t in trials):
                failed.append(task_id)
        return failed

    def to_dict(self) -> dict:
        """Convert results to dictionary."""
        return {
            "task_trials": {
                task_id: [t.to_dict() for t in trials]
                for task_id, trials in self.task_trials.items()
            },
            "metrics": self.metrics,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "config": self.config,
            "summary": {
                "total_tasks": self.total_tasks,
                "total_trials": self.total_trials,
                "passed_trials": self.passed_trials,
                "duration_seconds": self.duration_seconds,
            }
        }

    def to_json(self, indent: int = 2) -> str:
        """Convert results to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def save(self, path: str) -> None:
        """Save results to file."""
        with open(path, "w") as f:
            f.write(self.to_json())

    @classmethod
    def load(cls, path: str) -> "EvalResults":
        """Load results from file."""
        with open(path, "r") as f:
            data = json.load(f)

        results = cls(
            metrics=data.get("metrics", {}),
            start_time=datetime.fromisoformat(data["start_time"]) if data.get("start_time") else None,
            end_time=datetime.fromisoformat(data["end_time"]) if data.get("end_time") else None,
            config=data.get("config", {}),
        )

        for task_id, trials_data in data.get("task_trials", {}).items():
            results.task_trials[task_id] = [Trial.from_dict(t) for t in trials_data]

        return results

    def summary(self) -> str:
        """Get a summary string of the results."""
        lines = [
            "=" * 60,
            "EVALUATION RESULTS",
            "=" * 60,
            f"Tasks: {self.total_tasks}",
            f"Trials: {self.total_trials} ({self.passed_trials} passed)",
            f"Duration: {self.duration_seconds:.1f}s" if self.duration_seconds else "",
            "",
            "Metrics:",
        ]

        for key, value in self.metrics.items():
            if isinstance(value, float):
                lines.append(f"  {key}: {value:.2%}")
            else:
                lines.append(f"  {key}: {value}")

        failed = self.get_failed_tasks()
        if failed:
            lines.append("")
            lines.append(f"Failed tasks ({len(failed)}):")
            for task_id in failed[:10]:
                lines.append(f"  - {task_id}")
            if len(failed) > 10:
                lines.append(f"  ... and {len(failed) - 10} more")

        return "\n".join(lines)


class EvalHarness:
    """Main evaluation harness for running evaluations.

    The eval harness orchestrates:
    - Running multiple tasks with multiple trials each
    - Managing concurrent execution
    - Environment isolation between trials
    - Grading using configured graders
    - Aggregating results and computing metrics

    Example:
        ```python
        tasks = load_task_suite("tasks/")
        agent = AgentHarness(tools=[...])

        harness = EvalHarness(tasks, agent)
        results = await harness.run_evaluation(trials_per_task=3)

        print(results.summary())
        results.save("results.json")
        ```
    """

    def __init__(
        self,
        tasks: Sequence[Task],
        agent: AgentHarness,
        grader_registry: GraderRegistry | None = None,
    ):
        """Initialize the eval harness.

        Args:
            tasks: List of tasks to evaluate
            agent: Agent harness for running the agent
            grader_registry: Optional custom grader registry
        """
        self.tasks = {t.id: t for t in tasks}
        self.agent = agent
        self.grader_registry = grader_registry or GraderRegistry

    async def run_evaluation(
        self,
        trials_per_task: int = 3,
        max_concurrent: int = 5,
        task_ids: list[str] | None = None,
        k_values: list[int] | None = None,
    ) -> EvalResults:
        """Run the complete evaluation.

        Args:
            trials_per_task: Number of trials to run for each task
            max_concurrent: Maximum concurrent trials
            task_ids: Optional list of specific task IDs to run
            k_values: K values for pass@k and pass^k metrics

        Returns:
            EvalResults with all trials and computed metrics
        """
        if k_values is None:
            k_values = [1, 3, 5]

        results = EvalResults(
            start_time=datetime.now(),
            config={
                "trials_per_task": trials_per_task,
                "max_concurrent": max_concurrent,
                "k_values": k_values,
            }
        )

        # Filter tasks if specific IDs provided
        tasks_to_run = list(self.tasks.values())
        if task_ids:
            tasks_to_run = [t for t in tasks_to_run if t.id in task_ids]

        # Create semaphore for concurrency control
        semaphore = asyncio.Semaphore(max_concurrent)

        # Create all trial coroutines
        trial_coros = []
        for task in tasks_to_run:
            for trial_num in range(1, trials_per_task + 1):
                trial_coros.append(
                    self._run_trial_with_semaphore(
                        semaphore, task, trial_num
                    )
                )

        # Run all trials
        trial_results = await asyncio.gather(*trial_coros, return_exceptions=True)

        # Organize results by task
        for result in trial_results:
            if isinstance(result, Exception):
                # Log error but continue
                print(f"Trial error: {result}")
                continue

            trial = result
            if trial.task_id not in results.task_trials:
                results.task_trials[trial.task_id] = []
            results.task_trials[trial.task_id].append(trial)

        # Compute metrics
        results.end_time = datetime.now()
        results.metrics = self.compute_metrics(results, k_values)

        return results

    async def _run_trial_with_semaphore(
        self,
        semaphore: asyncio.Semaphore,
        task: Task,
        trial_number: int
    ) -> Trial:
        """Run a single trial with semaphore control."""
        async with semaphore:
            return await self._run_trial(task, trial_number)

    async def _run_trial(self, task: Task, trial_number: int) -> Trial:
        """Run a single trial of a task."""
        trial = Trial(
            task_id=task.id,
            trial_number=trial_number,
            transcript=Transcript(),
            outcome=Outcome(),
            start_time=datetime.now(),
        )

        try:
            # Run agent
            transcript, outcome = await self.agent.run(
                input_data=task.input,
                task_id=task.id,
                trial_number=trial_number
            )

            trial.transcript = transcript
            trial.outcome = outcome

            # Run graders
            await self._grade_trial(trial, task)

        except Exception as e:
            trial.transcript.add_error(str(e))
            trial.outcome = Outcome.failed(str(e))

        trial.end_time = datetime.now()

        # Collect tracked metrics if configured
        if task.tracked_metrics:
            try:
                collected = collect_metrics(trial.transcript, task.tracked_metrics)
                # Store in trial metadata
                if trial.metadata is None:
                    trial.metadata = {}
                trial.metadata["tracked_metrics"] = collected.to_dict()
            except Exception as e:
                # Don't fail the trial if metrics collection fails
                if trial.metadata is None:
                    trial.metadata = {}
                trial.metadata["tracked_metrics_error"] = str(e)

        return trial

    async def _grade_trial(self, trial: Trial, task: Task) -> None:
        """Run all graders on a trial."""
        grader_weights = {}
        required_graders = []

        for i, grader_config in enumerate(task.graders):
            grader_id = f"{grader_config.type}_{i}"

            try:
                grader = self.grader_registry.create(
                    grader_config.type,
                    grader_config.params
                )
            except ValueError:
                # Unknown grader type - create a failing result
                trial.grader_results[grader_id] = GraderResult.fail_result(
                    feedback=f"Unknown grader type: {grader_config.type}"
                )
                continue

            # Run grader
            try:
                result = await grader.grade_async(
                    trial.transcript,
                    trial.outcome,
                    task
                )
                result.grader_type = grader_config.type
            except Exception as e:
                result = GraderResult.fail_result(
                    feedback=f"Grader error: {e}",
                    error=str(e)
                )

            trial.grader_results[grader_id] = result
            grader_weights[grader_id] = grader_config.weight

            if grader_config.required:
                required_graders.append(grader_id)

        # Update trial passed/score
        trial.update_passed_and_score(required_graders, grader_weights)

    def compute_metrics(
        self,
        results: EvalResults,
        k_values: list[int] | None = None
    ) -> dict[str, Any]:
        """Compute aggregate metrics for evaluation results.

        Args:
            results: Evaluation results
            k_values: K values for pass@k and pass^k

        Returns:
            Dictionary of metrics
        """
        if k_values is None:
            k_values = [1, 3, 5]

        return aggregate_eval_metrics(results.task_trials, k_values)

    def run_evaluation_sync(
        self,
        trials_per_task: int = 3,
        max_concurrent: int = 5,
        task_ids: list[str] | None = None,
        k_values: list[int] | None = None,
    ) -> EvalResults:
        """Synchronous version of run_evaluation."""
        return asyncio.run(
            self.run_evaluation(trials_per_task, max_concurrent, task_ids, k_values)
        )


class IsolatedEvalHarness(EvalHarness):
    """Evaluation harness with environment isolation.

    Each trial runs in an isolated environment (e.g., temporary directory,
    Docker container) to prevent state leakage between trials.
    """

    def __init__(
        self,
        tasks: Sequence[Task],
        agent: AgentHarness,
        isolation_mode: str = "tempdir",
        grader_registry: GraderRegistry | None = None,
    ):
        """Initialize isolated eval harness.

        Args:
            tasks: List of tasks to evaluate
            agent: Agent harness
            isolation_mode: "tempdir" or "docker"
            grader_registry: Optional custom grader registry
        """
        super().__init__(tasks, agent, grader_registry)
        self.isolation_mode = isolation_mode

    async def _run_trial(self, task: Task, trial_number: int) -> Trial:
        """Run trial with environment isolation."""
        if self.isolation_mode == "tempdir":
            return await self._run_trial_tempdir(task, trial_number)
        elif self.isolation_mode == "docker":
            return await self._run_trial_docker(task, trial_number)
        else:
            return await super()._run_trial(task, trial_number)

    async def _run_trial_tempdir(self, task: Task, trial_number: int) -> Trial:
        """Run trial in isolated temporary directory."""
        import tempfile
        import shutil
        import os

        # Create temp directory
        temp_dir = tempfile.mkdtemp(prefix=f"eval_{task.id}_{trial_number}_")

        try:
            # Copy any source files if specified
            if task.environment and task.environment.working_dir:
                src_dir = task.environment.working_dir
                if os.path.exists(src_dir):
                    shutil.copytree(src_dir, temp_dir, dirs_exist_ok=True)

            # Modify task input to use temp directory
            modified_input = task.input.copy()
            modified_input["working_dir"] = temp_dir

            # Create modified task
            modified_task = Task(
                id=task.id,
                description=task.description,
                input=modified_input,
                graders=task.graders,
                metadata=task.metadata,
                environment=task.environment,
            )

            # Run trial
            trial = await super()._run_trial(modified_task, trial_number)

            # Capture any artifacts
            artifacts = []
            for root, dirs, files in os.walk(temp_dir):
                for file in files:
                    artifacts.append(os.path.join(root, file))
            trial.outcome.artifacts = artifacts[:100]  # Limit to 100

            return trial

        finally:
            # Cleanup
            shutil.rmtree(temp_dir, ignore_errors=True)

    async def _run_trial_docker(self, task: Task, trial_number: int) -> Trial:
        """Run trial in Docker container.

        Requires docker package: pip install docker
        """
        try:
            import docker
        except ImportError:
            raise ImportError(
                "Docker isolation requires the 'docker' package. "
                "Install with: pip install docker"
            )

        client = docker.from_env()

        # Determine Docker image
        image = "python:3.11-slim"  # Default image
        if task.environment and task.environment.docker_image:
            image = task.environment.docker_image

        trial = Trial(
            task_id=task.id,
            trial_number=trial_number,
            transcript=Transcript(),
            outcome=Outcome(),
            start_time=datetime.now(),
        )

        container = None
        temp_dir = None

        try:
            import tempfile
            import os

            # Create temp directory for mounting
            temp_dir = tempfile.mkdtemp(prefix=f"eval_docker_{task.id}_{trial_number}_")

            # Copy source files if specified
            if task.environment and task.environment.working_dir:
                import shutil
                src_dir = task.environment.working_dir
                if os.path.exists(src_dir):
                    shutil.copytree(src_dir, temp_dir, dirs_exist_ok=True)

            # Create container
            container = client.containers.create(
                image=image,
                command="tail -f /dev/null",  # Keep container running
                volumes={
                    temp_dir: {"bind": "/workspace", "mode": "rw"}
                },
                working_dir="/workspace",
                environment=task.environment.env_vars if task.environment else {},
                detach=True,
            )

            # Start container
            container.start()

            # Run setup commands
            if task.environment and task.environment.setup_commands:
                for cmd in task.environment.setup_commands:
                    exit_code, output = container.exec_run(
                        ["sh", "-c", cmd],
                        workdir="/workspace"
                    )
                    if exit_code != 0:
                        trial.transcript.add_error(f"Setup command failed: {cmd}")

            # Modify task input to use container workspace
            modified_input = task.input.copy()
            modified_input["working_dir"] = "/workspace"
            modified_input["container_id"] = container.id

            # Create modified task
            modified_task = Task(
                id=task.id,
                description=task.description,
                input=modified_input,
                graders=task.graders,
                metadata=task.metadata,
                environment=task.environment,
                tracked_metrics=task.tracked_metrics,
            )

            # Run agent (agent needs to handle container execution)
            transcript, outcome = await self.agent.run(
                input_data=modified_task.input,
                task_id=task.id,
                trial_number=trial_number
            )

            trial.transcript = transcript
            trial.outcome = outcome

            # Run teardown commands
            if task.environment and task.environment.teardown_commands:
                for cmd in task.environment.teardown_commands:
                    container.exec_run(
                        ["sh", "-c", cmd],
                        workdir="/workspace"
                    )

            # Collect artifacts from container
            artifacts = []
            try:
                exit_code, output = container.exec_run(
                    ["find", "/workspace", "-type", "f", "-newer", "/workspace"],
                    workdir="/workspace"
                )
                if exit_code == 0 and output:
                    artifacts = output.decode().strip().split("\n")[:100]
            except Exception:
                pass

            trial.outcome.artifacts = artifacts

            # Run graders
            await self._grade_trial(trial, modified_task)

        except Exception as e:
            trial.transcript.add_error(f"Docker execution error: {e}")
            trial.outcome = Outcome.failed(str(e))

        finally:
            # Cleanup container
            if container:
                try:
                    container.stop(timeout=5)
                    container.remove(force=True)
                except Exception:
                    pass

            # Cleanup temp directory
            if temp_dir:
                import shutil
                shutil.rmtree(temp_dir, ignore_errors=True)

        trial.end_time = datetime.now()
        return trial
