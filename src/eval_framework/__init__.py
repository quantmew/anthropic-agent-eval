"""
AI Agent Evaluation Framework

A comprehensive framework for evaluating AI agents based on Anthropic's
"Demystifying Evals for AI Agents" design principles.

Key components:
- Tasks: Individual test cases with inputs and success criteria
- Trials: Multiple attempts per task to handle model variability
- Graders: Deterministic, LLM-based, and human evaluation methods
- Transcripts: Complete records of agent interactions
- Metrics: pass@k and pass^k scoring
- Evaluation Harness: Infrastructure to run evals end-to-end
"""

from eval_framework.core.task import Task, GraderConfig, EnvironmentConfig
from eval_framework.core.trial import Trial
from eval_framework.core.transcript import Transcript, TranscriptEntry
from eval_framework.core.outcome import Outcome
from eval_framework.core.metrics import pass_at_k, pass_power_k, weighted_score
from eval_framework.graders.base import BaseGrader, GraderResult
from eval_framework.harness.eval_harness import EvalHarness, EvalResults
from eval_framework.harness.agent_harness import AgentHarness
from eval_framework.config.loader import load_task, load_task_suite

__version__ = "0.1.0"

__all__ = [
    # Core
    "Task",
    "GraderConfig",
    "EnvironmentConfig",
    "Trial",
    "Transcript",
    "TranscriptEntry",
    "Outcome",
    # Metrics
    "pass_at_k",
    "pass_power_k",
    "weighted_score",
    # Graders
    "BaseGrader",
    "GraderResult",
    # Harness
    "EvalHarness",
    "EvalResults",
    "AgentHarness",
    # Config
    "load_task",
    "load_task_suite",
]
