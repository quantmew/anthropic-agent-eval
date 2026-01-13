"""LLM-based (model-based) graders.

These graders use language models to evaluate agent performance:
- Rubric-based scoring
- Natural language assertions
- Pairwise comparisons
- Reference-based evaluation
"""

import json
from typing import Any

from eval_framework.graders.base import BaseGrader, GraderResult, register_grader
from eval_framework.core.transcript import Transcript
from eval_framework.core.outcome import Outcome
from eval_framework.core.task import Task


class LLMGraderBase(BaseGrader):
    """Base class for LLM-based graders.

    Provides common functionality for calling LLM APIs.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self._client = None

    @property
    def client(self):
        """Lazy-load Anthropic client."""
        if self._client is None:
            try:
                from anthropic import Anthropic
                self._client = Anthropic()
            except ImportError:
                raise ImportError("anthropic package required for LLM graders")
        return self._client

    def _call_llm(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0
    ) -> str:
        """Call the LLM API.

        Args:
            prompt: User prompt
            system: Optional system prompt
            max_tokens: Maximum tokens in response
            temperature: Sampling temperature

        Returns:
            LLM response text
        """
        model = self.config.get("model", "claude-sonnet-4-20250514")

        messages = [{"role": "user", "content": prompt}]

        kwargs = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": messages,
        }

        if system:
            kwargs["system"] = system

        response = self.client.messages.create(**kwargs)
        return response.content[0].text

    async def _call_llm_async(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0
    ) -> str:
        """Async version of _call_llm."""
        try:
            from anthropic import AsyncAnthropic
            client = AsyncAnthropic()
        except ImportError:
            raise ImportError("anthropic package required for LLM graders")

        model = self.config.get("model", "claude-sonnet-4-20250514")

        messages = [{"role": "user", "content": prompt}]

        kwargs = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": messages,
        }

        if system:
            kwargs["system"] = system

        response = await client.messages.create(**kwargs)
        return response.content[0].text


@register_grader("llm_rubric")
class RubricGrader(LLMGraderBase):
    """Grader that scores against a rubric using an LLM.

    Config options:
        - rubric: Path to rubric file or inline rubric text
        - dimensions: List of scoring dimensions (optional)
        - model: LLM model to use (default: claude-sonnet-4-20250514)
        - pass_threshold: Minimum score to pass (default: 0.7)
    """

    grader_type = "llm_rubric"

    def grade(
        self,
        transcript: Transcript,
        outcome: Outcome,
        task: Task | None = None
    ) -> GraderResult:
        rubric = self._load_rubric()
        pass_threshold = self.config.get("pass_threshold", 0.7)
        dimensions = self.config.get("dimensions", [])

        if not rubric:
            return GraderResult.fail_result(
                feedback="No rubric specified"
            )

        # Build prompt
        prompt = self._build_rubric_prompt(
            rubric=rubric,
            transcript=transcript,
            outcome=outcome,
            task=task,
            dimensions=dimensions
        )

        system = """You are an expert evaluator assessing AI agent performance.
Score the agent's work against the provided rubric.
Be objective and thorough in your evaluation.
Respond with valid JSON containing:
- "scores": dictionary of dimension -> score (0.0 to 1.0)
- "overall_score": overall score (0.0 to 1.0)
- "feedback": detailed feedback string
- "dimension_feedback": dictionary of dimension -> feedback string"""

        try:
            response = self._call_llm(prompt, system=system, max_tokens=2048)

            # Parse JSON response
            # Try to extract JSON from response
            json_match = response
            if "```json" in response:
                json_match = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                json_match = response.split("```")[1].split("```")[0]

            result = json.loads(json_match.strip())

            overall_score = result.get("overall_score", 0.0)
            passed = overall_score >= pass_threshold

            return GraderResult(
                score=overall_score,
                passed=passed,
                feedback=result.get("feedback", "No feedback provided"),
                details={
                    "scores": result.get("scores", {}),
                    "dimension_feedback": result.get("dimension_feedback", {}),
                    "pass_threshold": pass_threshold,
                },
                grader_type=self.grader_type
            )

        except json.JSONDecodeError as e:
            return GraderResult.fail_result(
                feedback=f"Failed to parse LLM response as JSON: {e}",
                raw_response=response[:1000] if 'response' in dir() else "No response"
            )
        except Exception as e:
            return GraderResult.fail_result(
                feedback=f"LLM grading failed: {e}",
                error=str(e)
            )

    def _load_rubric(self) -> str:
        """Load rubric from file or config."""
        rubric = self.config.get("rubric", "")

        if rubric.endswith(".md") or rubric.endswith(".txt"):
            try:
                with open(rubric, "r") as f:
                    return f.read()
            except FileNotFoundError:
                return ""

        return rubric

    def _build_rubric_prompt(
        self,
        rubric: str,
        transcript: Transcript,
        outcome: Outcome,
        task: Task | None,
        dimensions: list[str]
    ) -> str:
        """Build the evaluation prompt."""
        parts = ["# Evaluation Task\n"]

        if task:
            parts.append(f"## Task Description\n{task.description}\n")

        parts.append(f"## Rubric\n{rubric}\n")

        if dimensions:
            parts.append("## Scoring Dimensions\n")
            for dim in dimensions:
                parts.append(f"- {dim}\n")

        parts.append("\n## Agent Transcript\n```\n")
        parts.append(transcript.format_for_display()[:5000])
        parts.append("\n```\n")

        parts.append("\n## Final Outcome\n```json\n")
        parts.append(outcome.to_json())
        parts.append("\n```\n")

        parts.append("\nPlease evaluate the agent's performance and provide scores and feedback.")

        return "\n".join(parts)


@register_grader("llm_assertion")
class AssertionGrader(LLMGraderBase):
    """Grader that checks natural language assertions.

    Config options:
        - assertions: List of assertions to check
        - model: LLM model to use
        - require_all: Whether all assertions must pass (default: True)
    """

    grader_type = "llm_assertion"

    def grade(
        self,
        transcript: Transcript,
        outcome: Outcome,
        task: Task | None = None
    ) -> GraderResult:
        assertions = self.config.get("assertions", [])
        require_all = self.config.get("require_all", True)

        if not assertions:
            return GraderResult.fail_result(
                feedback="No assertions specified"
            )

        # Build prompt for batch evaluation
        prompt = self._build_assertion_prompt(
            assertions=assertions,
            transcript=transcript,
            outcome=outcome
        )

        system = """You are evaluating whether specific assertions about an AI agent's behavior are true.
For each assertion, determine if it is TRUE or FALSE based on the evidence.
Respond with valid JSON containing:
- "results": list of {"assertion": string, "passed": boolean, "evidence": string}
- "summary": brief overall summary"""

        try:
            response = self._call_llm(prompt, system=system, max_tokens=2048)

            # Parse JSON
            json_match = response
            if "```json" in response:
                json_match = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                json_match = response.split("```")[1].split("```")[0]

            result = json.loads(json_match.strip())
            results = result.get("results", [])

            passed_count = sum(1 for r in results if r.get("passed", False))
            total = len(assertions)
            score = passed_count / total if total > 0 else 0.0

            if require_all:
                passed = passed_count == total
            else:
                passed = passed_count > 0

            feedback_parts = [f"{passed_count}/{total} assertions passed"]
            for r in results:
                status = "PASS" if r.get("passed") else "FAIL"
                feedback_parts.append(f"  [{status}] {r.get('assertion', 'Unknown')}")

            return GraderResult(
                score=score,
                passed=passed,
                feedback="\n".join(feedback_parts),
                details={
                    "results": results,
                    "summary": result.get("summary", ""),
                },
                grader_type=self.grader_type
            )

        except Exception as e:
            return GraderResult.fail_result(
                feedback=f"Assertion grading failed: {e}",
                error=str(e)
            )

    def _build_assertion_prompt(
        self,
        assertions: list[str],
        transcript: Transcript,
        outcome: Outcome
    ) -> str:
        parts = ["# Assertion Evaluation\n"]

        parts.append("## Assertions to Verify\n")
        for i, assertion in enumerate(assertions, 1):
            parts.append(f"{i}. {assertion}\n")

        parts.append("\n## Agent Transcript\n```\n")
        parts.append(transcript.format_for_display()[:5000])
        parts.append("\n```\n")

        parts.append("\n## Final Outcome\n```json\n")
        parts.append(outcome.to_json())
        parts.append("\n```\n")

        parts.append("\nEvaluate each assertion and provide results.")

        return "\n".join(parts)


@register_grader("llm_pairwise")
class PairwiseGrader(LLMGraderBase):
    """Grader that compares two outputs.

    Config options:
        - reference_transcript: Reference transcript to compare against
        - criteria: Evaluation criteria
        - model: LLM model to use
    """

    grader_type = "llm_pairwise"

    def grade(
        self,
        transcript: Transcript,
        outcome: Outcome,
        task: Task | None = None
    ) -> GraderResult:
        reference = self.config.get("reference_transcript")
        criteria = self.config.get("criteria", "overall quality")

        if not reference:
            return GraderResult.fail_result(
                feedback="No reference transcript provided for comparison"
            )

        prompt = self._build_pairwise_prompt(
            transcript_a=transcript,
            transcript_b=reference if isinstance(reference, Transcript) else Transcript.from_dict(reference),
            criteria=criteria
        )

        system = """You are comparing two AI agent outputs to determine which is better.
Evaluate based on the given criteria.
Respond with valid JSON containing:
- "winner": "A", "B", or "tie"
- "score_a": score for A (0.0 to 1.0)
- "score_b": score for B (0.0 to 1.0)
- "reasoning": detailed explanation"""

        try:
            response = self._call_llm(prompt, system=system, max_tokens=1024)

            json_match = response
            if "```json" in response:
                json_match = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                json_match = response.split("```")[1].split("```")[0]

            result = json.loads(json_match.strip())

            winner = result.get("winner", "tie")
            score_a = result.get("score_a", 0.5)

            # A is the candidate, B is reference
            # Pass if A wins or ties
            passed = winner in ["A", "tie"]

            return GraderResult(
                score=score_a,
                passed=passed,
                feedback=f"Comparison result: {winner}. {result.get('reasoning', '')}",
                details={
                    "winner": winner,
                    "score_a": score_a,
                    "score_b": result.get("score_b", 0.5),
                    "reasoning": result.get("reasoning", ""),
                },
                grader_type=self.grader_type
            )

        except Exception as e:
            return GraderResult.fail_result(
                feedback=f"Pairwise comparison failed: {e}",
                error=str(e)
            )

    def _build_pairwise_prompt(
        self,
        transcript_a: Transcript,
        transcript_b: Transcript,
        criteria: str
    ) -> str:
        parts = ["# Pairwise Comparison\n"]

        parts.append(f"## Evaluation Criteria\n{criteria}\n")

        parts.append("\n## Output A (Candidate)\n```\n")
        parts.append(transcript_a.format_for_display()[:3000])
        parts.append("\n```\n")

        parts.append("\n## Output B (Reference)\n```\n")
        parts.append(transcript_b.format_for_display()[:3000])
        parts.append("\n```\n")

        parts.append("\nCompare A and B based on the criteria.")

        return "\n".join(parts)


@register_grader("llm_reference")
class ReferenceGrader(LLMGraderBase):
    """Grader that compares against a reference answer.

    Config options:
        - reference: Reference answer (string or dict)
        - similarity_threshold: Minimum similarity score (default: 0.8)
        - model: LLM model to use
    """

    grader_type = "llm_reference"

    def grade(
        self,
        transcript: Transcript,
        outcome: Outcome,
        task: Task | None = None
    ) -> GraderResult:
        reference = self.config.get("reference", "")
        threshold = self.config.get("similarity_threshold", 0.8)

        if not reference:
            return GraderResult.fail_result(
                feedback="No reference answer provided"
            )

        candidate = transcript.get_final_output()

        prompt = f"""# Reference-Based Evaluation

## Reference Answer
{reference}

## Candidate Output
{candidate}

Evaluate how well the candidate output matches the reference answer.
Consider semantic similarity, completeness, and correctness.

Respond with valid JSON:
- "similarity": score from 0.0 to 1.0
- "matches_reference": boolean
- "differences": list of key differences
- "feedback": overall assessment"""

        system = """You are evaluating whether a candidate output matches a reference answer.
Focus on semantic equivalence rather than exact text matching."""

        try:
            response = self._call_llm(prompt, system=system, max_tokens=1024)

            json_match = response
            if "```json" in response:
                json_match = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                json_match = response.split("```")[1].split("```")[0]

            result = json.loads(json_match.strip())

            similarity = result.get("similarity", 0.0)
            passed = similarity >= threshold

            return GraderResult(
                score=similarity,
                passed=passed,
                feedback=result.get("feedback", "No feedback"),
                details={
                    "similarity": similarity,
                    "threshold": threshold,
                    "matches_reference": result.get("matches_reference", False),
                    "differences": result.get("differences", []),
                },
                grader_type=self.grader_type
            )

        except Exception as e:
            return GraderResult.fail_result(
                feedback=f"Reference comparison failed: {e}",
                error=str(e)
            )


@register_grader("llm_consensus")
class ConsensusGrader(LLMGraderBase):
    """Multi-judge consensus grader using multiple LLM evaluations.

    This grader runs multiple independent LLM evaluations and aggregates
    the results using consensus voting or score averaging.

    Config options:
        - num_judges: Number of LLM judges (default: 3)
        - consensus_threshold: Fraction required to agree for pass (default: 0.5)
        - rubric: Evaluation rubric for each judge
        - assertions: List of assertions each judge evaluates
        - model: LLM model to use
        - aggregation: "majority", "unanimous", or "average" (default: "majority")
        - pass_threshold: Score threshold for passing (default: 0.7)
    """

    grader_type = "llm_consensus"

    def grade(
        self,
        transcript: Transcript,
        outcome: Outcome,
        task: Task | None = None
    ) -> GraderResult:
        num_judges = self.config.get("num_judges", 3)
        consensus_threshold = self.config.get("consensus_threshold", 0.5)
        rubric = self.config.get("rubric", "")
        assertions = self.config.get("assertions", [])
        aggregation = self.config.get("aggregation", "majority")
        pass_threshold = self.config.get("pass_threshold", 0.7)

        # Load rubric if it's a file path
        if rubric and (rubric.endswith(".md") or rubric.endswith(".txt")):
            try:
                with open(rubric, "r") as f:
                    rubric = f.read()
            except FileNotFoundError:
                pass

        # Run multiple judges
        judge_results = []
        judge_scores = []
        judge_passes = []

        for i in range(num_judges):
            try:
                result = self._run_single_judge(
                    transcript=transcript,
                    outcome=outcome,
                    task=task,
                    rubric=rubric,
                    assertions=assertions,
                    judge_number=i + 1
                )
                judge_results.append(result)
                judge_scores.append(result.get("score", 0.0))
                judge_passes.append(result.get("passed", False))
            except Exception as e:
                judge_results.append({"error": str(e), "score": 0.0, "passed": False})
                judge_scores.append(0.0)
                judge_passes.append(False)

        # Aggregate results
        if aggregation == "unanimous":
            # All judges must agree
            passed = all(judge_passes)
            score = sum(judge_scores) / len(judge_scores) if judge_scores else 0.0
        elif aggregation == "average":
            # Average score determines pass
            score = sum(judge_scores) / len(judge_scores) if judge_scores else 0.0
            passed = score >= pass_threshold
        else:  # majority (default)
            # Majority vote
            pass_count = sum(1 for p in judge_passes if p)
            passed = pass_count / num_judges >= consensus_threshold
            score = sum(judge_scores) / len(judge_scores) if judge_scores else 0.0

        # Build feedback summary
        pass_count = sum(1 for p in judge_passes if p)
        feedback_parts = [f"Consensus: {pass_count}/{num_judges} judges passed"]

        for i, result in enumerate(judge_results):
            status = "PASS" if result.get("passed") else "FAIL"
            judge_feedback = result.get("feedback", "No feedback")[:100]
            feedback_parts.append(f"  Judge {i+1} [{status}]: {judge_feedback}")

        return GraderResult(
            score=score,
            passed=passed,
            feedback="\n".join(feedback_parts),
            details={
                "num_judges": num_judges,
                "consensus_threshold": consensus_threshold,
                "aggregation": aggregation,
                "judge_results": judge_results,
                "judge_scores": judge_scores,
                "judge_passes": judge_passes,
                "pass_count": pass_count,
            },
            grader_type=self.grader_type
        )

    def _run_single_judge(
        self,
        transcript: Transcript,
        outcome: Outcome,
        task: Task | None,
        rubric: str,
        assertions: list[str],
        judge_number: int
    ) -> dict:
        """Run a single judge evaluation."""
        # Build the evaluation prompt
        parts = [f"# Judge {judge_number} Evaluation\n"]

        if task:
            parts.append(f"## Task\n{task.description}\n")

        if rubric:
            parts.append(f"## Rubric\n{rubric}\n")

        if assertions:
            parts.append("## Assertions to Verify\n")
            for assertion in assertions:
                parts.append(f"- {assertion}\n")

        parts.append("\n## Agent Transcript\n```\n")
        parts.append(transcript.format_for_display()[:4000])
        parts.append("\n```\n")

        parts.append("\n## Outcome\n```json\n")
        parts.append(outcome.to_json())
        parts.append("\n```\n")

        parts.append("""
Evaluate independently. Respond with JSON:
{
    "score": 0.0-1.0,
    "passed": true/false,
    "feedback": "Your assessment",
    "reasoning": "Why you gave this score"
}""")

        prompt = "\n".join(parts)

        system = """You are an independent judge evaluating AI agent performance.
Be objective and rigorous. Provide honest assessment.
Return ONLY valid JSON."""

        response = self._call_llm(prompt, system=system, max_tokens=1024)

        # Parse JSON response
        json_match = response
        if "```json" in response:
            json_match = response.split("```json")[1].split("```")[0]
        elif "```" in response:
            json_match = response.split("```")[1].split("```")[0]

        return json.loads(json_match.strip())
