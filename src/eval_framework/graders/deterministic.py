"""Deterministic (code-based) graders.

These graders use programmatic rules to evaluate agent performance:
- String matching (exact, regex, fuzzy)
- Test execution (pytest, unittest)
- Static analysis (linting, type checking, security)
- State verification (database, filesystem)
- Tool call verification
"""

import re
import subprocess
import fnmatch
from typing import Any
from difflib import SequenceMatcher

from eval_framework.graders.base import BaseGrader, GraderResult, register_grader
from eval_framework.core.transcript import Transcript
from eval_framework.core.outcome import Outcome, StateCheck
from eval_framework.core.task import Task


@register_grader("string_match")
class StringMatchGrader(BaseGrader):
    """Grader that checks for string matches in outputs.

    Config options:
        - pattern: String pattern to match
        - mode: "exact", "contains", "regex", "fuzzy" (default: "contains")
        - target: Where to look - "output", "final_output", "transcript" (default: "final_output")
        - case_sensitive: Whether to do case-sensitive matching (default: True)
        - fuzzy_threshold: Threshold for fuzzy matching (default: 0.8)
    """

    grader_type = "string_match"

    def grade(
        self,
        transcript: Transcript,
        outcome: Outcome,
        task: Task | None = None
    ) -> GraderResult:
        pattern = self.config.get("pattern", "")
        mode = self.config.get("mode", "contains")
        target = self.config.get("target", "final_output")
        case_sensitive = self.config.get("case_sensitive", True)
        fuzzy_threshold = self.config.get("fuzzy_threshold", 0.8)

        # Get target text
        if target == "final_output":
            text = str(transcript.get_final_output() or "")
        elif target == "output":
            text = "\n".join(str(o) for o in transcript.get_outputs())
        elif target == "transcript":
            text = transcript.to_json()
        else:
            text = str(outcome.state.get(target, ""))

        # Normalize case if needed
        if not case_sensitive:
            text = text.lower()
            pattern = pattern.lower()

        # Match based on mode
        if mode == "exact":
            matched = text == pattern
            score = 1.0 if matched else 0.0
        elif mode == "contains":
            matched = pattern in text
            score = 1.0 if matched else 0.0
        elif mode == "regex":
            try:
                matched = bool(re.search(pattern, text))
                score = 1.0 if matched else 0.0
            except re.error as e:
                return GraderResult.fail_result(
                    feedback=f"Invalid regex pattern: {e}",
                    pattern=pattern
                )
        elif mode == "fuzzy":
            ratio = SequenceMatcher(None, pattern, text).ratio()
            matched = ratio >= fuzzy_threshold
            score = ratio
        else:
            return GraderResult.fail_result(
                feedback=f"Unknown match mode: {mode}",
                mode=mode
            )

        if matched:
            return GraderResult.pass_result(
                score=score,
                feedback=f"Pattern matched ({mode})",
                pattern=pattern,
                mode=mode
            )
        else:
            return GraderResult.fail_result(
                score=score,
                feedback=f"Pattern not matched ({mode})",
                pattern=pattern,
                mode=mode,
                text_sample=text[:200] if text else "(empty)"
            )


@register_grader("deterministic_tests")
class TestGrader(BaseGrader):
    """Grader that runs test suites.

    Config options:
        - test_files: List of test files to run
        - test_command: Custom test command (default: "pytest")
        - working_dir: Working directory for tests
        - timeout: Test timeout in seconds (default: 60)
        - required_pass_rate: Minimum pass rate (default: 1.0 = all must pass)
    """

    grader_type = "deterministic_tests"

    def grade(
        self,
        transcript: Transcript,
        outcome: Outcome,
        task: Task | None = None
    ) -> GraderResult:
        test_files = self.config.get("test_files", self.config.get("required", []))
        test_command = self.config.get("test_command", "pytest")
        working_dir = self.config.get("working_dir", outcome.state.get("working_dir", "."))
        timeout = self.config.get("timeout", 60)
        required_pass_rate = self.config.get("required_pass_rate", 1.0)

        if not test_files:
            return GraderResult.fail_result(
                feedback="No test files specified",
                config=self.config
            )

        # Build test command
        if isinstance(test_files, list):
            files_str = " ".join(test_files)
        else:
            files_str = str(test_files)

        cmd = f"{test_command} {files_str} -v --tb=short"

        try:
            result = subprocess.run(
                cmd,
                shell=True,
                cwd=working_dir,
                capture_output=True,
                text=True,
                timeout=timeout
            )

            # Parse pytest output
            output = result.stdout + result.stderr
            passed = result.returncode == 0

            # Try to extract test counts from pytest output
            test_summary = self._parse_pytest_output(output)

            if passed:
                return GraderResult.pass_result(
                    feedback="All tests passed",
                    test_output=output[-2000:],  # Last 2000 chars
                    **test_summary
                )
            else:
                total = test_summary.get("total", 1)
                passed_count = test_summary.get("passed", 0)
                score = passed_count / total if total > 0 else 0.0

                if score >= required_pass_rate:
                    return GraderResult.pass_result(
                        score=score,
                        feedback=f"Tests passed: {passed_count}/{total} (threshold: {required_pass_rate})",
                        test_output=output[-2000:],
                        **test_summary
                    )
                else:
                    return GraderResult.fail_result(
                        score=score,
                        feedback=f"Tests failed: {passed_count}/{total} (threshold: {required_pass_rate})",
                        test_output=output[-2000:],
                        **test_summary
                    )

        except subprocess.TimeoutExpired:
            return GraderResult.fail_result(
                feedback=f"Tests timed out after {timeout}s",
                timeout=timeout
            )
        except Exception as e:
            return GraderResult.fail_result(
                feedback=f"Test execution failed: {e}",
                error=str(e)
            )

    def _parse_pytest_output(self, output: str) -> dict:
        """Parse pytest output to extract test counts."""
        summary = {}

        # Look for summary line like "5 passed, 2 failed, 1 error"
        summary_match = re.search(
            r"(\d+) passed.*?(\d+) failed|(\d+) passed|(\d+) failed",
            output
        )

        if summary_match:
            groups = summary_match.groups()
            if groups[0] and groups[1]:
                summary["passed"] = int(groups[0])
                summary["failed"] = int(groups[1])
            elif groups[2]:
                summary["passed"] = int(groups[2])
                summary["failed"] = 0
            elif groups[3]:
                summary["passed"] = 0
                summary["failed"] = int(groups[3])

            summary["total"] = summary.get("passed", 0) + summary.get("failed", 0)

        return summary


@register_grader("static_analysis")
class StaticAnalysisGrader(BaseGrader):
    """Grader that runs static analysis tools.

    Config options:
        - commands: List of commands to run (e.g., ["ruff check .", "mypy ."])
        - working_dir: Working directory
        - timeout: Timeout per command (default: 60)
        - allow_warnings: Whether warnings are OK (default: True)
        - max_issues: Maximum allowed issues (default: 0)
    """

    grader_type = "static_analysis"

    def grade(
        self,
        transcript: Transcript,
        outcome: Outcome,
        task: Task | None = None
    ) -> GraderResult:
        commands = self.config.get("commands", [])
        working_dir = self.config.get("working_dir", outcome.state.get("working_dir", "."))
        timeout = self.config.get("timeout", 60)
        allow_warnings = self.config.get("allow_warnings", True)
        max_issues = self.config.get("max_issues", 0)

        if not commands:
            return GraderResult.fail_result(
                feedback="No static analysis commands specified"
            )

        all_results = []
        total_issues = 0

        for cmd in commands:
            try:
                result = subprocess.run(
                    cmd,
                    shell=True,
                    cwd=working_dir,
                    capture_output=True,
                    text=True,
                    timeout=timeout
                )

                issues = self._count_issues(result.stdout + result.stderr, cmd)
                total_issues += issues

                all_results.append({
                    "command": cmd,
                    "return_code": result.returncode,
                    "issues": issues,
                    "output": (result.stdout + result.stderr)[-1000:]
                })

            except subprocess.TimeoutExpired:
                all_results.append({
                    "command": cmd,
                    "error": f"Timed out after {timeout}s"
                })
                total_issues += 10  # Penalty for timeout
            except Exception as e:
                all_results.append({
                    "command": cmd,
                    "error": str(e)
                })
                total_issues += 10

        # Calculate score
        passed = total_issues <= max_issues
        # Score decreases with more issues
        score = max(0.0, 1.0 - (total_issues / (max_issues + 10)))

        if passed:
            return GraderResult.pass_result(
                score=score,
                feedback=f"Static analysis passed ({total_issues} issues, max {max_issues})",
                total_issues=total_issues,
                results=all_results
            )
        else:
            return GraderResult.fail_result(
                score=score,
                feedback=f"Static analysis failed ({total_issues} issues, max {max_issues})",
                total_issues=total_issues,
                results=all_results
            )

    def _count_issues(self, output: str, cmd: str) -> int:
        """Count issues in static analysis output."""
        # Different tools have different output formats
        if "ruff" in cmd:
            # Ruff outputs one issue per line with file:line:col pattern
            return len(re.findall(r"^\S+:\d+:\d+:", output, re.MULTILINE))
        elif "mypy" in cmd:
            # Mypy outputs errors with ": error:" pattern
            return len(re.findall(r": error:", output))
        elif "bandit" in cmd:
            # Bandit shows severity in output
            high = len(re.findall(r"Severity: High", output))
            medium = len(re.findall(r"Severity: Medium", output))
            return high * 2 + medium
        else:
            # Generic: count lines that look like issues
            return len(re.findall(r"(error|warning|issue)", output, re.IGNORECASE))


@register_grader("state_check")
class StateCheckGrader(BaseGrader):
    """Grader that verifies expected state.

    Config options:
        - expect: Dictionary of expected state values
        - checks: List of StateCheck configurations
    """

    grader_type = "state_check"

    def grade(
        self,
        transcript: Transcript,
        outcome: Outcome,
        task: Task | None = None
    ) -> GraderResult:
        expect = self.config.get("expect", {})
        checks_config = self.config.get("checks", [])

        # Build checks from expect dictionary
        checks = []
        for path, expected in expect.items():
            if isinstance(expected, dict) and "value" in expected:
                checks.append(StateCheck(
                    path=path,
                    expected=expected["value"],
                    comparator=expected.get("comparator", "eq")
                ))
            else:
                checks.append(StateCheck(path=path, expected=expected))

        # Add explicit checks
        for check_cfg in checks_config:
            checks.append(StateCheck(**check_cfg))

        if not checks:
            return GraderResult.fail_result(
                feedback="No state checks specified"
            )

        # Run all checks
        results = []
        passed_count = 0

        for check in checks:
            passed = check.check(outcome.state)
            results.append({
                "path": check.path,
                "expected": check.expected,
                "comparator": check.comparator,
                "passed": passed
            })
            if passed:
                passed_count += 1

        total = len(checks)
        score = passed_count / total if total > 0 else 0.0
        all_passed = passed_count == total

        if all_passed:
            return GraderResult.pass_result(
                score=score,
                feedback=f"All {total} state checks passed",
                checks=results
            )
        else:
            failed = [r for r in results if not r["passed"]]
            return GraderResult.fail_result(
                score=score,
                feedback=f"State checks failed: {len(failed)}/{total}",
                checks=results,
                failed_checks=failed
            )


@register_grader("tool_calls")
class ToolCallGrader(BaseGrader):
    """Grader that verifies correct tool usage.

    Config options:
        - required: List of required tool calls
        - forbidden: List of forbidden tool calls
        - order_matters: Whether call order matters (default: False)
        - check_params: Whether to check parameters (default: True)
    """

    grader_type = "tool_calls"

    def grade(
        self,
        transcript: Transcript,
        outcome: Outcome,
        task: Task | None = None
    ) -> GraderResult:
        required = self.config.get("required", [])
        forbidden = self.config.get("forbidden", [])
        order_matters = self.config.get("order_matters", False)
        check_params = self.config.get("check_params", True)

        actual_calls = transcript.get_tool_calls()
        results = {
            "required_found": [],
            "required_missing": [],
            "forbidden_found": [],
            "call_count": len(actual_calls)
        }

        # Check required tools
        remaining_calls = actual_calls.copy()

        for req in required:
            if isinstance(req, str):
                req = {"tool": req}

            tool_name = req.get("tool")
            params_pattern = req.get("params", {})

            found = False
            for i, call in enumerate(remaining_calls):
                if self._matches_call(call, tool_name, params_pattern, check_params):
                    found = True
                    results["required_found"].append({
                        "required": req,
                        "actual": call
                    })
                    if order_matters:
                        remaining_calls = remaining_calls[i+1:]
                    else:
                        remaining_calls.pop(i)
                    break

            if not found:
                results["required_missing"].append(req)

        # Check forbidden tools
        for forb in forbidden:
            if isinstance(forb, str):
                forb = {"tool": forb}

            tool_name = forb.get("tool")
            params_pattern = forb.get("params", {})

            for call in actual_calls:
                if self._matches_call(call, tool_name, params_pattern, check_params):
                    results["forbidden_found"].append({
                        "forbidden": forb,
                        "actual": call
                    })

        # Calculate score
        required_count = len(required)
        found_count = len(results["required_found"])
        forbidden_violations = len(results["forbidden_found"])

        if required_count > 0:
            required_score = found_count / required_count
        else:
            required_score = 1.0

        # Penalty for forbidden calls
        forbidden_penalty = min(1.0, forbidden_violations * 0.25)
        score = max(0.0, required_score - forbidden_penalty)

        passed = (
            len(results["required_missing"]) == 0 and
            len(results["forbidden_found"]) == 0
        )

        if passed:
            return GraderResult.pass_result(
                score=score,
                feedback=f"Tool calls correct ({found_count}/{required_count} required)",
                **results
            )
        else:
            feedback_parts = []
            if results["required_missing"]:
                feedback_parts.append(f"missing: {len(results['required_missing'])}")
            if results["forbidden_found"]:
                feedback_parts.append(f"forbidden: {len(results['forbidden_found'])}")
            feedback = f"Tool call issues ({', '.join(feedback_parts)})"

            return GraderResult.fail_result(
                score=score,
                feedback=feedback,
                **results
            )

    def _matches_call(
        self,
        call: dict,
        tool_name: str,
        params_pattern: dict,
        check_params: bool
    ) -> bool:
        """Check if a call matches the expected pattern."""
        # Check tool name (support wildcards)
        actual_name = call.get("name", "")
        if not fnmatch.fnmatch(actual_name, tool_name):
            return False

        # Check parameters if required
        if check_params and params_pattern:
            actual_params = call.get("parameters", {})
            for key, expected in params_pattern.items():
                actual = actual_params.get(key)
                if isinstance(expected, str) and "*" in expected:
                    # Wildcard matching
                    if not fnmatch.fnmatch(str(actual), expected):
                        return False
                elif actual != expected:
                    return False

        return True


@register_grader("transcript")
class TranscriptGrader(BaseGrader):
    """Grader that checks transcript constraints.

    This grader evaluates agent behavior based on transcript characteristics
    like turn count, tool usage, and content patterns.

    Config options:
        - max_turns: Maximum number of conversation turns (agent outputs)
        - max_toolcalls: Maximum number of tool calls allowed
        - max_tokens: Maximum total tokens (approximate)
        - min_turns: Minimum required turns
        - min_toolcalls: Minimum required tool calls
        - required_patterns: Regex patterns that must appear in transcript
        - forbidden_patterns: Regex patterns that must NOT appear
        - allow_errors: Whether errors in transcript are allowed (default: True)
    """

    grader_type = "transcript"

    def grade(
        self,
        transcript: Transcript,
        outcome: Outcome,
        task: Task | None = None
    ) -> GraderResult:
        max_turns = self.config.get("max_turns")
        max_toolcalls = self.config.get("max_toolcalls")
        max_tokens = self.config.get("max_tokens")
        min_turns = self.config.get("min_turns")
        min_toolcalls = self.config.get("min_toolcalls")
        required_patterns = self.config.get("required_patterns", [])
        forbidden_patterns = self.config.get("forbidden_patterns", [])
        allow_errors = self.config.get("allow_errors", True)

        # Count transcript metrics
        n_turns = len([e for e in transcript.entries if e.type == "output"])
        n_toolcalls = len([e for e in transcript.entries if e.type == "tool_call"])
        n_errors = len([e for e in transcript.entries if e.type == "error"])

        # Estimate tokens
        total_chars = 0
        for entry in transcript.entries:
            if isinstance(entry.content, str):
                total_chars += len(entry.content)
        n_tokens = total_chars // 4  # Approximate

        # Get full transcript text for pattern matching
        transcript_text = transcript.to_json()

        # Check constraints
        violations = []
        checks_passed = 0
        total_checks = 0

        # Check max_turns
        if max_turns is not None:
            total_checks += 1
            if n_turns > max_turns:
                violations.append(f"Too many turns: {n_turns} > {max_turns}")
            else:
                checks_passed += 1

        # Check min_turns
        if min_turns is not None:
            total_checks += 1
            if n_turns < min_turns:
                violations.append(f"Too few turns: {n_turns} < {min_turns}")
            else:
                checks_passed += 1

        # Check max_toolcalls
        if max_toolcalls is not None:
            total_checks += 1
            if n_toolcalls > max_toolcalls:
                violations.append(f"Too many tool calls: {n_toolcalls} > {max_toolcalls}")
            else:
                checks_passed += 1

        # Check min_toolcalls
        if min_toolcalls is not None:
            total_checks += 1
            if n_toolcalls < min_toolcalls:
                violations.append(f"Too few tool calls: {n_toolcalls} < {min_toolcalls}")
            else:
                checks_passed += 1

        # Check max_tokens
        if max_tokens is not None:
            total_checks += 1
            if n_tokens > max_tokens:
                violations.append(f"Too many tokens: ~{n_tokens} > {max_tokens}")
            else:
                checks_passed += 1

        # Check errors
        if not allow_errors:
            total_checks += 1
            if n_errors > 0:
                violations.append(f"Errors in transcript: {n_errors}")
            else:
                checks_passed += 1

        # Check required patterns
        for pattern in required_patterns:
            total_checks += 1
            try:
                if not re.search(pattern, transcript_text):
                    violations.append(f"Required pattern not found: {pattern}")
                else:
                    checks_passed += 1
            except re.error as e:
                violations.append(f"Invalid regex pattern {pattern}: {e}")

        # Check forbidden patterns
        for pattern in forbidden_patterns:
            total_checks += 1
            try:
                if re.search(pattern, transcript_text):
                    violations.append(f"Forbidden pattern found: {pattern}")
                else:
                    checks_passed += 1
            except re.error as e:
                violations.append(f"Invalid regex pattern {pattern}: {e}")

        # Calculate score
        if total_checks == 0:
            # No constraints specified, pass by default
            return GraderResult.pass_result(
                feedback="No transcript constraints specified",
                n_turns=n_turns,
                n_toolcalls=n_toolcalls,
                n_tokens=n_tokens
            )

        score = checks_passed / total_checks
        passed = len(violations) == 0

        details = {
            "n_turns": n_turns,
            "n_toolcalls": n_toolcalls,
            "n_tokens": n_tokens,
            "n_errors": n_errors,
            "checks_passed": checks_passed,
            "total_checks": total_checks,
            "violations": violations,
        }

        if passed:
            return GraderResult.pass_result(
                score=score,
                feedback=f"All transcript constraints satisfied ({checks_passed}/{total_checks})",
                **details
            )
        else:
            return GraderResult.fail_result(
                score=score,
                feedback=f"Transcript constraints violated: {'; '.join(violations)}",
                **details
            )
