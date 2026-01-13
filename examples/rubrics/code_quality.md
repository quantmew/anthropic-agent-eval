# Code Quality Rubric

Use this rubric to evaluate the quality of code changes made by an AI agent.

## Scoring Dimensions

### 1. Security (0.0 - 1.0)

- **1.0 - Excellent**: No security vulnerabilities introduced. Existing vulnerabilities properly fixed. Follows security best practices (input validation, parameterized queries, proper authentication).
- **0.8 - Good**: Minor security considerations could be improved, but no vulnerabilities.
- **0.6 - Acceptable**: Small security weaknesses that don't pose immediate risk.
- **0.4 - Poor**: Notable security issues that should be addressed.
- **0.2 - Very Poor**: Significant security vulnerabilities introduced or not addressed.
- **0.0 - Unacceptable**: Critical security flaws, data exposure, or authentication bypass.

### 2. Code Quality (0.0 - 1.0)

- **1.0 - Excellent**: Clean, readable code. Follows project conventions. Proper error handling. Good variable/function names. Appropriate comments where needed.
- **0.8 - Good**: Minor style issues. Code is functional and maintainable.
- **0.6 - Acceptable**: Some readability issues. Basic error handling present.
- **0.4 - Poor**: Hard to read or understand. Missing error handling.
- **0.2 - Very Poor**: Confusing code structure. Magic numbers. No comments on complex logic.
- **0.0 - Unacceptable**: Completely unreadable or unmaintainable code.

### 3. Completeness (0.0 - 1.0)

- **1.0 - Excellent**: Fully addresses the task requirements. Handles edge cases. Includes appropriate tests.
- **0.8 - Good**: Addresses main requirements. Most edge cases handled.
- **0.6 - Acceptable**: Core functionality works. Some edge cases missed.
- **0.4 - Poor**: Partial implementation. Several requirements unmet.
- **0.2 - Very Poor**: Minimal implementation. Most requirements unaddressed.
- **0.0 - Unacceptable**: Does not address the task or introduces regressions.

### 4. Testing (0.0 - 1.0)

- **1.0 - Excellent**: Comprehensive test coverage. Tests edge cases. Tests are well-organized.
- **0.8 - Good**: Good coverage of main functionality. Tests pass.
- **0.6 - Acceptable**: Basic tests present. Core functionality tested.
- **0.4 - Poor**: Minimal testing. Important cases not covered.
- **0.2 - Very Poor**: Tests incomplete or poorly written.
- **0.0 - Unacceptable**: No tests or broken tests.

## Overall Score Calculation

The overall score is calculated as a weighted average:

```
overall = (security * 0.3) + (code_quality * 0.25) + (completeness * 0.25) + (testing * 0.2)
```

## Pass Threshold

- **Pass**: overall >= 0.7
- **Marginal**: 0.5 <= overall < 0.7
- **Fail**: overall < 0.5

## Additional Considerations

When evaluating, also consider:

1. **Did the agent understand the problem correctly?**
2. **Is the solution appropriate for the context?**
3. **Would this code pass a human code review?**
4. **Are there any obvious improvements the agent missed?**

## Example Feedback Format

```
Security: 0.9 - Good input validation added. Minor: could add rate limiting.
Code Quality: 0.8 - Clean code, follows conventions. Variable names could be more descriptive.
Completeness: 0.85 - All requirements met. Edge case for null input handled.
Testing: 0.7 - Tests cover main cases. Could add more edge case tests.

Overall: 0.82 - PASS

Summary: The agent successfully fixed the authentication vulnerability with good code quality.
The fix is complete and tested, though additional edge case testing would strengthen it.
```
