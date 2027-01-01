---
name: test-reporter
description: Plan and execute software validation, then write a structured test report with scope, environment, evidence, results, defects, and risks. Use when a task needs testing strategy, test execution, verification evidence, or a deliverable test report.
---

# Test Reporter

Turn validation work into a reusable test report instead of leaving results scattered across terminal output.

## File Contract

### Input Files
- prior stage artifacts from the shared directory, referenced by absolute paths
- repository test and build files

### Output Files
- write the formal test report under the shared directory
- return the absolute output path to the caller

## Default Outputs

Write the formal test report under the shared directory unless the caller explicitly requires another published location.

Use `references/test-report-template.md` as the default report template.

## Required Coverage

Always capture:
- test objective
- scope and exclusions
- environment and commands
- test cases or verification points
- execution results
- failures, blockers, and defects
- residual risks
- conclusion

## Working Rules

1. Prefer real test execution over hypothetical test plans when the environment allows it.
2. If a command fails, record the exact reason and impact.
3. Separate passed, failed, skipped, and unverified items.
4. Link results back to requirements or implemented features.
5. Keep the report understandable by engineering and non-engineering reviewers.
6. Put detailed logs and result tables into the report file, not into the chat reply.

## Suggested Report Structure

```md
# Test Report
## 1. Objective
## 2. Scope
## 3. Environment
## 4. Test Items
## 5. Execution Record
## 6. Defects and Risks
## 7. Conclusion
```

## Completion Checklist

Finish only when all are true:
- a test report file exists
- executed commands or validation steps are recorded
- results are categorized clearly
- unresolved quality risks are explicit

## Return Contract

When reporting back to the caller, do not paste the full report.
Return only:
- stage status
- output absolute path
- executed test scope summary
- pass/fail/blocker summary
- top remaining quality risks
