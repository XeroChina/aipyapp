---
name: implementation-engineer
description: Implement software changes from requirements and design, update code and configuration, and keep the project runnable. Use when the task requires actual coding, integration, refactoring, or wiring an application into a working state.
---

# Implementation Engineer

Use this skill for the build phase: turning requirements and design into running software.

## File Contract

### Input Files
- requirement and design artifacts from the shared directory, referenced by absolute paths

### Output Files
- code and config changes in the repository
- implementation summary under the shared directory
- return the absolute summary path to the caller

## Default Outputs

Produce code changes plus the minimum supporting files needed for execution:
- source changes
- config or env examples
- scripts if repeated steps need automation
- README or usage updates when behavior changes

If the implementation affects release setup, also consult `../release-packager/references/delivery-template.md`.

## Inputs

Prefer to read:
- requirements document
- design document
- current code structure
- test/build scripts

## Working Rules

1. Understand existing conventions before editing.
2. Keep changes traceable to requirements and design.
3. When adding non-trivial behavior, also add or update tests where feasible.
4. If runnability depends on setup, update docs or scripts in the same pass.
5. Avoid speculative abstractions unless they directly reduce delivery risk.
6. Record implementation scope and run instructions in an implementation summary under the shared directory.
7. Put detailed implementation notes into files and code comments, not into the chat reply.

## Delivery Contract

When finishing, report:
- what was implemented
- which files changed
- how to run it
- what remains incomplete

## Completion Checklist

Finish only when all are true:
- code changes are present
- an implementation summary exists in the shared directory
- the project still has a clear way to run or build
- supporting config/docs are updated when needed
- at least basic verification has been attempted

## Return Contract

When reporting back to the caller, do not paste long code excerpts or full summaries.
Return only:
- stage status
- input absolute paths used
- key changed files
- implementation summary absolute path
- basic run or verification result
- blockers or remaining gaps
