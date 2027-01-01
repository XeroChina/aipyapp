---
name: requirements-writer
description: Analyze product goals, users, scope, constraints, and acceptance criteria, then produce a structured software requirements document for real project delivery. Use when a task needs requirement analysis, scope clarification, feature lists, non-functional requirements, or a requirements specification.
---

# Requirements Writer

Produce a requirements document that downstream design, implementation, testing, and release work can directly consume.

## File Contract

### Input Files
- repository files that describe current behavior, such as `README`, config, schemas, APIs, or issue notes

### Output Files
- write the formal requirements document under the absolute shared directory exposed in the task prompt
- return the absolute output path to the caller

## Default Outputs

Write the formal requirements document under the shared directory unless the caller explicitly requires another published location.

Use `references/requirements-template.md` as the default document template.

## Required Coverage

Always cover:
- project background and business goal
- target users and usage scenarios
- functional requirements
- non-functional requirements
- constraints and dependencies
- edge cases and exclusions
- acceptance criteria
- open assumptions and risks

## Working Rules

1. Read the repository before writing. Reuse existing README, issues, APIs, schemas, and config as evidence.
2. If information is incomplete, continue with explicit engineering assumptions instead of blocking.
3. Convert vague requests into testable requirement statements.
4. Distinguish clearly between:
- confirmed facts
- assumptions
- out-of-scope items
5. Keep the document actionable for architects, developers, and testers.
6. Put the detailed analysis into the output file, not into the chat reply.
7. Before finalizing the requirements document, use `Survey` to resolve only the highest-impact decisions when they would materially change later design or implementation.
8. Do not turn requirements discovery into a long interview; ask the minimum number of questions needed to avoid major rework.

## Suggested Document Structure

```md
# Requirements Specification
## 1. Background and Goals
## 2. Users and Scenarios
## 3. Scope
## 4. Functional Requirements
## 5. Non-Functional Requirements
## 6. Interfaces and Data
## 7. Constraints and Dependencies
## 8. Acceptance Criteria
## 9. Risks and Assumptions
```

## Completion Checklist

Finish only when all are true:
- a requirements file exists
- each major feature has acceptance criteria
- non-functional requirements are not omitted
- assumptions and risks are explicitly recorded
- the document is specific enough to drive architecture design

## Return Contract

When reporting back to the caller, do not paste the full requirements document.
Return only:
- stage status
- output absolute path
- 3-6 key requirement conclusions
- blockers or assumptions that need attention
