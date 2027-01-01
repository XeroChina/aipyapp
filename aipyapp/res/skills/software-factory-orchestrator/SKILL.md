---
name: software-factory-orchestrator
description: Orchestrate full-lifecycle software delivery by sequencing requirement analysis, architecture design, implementation, testing, security review, and release packaging skills into a coherent execution plan with linked outputs. Use when a task spans multiple delivery phases or asks for end-to-end project execution.
---

# Software Factory Orchestrator

Use this skill when the task spans multiple software delivery phases and needs coherent sequencing.

## Managed Skills

Use these skills in order when the task requires a full delivery flow:
- `requirements-writer`
- `architecture-designer`
- `implementation-engineer`
- `test-reporter`
- `security-auditor`
- `release-packager`

## Stage Order

1. requirements
2. architecture
3. implementation
4. testing
5. security
6. release

If the user asks for only one or two stages, run only those stages.

## Default Output Set

Prefer placing all formal stage outputs under the absolute shared directory exposed in the task prompt.
Use a consistent layout there such as:
- `shared/docs/`
- `shared/dist/`

## Stage File Contracts

- requirements:
  - may use `Survey` during discovery to resolve high-impact requirement decisions before the document is finalized
  - writes its formal requirement artifact under the shared directory
- architecture:
  - reads the finalized requirements artifact from the shared directory using its absolute path
  - writes its formal design artifact under the shared directory
- implementation:
  - reads requirement and design artifacts from the shared directory using absolute paths
  - outputs code changes plus an implementation summary under the shared directory
- testing:
  - reads prior stage artifacts from the shared directory using absolute paths
  - writes its formal test report under the shared directory
- security:
  - reads prior stage artifacts from the shared directory using absolute paths
  - writes its formal security report under the shared directory
- release:
  - reads prior stage artifacts from the shared directory using absolute paths
  - writes its formal release report and delivery artifacts under the shared directory

## Orchestration Rules

1. Read the repository first and determine which stages already have artifacts.
2. Reuse and update existing documents instead of duplicating them.
3. Make each later stage reference earlier outputs.
4. Do not start a stage until its required input files exist, unless the user explicitly asks to skip an earlier stage.
5. During the requirements stage, use `Survey` to resolve only the highest-impact requirement decisions before finalizing the document.
6. The requirements discovery survey should be used when unanswered decisions would materially change design or implementation.
7. Do not turn the requirements stage into a full interview; ask only the smallest set of decisions needed to prevent costly rework.
8. If the environment blocks a stage, still produce the corresponding document with blockers and next steps.
9. Use the shared directory as the primary location for formal stage outputs.
10. Use absolute paths for all cross-stage communication instead of relative paths.
11. Use output files as the primary communication channel between stages instead of relying on long chat context.
12. Each stage subtask should return only a short summary and absolute artifact paths, not the full document body.
13. The final summary must state:
- completed stages
- generated or updated files
- verification results
- blockers
- remaining risks
- current next stage

## Recommended File References

When creating stage outputs, use these templates:
- `../requirements-writer/references/requirements-template.md`
- `../architecture-designer/references/design-template.md`
- `../test-reporter/references/test-report-template.md`
- `../security-auditor/references/security-audit-template.md`
- `../release-packager/references/delivery-template.md`

For requirements discovery, use the `survey` skill before calling `Survey`.

## Requirements Discovery Survey

Keep the survey small and decision-oriented. Ask only questions that materially affect later design or implementation.
Typical decision areas include:
- delivery form
- operating mode
- authentication need
- data persistence
- scope constraints

Write the discovery result as a structured artifact in the shared directory, for example under a `decisions/` subdirectory.

Use a survey equivalent to the following shape:

```json
{
  "questions": [
    {
      "id": "delivery_form",
      "title": "Delivery Form",
      "question": "What kind of deliverable should this project prioritize?",
      "options": ["cli_tool", "service", "library", "not_sure"],
      "type": "single_choice",
      "required": true
    },
    {
      "id": "runtime_mode",
      "title": "Runtime Mode",
      "question": "How should the program normally run?",
      "options": [
        "one_shot",
        "scheduled",
        "long_running",
        "not_sure"
      ],
      "type": "single_choice",
      "required": true
    },
    {
      "id": "auth_requirement",
      "title": "Authentication",
      "question": "Will the target workflow require authentication or logged-in access?",
      "options": ["yes", "no", "not_sure"],
      "type": "single_choice",
      "required": true
    },
    {
      "id": "data_output",
      "title": "Data Output",
      "question": "How should collected data be stored or delivered?",
      "options": ["json_or_csv", "database", "both", "not_sure"],
      "type": "single_choice",
      "required": true
    },
    {
      "id": "requirements_discovery_feedback",
      "title": "Extra Notes",
      "question": "Which additional decision or constraint should be reflected in the requirements?",
      "options": [
        "No additional constraint",
        "I will provide more detail in chat"
      ],
      "type": "multiple_choice",
      "required": true
    }
  ]
}
```

Discovery handling rules:
- Use the survey results to resolve key requirement decisions before finalizing the requirements document.
- Record unresolved items as explicit assumptions if the user selected `not_sure`.
- Do not insert an additional approval gate after the requirements document unless the user explicitly asks for one.

## Completion Checklist

Finish only when all are true:
- required stages for the user task are clearly identified
- each completed stage has an artifact or an explicit blocker
- requirements documentation reflects any high-impact discovery decisions gathered from the user
- later-stage reports cite real implementation or build evidence where available
- the final output describes current delivery readiness

## Return Contract

The orchestrator must keep chat output compact.
Do not paste full documents from any stage.
Return only:
- stage-by-stage status
- artifact absolute paths
- verification summary
- blockers and risks
- recommended next action
