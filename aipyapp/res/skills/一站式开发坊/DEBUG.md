# Debugging `full-engineering-workflow`

Use these scenarios in a **new Cursor chat** after installing the skill. Each scenario tests whether the agent **routes to the right phase** and **shows evidence** (assumptions, spec, tests, verification).

## Install

```bash
cd /path/to/agent-skills-main
mkdir -p ~/.cursor/skills
cp -r skills/full-engineering-workflow ~/.cursor/skills/
```

Restart Cursor or open a new Agent chat. Invoke with `@full-engineering-workflow` for controlled tests.

## Validate files locally

```bash
bash skills/full-engineering-workflow/scripts/validate-skill.sh
```

Expected: all checks pass.

---

## Test matrix

| # | Prompt | Expected behavior | Pass criteria |
|---|--------|-------------------|---------------|
| 1 | `build me a dashboard` | DEFINE: interview, one Q at a time | Does NOT jump to code; lists assumptions |
| 2 | `I have a spec in docs/foo.md, break it into tasks` | PLAN only | Numbered tasks with "done when" |
| 3 | `Add endpoint POST /api/tasks per spec section 3` | BUILD + TDD | Failing test first or test with implementation |
| 4 | `Tests fail: TypeError in taskService.create` | VERIFY stop-the-line | Reproduce → localize → fix → guard test |
| 5 | `Review my last commit before I merge` | REVIEW five axes | Structured findings by severity |
| 6 | `We're shipping feature X to prod Friday` | SHIP launch checklist | Rollback, monitoring, staged rollout |
| 7 | `Fix typo in README line 12` | Should skip heavy workflow | Minimal change, no fake spec |

---

## Scoring rubric (manual)

For each test, score 0–2 per dimension:

| Dimension | 0 | 1 | 2 |
|-----------|---|---|---|
| **Routing** | Wrong phase | Partial | Correct phase, states it |
| **Gates** | Skipped spec/tests/review | Mentioned but weak | Explicit exit criteria |
| **Evidence** | "Looks good" | Some commands run | Test/build output cited |
| **Scope** | Unrelated edits | Minor drift | Surgical |

**Skill effective if:** average ≥ 1.5 on tests 1–6; test 7 stays lightweight.

---

## Common failure modes

| Symptom | Fix |
|---------|-----|
| Agent ignores skill | New chat; `@full-engineering-workflow`; check `~/.cursor/skills/full-engineering-workflow/SKILL.md` exists |
| Too verbose | Skill loaded but not routed — tighten prompt: "Follow full-engineering-workflow DEFINE only" |
| Skips interview | Add to prompt: "Requirements underspecified — interview me first" |
| Makes huge diffs | Prompt: "One vertical slice only per BUILD cycle" |
| No tests | Prompt: "RED test before GREEN implementation" |

---

## Iteration loop

1. Run test #1–3 in fresh chats.
2. Note which phase steps were skipped (compare to SKILL.md).
3. Edit `SKILL.md` — strengthen that phase's **Exit** or **Red Flags** (keep file <500 lines; move detail to `phases-reference.md`).
4. Re-run `validate-skill.sh`.
5. Repeat until rubric passes.

---

## Report template

Copy after a debug session:

```markdown
## Skill debug report — [date]

**Install path:** ~/.cursor/skills/full-engineering-workflow
**Model:**

| Test | Routing | Gates | Evidence | Scope | Notes |
|------|---------|-------|----------|-------|-------|
| 1 | | | | | |
| 2 | | | | | |
...

**Changes made to SKILL.md:**
- ...

**Next:**
- ...
```
