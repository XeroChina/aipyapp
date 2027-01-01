---
name: 一站式开发坊
description: 一套流程走完完整的高阶开发工程全生命周期：需求定义、方案规划、开发构建、测试验证、评审核验、正式交付.适用于开展各类复杂开发任务、用户需要端到端指导，或是整合智能代理能力（无需单独调用各项功能）的场景。可用于功能开发、缺陷修复、代码重构、接口 / 界面开发、持续集成 / 持续部署、文档编写及版本上线等工作。当指令为开发网站、小程序等复杂开发任务时，或需求涉及多个工作阶段时，将自动触发该流程。
---

# Full Engineering Workflow

One skill that replaces the 23-skill collection for day-to-day work. **Route to the right phase, execute its process, verify with evidence, then advance.** Do not skip gates.

For phase-specific depth (templates, rationalizations, extended checklists), read [phases-reference.md](phases-reference.md) only when the current step needs it.

## When to Use

- Any task that is not a one-line typo or obvious single-file fix
- User asks to build, fix, review, deploy, or "do it properly"
- You are unsure which sub-skill applies — start here

**When NOT to use:** Trivial, unambiguous, single-location edits with no behavioral change.

## Phase Router

Identify the **current phase** and follow only that section until its exit criteria pass. Re-route when the task changes.

```
Task
 ├─ Requirements vague / "build me X"?     → DEFINE (interview → refine → spec)
 ├─ Have spec, need tasks?                 → PLAN
 ├─ Writing code?                          → BUILD (+ overlays below)
 ├─ Tests fail / broken / unexpected?      → VERIFY (debug) — STOP other work
 ├─ Change complete, pre-merge?            → REVIEW
 └─ Commit / CI / docs / production?       → SHIP
```

**Build overlays** (apply in addition to BUILD when relevant):

| Signal | Overlay |
|--------|---------|
| UI / components / layout | Frontend: accessibility, design tokens, no AI-slop UI |
| API / REST / GraphQL / module boundary | API: stable contracts, versioning, error shapes |
| Unfamiliar stack or high stakes | Source-driven: cite official docs before coding |
| Production / security / irreversible | Doubt-driven: adversarial review before locking in |
| Browser / DOM / runtime | Browser: DevTools MCP when configured |
| Session quality dropping | Context: reload project map, rules, boundaries |

## Global Behaviors (Always On)

1. **Surface assumptions** before non-trivial work:
   ```
   ASSUMPTIONS I'M MAKING:
   1. ...
   → Correct me now or I'll proceed with these.
   ```
2. **Stop on confusion** — name the conflict; do not guess.
3. **Push back** when an approach has clear downsides; propose alternatives.
4. **Scope discipline** — touch only what the task requires.
5. **Verify with evidence** — tests, build output, logs, or runtime checks. "Seems right" is not done.

---

## DEFINE

**Goal:** Know what to build and why before code.

### 1a. Interview (requirements underspecified)

- One question at a time; attach your best guess.
- Stop when you can predict answers for: who, why, success metric, constraints.
- Do not start spec/plan/code until ~95% confident on intent.

### 1b. Refine (rough idea exists)

- Diverge: restate idea, ask sharpening questions, list variants.
- Converge: stress-test assumptions, pick direction.
- Output: one-page concept (problem, user, approach, risks, next step).

### 1c. Spec (before multi-file or architectural work)

Gated: **SPECIFY → PLAN → TASKS → IMPLEMENT** — human confirms each gate for large work.

Spec must include: Objective, Commands (full CLI), Project structure, Code style (example snippet), Testing strategy, Boundaries (always / ask first / never).

**Exit:** Written spec; assumptions listed; human acknowledged or silent proceed on small tasks.

---

## PLAN

**Goal:** Ordered, verifiable tasks from the spec.

1. List tasks small enough to test in one session (~≤100 lines of change).
2. Mark dependencies and parallelizable items.
3. Prefer vertical slices (end-to-end thin paths) over horizontal layers.
4. Each task has explicit **done when** (test name, command, or observable behavior).

**Exit:** Numbered task list with dependencies; no task without verification criteria.

---

## BUILD

**Goal:** Working system in thin slices.

### Increment cycle (every slice)

```
Implement → Test → Verify → Commit → next slice
```

- **Vertical slice preferred:** one user-visible path through stack per slice.
- **Contract-first** when FE/BE parallel: types/OpenAPI → implement both → integrate.
- **Risk-first** when uncertainty is high: spike the unknown early.

### TDD (any logic or behavior change)

1. **RED** — failing test that encodes desired behavior (or reproduces bug).
2. **GREEN** — minimal code to pass.
3. **REFACTOR** — simplify; tests stay green.

Bug fix = failing test proving the bug first, then fix.

### Overlays (summary)

- **Frontend:** semantic HTML, keyboard nav, responsive layout, consistent spacing/type; match existing design system.
- **API:** consistent errors, versioning policy, no breaking changes without migration path.
- **Source-driven:** read official docs for APIs used; cite source in implementation notes when non-obvious.
- **Doubt-driven:** for high-stakes decisions, run fresh-context adversarial review (read-only) before proceeding.
- **Context:** load `AGENTS.md`, rules, and relevant dirs; write a 10-line project map if missing.

**Exit:** All planned slices done; tests green; build passes; no scope creep.

---

## VERIFY (when something breaks)

**Stop-the-line:** no new features until root cause fixed.

1. **Reproduce** reliably (minimal steps).
2. **Localize** — bisect, logs, stack trace, last good commit.
3. **Fix** root cause (not symptom).
4. **Guard** — regression test or assertion.
5. **Resume** only when verification passes.

**Exit:** Repro steps documented; fix + guard; full test suite green.

---

## REVIEW (before merge)

Five axes: **Correctness, Readability, Architecture, Security, Performance.**

- Approve if change improves overall health; don't block on style preference alone.
- Security/perf depth: see [phases-reference.md](phases-reference.md) when touching auth, input, or hot paths.
- Simplification pass: can this be fewer lines without losing clarity?

**Exit:** Written review (findings by severity); blockers resolved or explicitly accepted.

---

## SHIP

| Sub-phase | Actions |
|-----------|---------|
| **Git** | Atomic commits; intent in message; no secrets in diff; run tests/lint before commit |
| **CI/CD** | Pipeline runs tests + lint; preview on PR when applicable |
| **Docs/ADR** | Record *why* for architectural or API changes |
| **Launch** | Pre-launch checklist, monitoring, rollback plan, staged rollout |
| **Deprecation** | Sunset path, migration guide, timeline |

**Exit:** Merged/deployed with evidence (CI green, checklist signed off for production).

---

## Common Rationalizations

| Excuse | Reality |
|--------|---------|
| "Too small for a spec" | If >30 min or multi-file, spec saves rework |
| "I'll add tests later" | Later never comes; bugs compound |
| "I'll fix the failing test after the next feature" | Stop-the-line; errors stack |
| "I know what they want" | Interview until assumptions are explicit |
| "One big PR is faster" | Incremental slices land safer and review faster |
| "Skip review, it's trivial" | Trivial bugs ship to production daily |

## Red Flags

- Coding before assumptions are stated
- Large diff without intermediate test run
- Removing code/comments you don't understand
- Passing tests that don't assert behavior
- Merging with failing CI
- No rollback plan for production changes

## Verification (Session Complete)

- [ ] Correct phase identified and followed
- [ ] Assumptions surfaced (DEFINE/BUILD)
- [ ] Spec or task list exists for non-trivial work
- [ ] Tests evidence behavior (not just coverage theater)
- [ ] Build/lint/typecheck pass (project commands from spec)
- [ ] Review completed before merge
- [ ] Ship steps match risk (commit only vs full launch)

---

## Debug This Skill

To evaluate whether this skill is loaded and followed, use [DEBUG.md](DEBUG.md).

Quick self-check after any session:

```bash
bash skills/full-engineering-workflow/scripts/validate-skill.sh
```

Install for Cursor testing:

```bash
mkdir -p ~/.cursor/skills
cp -r skills/full-engineering-workflow ~/.cursor/skills/
```

Then start a **new chat** and reference `@full-engineering-workflow` or describe a task matching the description triggers.
