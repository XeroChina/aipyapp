# Phases Reference

Loaded on demand from `full-engineering-workflow`. Condensed from the 23 original skills.

## DEFINE — Spec template (minimal)

```markdown
# Spec: [Name]
## Objective
[User, problem, success criteria]
## Commands
Build: ...
Test: ...
Lint: ...
## Project Structure
[src/, tests/, ...]
## Code Style
[One real snippet]
## Testing Strategy
[Framework, levels, coverage expectations]
## Boundaries
Always: ...
Ask first: ...
Never: ...
```

## PLAN — Task entry format

```markdown
### Task N: [Title]
Depends on: [N-1 | none]
Done when: [command or test name passes]
Risk: [low | medium | high]
```

## BUILD — Doubt-driven (high stakes)

Before locking a non-trivial decision:

1. Write ARTIFACT (decision + alternatives + tradeoffs).
2. Run adversarial review in **read-only** external CLI if available.
3. Address blockers; document accepted risks.

## BUILD — Source-driven

1. Identify libraries/APIs touched.
2. Read official docs for current version.
3. Implement matching documented patterns; note doc URL if unusual.

## VERIFY — Debug triage (ordered)

1. Reproduce
2. Read full error (stack, line, env)
3. Bisect / `git bisect` if regression
4. Hypothesis → minimal experiment
5. Fix root cause
6. Regression test

## REVIEW — Severity labels

- **Blocker:** wrong behavior, security hole, data loss risk
- **Major:** missing tests, unclear API, performance regression
- **Minor:** naming, style (only if project convention violated)
- **Nit:** optional polish

## REVIEW — Security quick pass

- Input validated at boundaries
- No secrets in code/logs/commits
- AuthZ on protected actions
- Parameterized queries; encoded output (XSS)
- Dependencies scanned

## REVIEW — Performance quick pass

- Measure before optimizing
- N+1 queries, unbounded loops, large payloads
- Frontend: LCP/CLS if UI changed

## SHIP — Launch checklist (production)

- [ ] Feature flag or staged rollout
- [ ] Monitoring/alerts for new paths
- [ ] Rollback steps documented and tested
- [ ] Runbook for on-call
- [ ] Changelog / user comms if user-facing

## SHIP — Deprecation

1. Announce timeline
2. Add warnings/shims
3. Migrate consumers
4. Remove after sunset date
