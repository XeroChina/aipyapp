---
name: task-retro-skill-creator
description: Turn a completed task into a reusable skill by extracting lessons learned, successful patterns, failure traps, and validation checks. Use when users ask for post-task retrospective, lessons-learned summary, or converting a workflow into a reusable skill.
metadata:
  template_env: AIPY_SKILLS_ROOT, AIPY_TASK_ID
---

# Task Retro Skill Creator

Turn one completed task into one reusable skill that can execute similar work with fewer retries and fewer mistakes.

## Trigger Examples

Use this skill when requests resemble:
- "Summarize what worked and make a skill from it."
- "We finally solved this; extract lessons and standardize the workflow."
- "Convert this painful debug process into a reusable skill."
- "Do a retro and package it as a project skill."
- "What went wrong? Create a skill so we don't repeat mistakes."
- "请对本次任务进行复盘，将工作流程打包为一个可复用的 Skill。"
- "把刚才这次任务总结成一个 skill 吧。"
- "按照 task-retro-skill-creator 的流程生成一个新的 skill。"

## Design Principles

Apply these principles during conversion:
- **Keep only reusable knowledge**; remove case-specific noise
- **Encode known failures** as explicit guardrails
- **Prefer deterministic checks** over vague quality language
- **Keep SKILL body concise**; avoid over-documentation
- **Add scripts only** when repeated command logic is error-prone

## Required Inputs

Collect these before writing:
- `task_title`: Short identifier for the completed task
- `task_goal`: What had to be achieved
- `final_outcome`: What worked in the end
- `successful_path`: Key steps that unlocked success (ordered)
- `failed_paths`: Dead ends, regressions, wrong assumptions, and symptoms
- `scripts_used`: Python/shell scripts that were critical to success (with paths)
- `environment_constraints`: Tooling, permissions, runtime, platform constraints
- `target_scope`: Output root path (default `${AIPY_SKILLS_ROOT}`)
- `skill_name`: Lower-hyphen name under 64 chars

If inputs are missing, infer only low-risk defaults and explicitly mark assumptions.

## Target Scope Resolution

Resolve output directory in this order:
1. If user explicitly provides a path, use it
2. Else use `${AIPY_SKILLS_ROOT}` if set
3. Else use `~/.aipyapp/skills/`

## Output Contract

Create one skill folder containing both `SKILL.md` and `manifest.json`:

```text
<target_scope>/<skill_name>/
  SKILL.md
  manifest.json
  scripts/      (optional, add if task had critical scripts)
    script1.py
    script2.sh
    README.md   (optional, only if multiple scripts need coordination)
```

Do not create extra documentation files such as `README.md`, `CHANGELOG.md`, or process notes.

### manifest.json

Write `manifest.json` next to `SKILL.md` with exactly these fields:

```json
{
  "name": "@local/<skill_name>",
  "display_name": "<concise Chinese friendly name, e.g. 抖音热搜爬取>",
  "version": "0.1.0",
  "description": "<same one-sentence description as the SKILL.md frontmatter>",
  "homepage": "",
  "keywords": ["skills", "user-generated"],
  "_meta": {
    "task_id": "${AIPY_TASK_ID}"
  }
}
```

Rules:
- `name` MUST use the `@local/` prefix plus the lower-hyphen `<skill_name>` (distinguishes user-created skills from marketplace-installed ones).
- `display_name` is for UI cards; keep it short and match the user's locale (e.g. Chinese for zh-CN users).
- `version` starts at `"0.1.0"` for every new skill.
- `description` duplicates the SKILL.md frontmatter `description` verbatim so the marketplace card and the LLM-visible listing stay in sync.
- `keywords` stays exactly `["skills", "user-generated"]` — do not add topic-specific tags.
- `_meta.task_id` copies the `${AIPY_TASK_ID}` value verbatim into the manifest — the runtime renders the placeholder to the current task id before you see this skill body, so the value shown in the template above is already the real id. Do not invent a new id or modify it. `_meta` is the extension system's metadata bag; put provenance fields here.

## Workflow

### Phase 1: Retro Capture

Compress the completed task into structured sections:

**Goal**: What was the objective?

**Constraints**: What bounded the solution (tools, permissions, runtime)?

**Winning sequence**: The smallest reliable steps that led to success

**Failure patterns**: Dead ends, wrong assumptions, misdiagnosed symptoms

**Non-obvious checks**: Validates that weren't obvious at start

Keep only reusable knowledge. Remove one-off incident details unless they represent a general trap.

### Phase 2: Reusability Extraction

Convert retrospective data into reusable units:

- **Trigger phrases**: What users might say that should activate this skill
- **Procedure**: Ordered steps with stop/go checks
- **Guardrails**: Prevent known failure modes
- **Scripts to bundle**: Python/shell scripts that were key to success
- **Validation**: Completion criteria

**Script Identification**: Look for scripts that:
- Were executed during the winning path
- Performed critical operations (parsing, validation, transformation)
- Would be error-prone to reimplement or copy-paste
- Have clear inputs and outputs

If repeated shell or parsing logic appears, prefer a script in `scripts/` over large inline instructions.

### Phase 3: Skill Definition

Write `SKILL.md` with:

1. **Frontmatter** (`name`, `description`) only
2. **Concise imperative instructions**
3. **Explicit required inputs**
4. **Deterministic workflow phases**
5. **Completion checklist**

Keep `description` trigger-rich so the skill can be selected correctly when matching user requests.

Example frontmatter:
```yaml
---
name: my-skill-name
description: Trigger-rich description that explains when to use this skill
---
```

Also write `manifest.json` in the same folder following the **manifest.json** schema defined in the Output Contract above. Keep the `description` identical to the SKILL.md frontmatter `description`.

### Phase 4: Script Packaging (Optional)

**Add `scripts/` when:**
- A Python/shell script was key to the winning path
- The script performs deterministic, repeatable operations
- The script has clear command-line arguments

**Script Requirements:**
- Must be executable (`chmod +x` for shell scripts)
- Must have clear usage (argparse, docstring, or --help)
- Must be self-contained or document dependencies
- Test with example arguments before bundling

**Documenting Scripts in SKILL.md:**

For each script, add a usage block in the appropriate workflow phase:

\`\`\`bash
# Script purpose (one line)
python3 scripts/<script_name>.py --required-arg <value> [--optional-arg <value>]

# What it does and when to use it
\`\`\`

**Example from book-writer skill:**

\`\`\`bash
# Merge chapter files into complete manuscript
python3 scripts/merge_book.py --chapters-dir <output_dir>/chapters --output <output_dir>/book.md --title "<title>" --expected-count <chapter_count>

# Merge in numeric chapter order and insert a generated table of contents.
# Fail fast if chapter indices are not contiguous.
\`\`\`

**Copying Scripts:**
- Copy scripts from the original task location to `<target_scope>/<skill_name>/scripts/`
- Preserve original file names
- Verify no hardcoded paths that break in new location
- Add a `README.md` in `scripts/` only if multiple scripts need coordination

### Phase 5: Quality Gate

Validate before handoff:
- Name matches folder name and follows `lower-hyphen` format
- Frontmatter has exactly `name` and `description`
- Body is concise and executable
- Workflow addresses both success path and known traps
- Completion checklist is measurable
- `manifest.json` sits next to `SKILL.md` with all required fields; `name` uses the `@local/` prefix; `description` matches the SKILL.md frontmatter

## Common Failure Modes to Encode

Capture and guard against at least these categories when present:

- **Incorrect preconditions**: Wrong path, env, permission, branch, dependencies
- **Hidden order dependency**: Steps run in wrong sequence
- **Ambiguous success criteria**: Looks done but not verifiable
- **Fragile manual parsing**: Copy/paste steps prone to error
- **Non-idempotent commands**: Corrupt state on rerun

For each guardrail, include:
- **Trigger signal**: What indicates the problem
- **Preventive action**: How to avoid it
- **Recovery action**: What to do if it happens

## Completion Checklist

Finish only when all are true:
- [ ] Skill captures the winning path from the original task
- [ ] At least 3 concrete failure traps encoded as guardrails (when available)
- [ ] Trigger description clearly states when to use the skill
- [ ] Generated files are in the requested target scope
- [ ] Critical scripts from original task are bundled in `scripts/` (if any)
- [ ] Script usage is documented with command examples in SKILL.md
- [ ] Scripts are tested and executable (if bundled)
- [ ] Frontmatter MUST contain `name` and `description`
- [ ] Body is imperative and concise
- [ ] `manifest.json` written next to `SKILL.md` with `@local/<skill_name>` name, matching description, and `_meta.task_id` set to the current task id

## Iteration Rule

After first real use, update the skill if any of these happen:
- Model repeats a known failed path
- A required input was missing or ambiguous
- Completion checklist passed but result quality was insufficient

When iterating, edit the existing skill instead of creating a new near-duplicate.

## Reference Examples

Study these skills for patterns:
- `tool-writer`: Converting domain knowledge into actionable instructions
- `book-writer`: Multi-phase workflow with clear checkpoints
- `survey`: Tool contract specification pattern
