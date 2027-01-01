#!/bin/bash
# Validates full-engineering-workflow skill structure for local debugging.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKILL_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SKILL_MD="$SKILL_DIR/SKILL.md"

echo "Validating: $SKILL_DIR" >&2

fail() {
  echo "FAIL: $1" >&2
  exit 1
}

pass() {
  echo "OK: $1" >&2
}

[[ -f "$SKILL_MD" ]] || fail "SKILL.md missing"

# Frontmatter: name and description
grep -q '^name: full-engineering-workflow$' "$SKILL_MD" || fail "frontmatter name mismatch"
grep -q '^description:' "$SKILL_MD" || fail "frontmatter description missing"
# Check only the description field for 'Use when' (not entire file)
DESCRIPTION_FIELD=$(sed -n '/^description:/p' "$SKILL_MD" | head -1)
echo "$DESCRIPTION_FIELD" | grep -qi 'use when' || fail "description should include 'Use when' triggers"

# Line count (skill-anatomy / create-skill: prefer <500)
LINE_COUNT=$(wc -l < "$SKILL_MD" | tr -d ' ')
if [[ "$LINE_COUNT" -gt 500 ]]; then
  fail "SKILL.md has $LINE_COUNT lines (max 500 recommended)"
fi
pass "SKILL.md line count: $LINE_COUNT"

# Required sections
for section in "Phase Router" "DEFINE" "PLAN" "BUILD" "VERIFY" "REVIEW" "SHIP" "Verification"; do
  grep -q "$section" "$SKILL_MD" || fail "missing section: $section"
done
pass "core sections present"

# Supporting files
[[ -f "$SKILL_DIR/phases-reference.md" ]] || fail "phases-reference.md missing"
[[ -f "$SKILL_DIR/DEBUG.md" ]] || fail "DEBUG.md missing"
pass "supporting files present"

# Description length (Cursor: max 1024 chars for description field)
DESC_LINE=$(grep '^description:' "$SKILL_MD" | head -1)
DESC_LEN=${#DESC_LINE}
if [[ "$DESC_LEN" -gt 1024 ]]; then
  fail "description line too long ($DESC_LEN chars)"
fi
pass "description length OK"

echo "" >&2
echo "All checks passed." >&2
echo "{\"skill\":\"full-engineering-workflow\",\"lines\":$LINE_COUNT,\"status\":\"ok\"}"
