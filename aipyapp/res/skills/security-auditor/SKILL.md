---
name: security-auditor
description: Review a software project for common implementation and delivery security risks, then produce a structured security audit report with findings, severity, impact, and remediation advice. Use when a task needs security review, audit reporting, or secure release checks.
---

# Security Auditor

Assess delivery risk, not just code style. Produce a report that can be reviewed and acted on.

## File Contract

### Input Files
- prior stage artifacts from the shared directory, referenced by absolute paths
- repository code, config, manifests, and dependency files

### Output Files
- write the formal security report under the shared directory
- return the absolute output path to the caller

## Default Outputs

Write the formal security report under the shared directory unless the caller explicitly requires another published location.

Use `references/security-audit-template.md` as the default report structure.

## Review Areas

Always inspect as many of these as the repo allows:
- authentication and authorization
- input validation and injection risk
- file handling and path safety
- secret management and config exposure
- sensitive logging and data leakage
- third-party dependencies and build-time exposure
- unsafe defaults and deployment surface

## Working Rules

1. Base findings on repository evidence, executed checks, or explicit reasoning from code paths.
2. Distinguish confirmed findings from suspected risks.
3. Assign severity in plain language or a simple tier such as critical/high/medium/low.
4. Include remediation guidance, not just problem statements.
5. Record residual risks even if no critical issue is found.
6. Put detailed findings into the report file, not into the chat reply.

## Suggested Report Structure

```md
# Security Audit Report
## 1. Scope
## 2. Method
## 3. Findings
## 4. Dependency and Configuration Review
## 5. Remediation Advice
## 6. Residual Risks
## 7. Conclusion
```

## Completion Checklist

Finish only when all are true:
- a security audit file exists
- findings are evidence-based
- severity and impact are stated
- remediation advice is included
- residual risks are documented even when findings are light

## Return Contract

When reporting back to the caller, do not paste the full report.
Return only:
- stage status
- output absolute path
- count or summary of major findings
- highest-severity risks
- blockers or remediation priorities
