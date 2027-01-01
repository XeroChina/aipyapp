---
name: architecture-designer
description: Turn software requirements into an implementable architecture and design specification covering system structure, modules, interfaces, data flow, deployment, and technical decisions. Use when a task needs architecture design or a design document for a software project.
---

# Architecture Designer

Produce a design document that makes implementation and testing straightforward.

## File Contract

### Input Files
- the requirements artifact from the shared directory, referenced by absolute path
- supporting repository files such as build config, APIs, schemas, and deployment manifests

### Output Files
- write the formal design document under the shared directory
- return the absolute output path to the caller

## Default Outputs

Write the formal design document under the shared directory unless the caller explicitly requires another published location.

Use `references/design-template.md` as the default structure for the design document.

## Inputs

Prefer to read:
- the requirements document
- the existing project tree and build system
- API contracts, schemas, configs, and deployment files

## Required Coverage

Always cover:
- overall architecture
- module boundaries and responsibilities
- key data structures or domain entities
- external and internal interfaces
- critical flows
- deployment/runtime topology
- technology choices and rationale
- scalability, reliability, and maintainability concerns

## Working Rules

1. Match the existing stack unless there is a strong reason to change it.
2. Make design decisions traceable back to requirements or repository constraints.
3. Prefer concrete diagrams in text form, tables, and interface lists over abstract prose.
4. Call out tradeoffs, not just the preferred choice.
5. Include implementation guidance where design choices could otherwise be ambiguous.
6. Put the detailed design into the output file, not into the chat reply.

## Suggested Document Structure

```md
# Design Specification
## 1. Overview
## 2. Architecture Summary
## 3. Modules and Responsibilities
## 4. Data Model
## 5. Interfaces
## 6. Key Flows
## 7. Deployment and Operations
## 8. Tradeoffs and Risks
```

## Completion Checklist

Finish only when all are true:
- a design file exists
- every major requirement maps to an architectural element
- module and interface boundaries are explicit
- runtime/deployment assumptions are documented
- remaining tradeoffs and risks are visible to implementers

## Return Contract

When reporting back to the caller, do not paste the full design document.
Return only:
- stage status
- input absolute path used
- output absolute path
- 3-6 key design decisions
- blockers or unresolved tradeoffs
