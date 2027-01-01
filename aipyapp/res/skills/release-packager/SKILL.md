---
name: release-packager
description: Build and package a software project into runnable delivery artifacts such as binaries, executables, archives, app bundles, or container images, then write a release or delivery report. Use when a task needs packaging, build outputs, release assembly, or delivery instructions.
---

# Release Packager

The goal is a real delivery artifact, not just source code completion.

## File Contract

### Input Files
- prior stage artifacts from the shared directory, referenced by absolute paths
- repository build scripts, manifests, CI files, and packaging config

### Output Files
- formal release report under the shared directory
- delivery artifacts under the shared directory
- return absolute paths to the caller

## Default Outputs

Produce build artifacts and a formal release report under the shared directory unless the caller explicitly requires another published location.

Use `references/delivery-template.md` as the default release or delivery report template.

Common shared-directory artifact layouts include a `docs/` area for reports and a `dist/` area for packaged outputs.

## Inputs

Prefer to read:
- build scripts
- package manifests
- Docker or CI config
- README and deployment docs

## Python Packaging Policy

For Python projects, use a single packaging route to reduce tool sprawl and build variance:
- use `PyInstaller`
- do not introduce alternative executable packagers in the default workflow

When packaging Python applications:
- prefer validating the real entry-point files before packaging
- prefer packaging on the target OS
- treat Windows executable packaging as a platform-specific build, not a cross-platform output

### Windows EXE Guidance

For Windows targets:
- build the executable on Windows
- prefer `onedir` first for debugging and dependency validation
- only attempt `onefile` after the `onedir` build runs correctly
- explicitly include resource files, config files, templates, icons, and hidden imports when needed
- record antivirus false-positive risk and code-signing status as delivery caveats

### Recommended PyInstaller Flow

For a Python CLI or app, prefer this sequence:
1. confirm the real Python entry file runs correctly
2. create a `PyInstaller` `onedir` build
3. validate the packaged output on the target platform
4. if needed, create a `onefile` build
5. document any hidden imports, data files, runtime flags, and Windows-specific caveats

Example command patterns:

```bash
pyinstaller --noconfirm --clean --name app_name path/to/main.py
pyinstaller --noconfirm --clean --onedir --name app_name path/to/main.py
pyinstaller --noconfirm --clean --onefile --name app_name path/to/main.py
```

On Windows, if the program is a console tool, keep console output enabled during initial validation.
Only switch to windowed/no-console mode after behavior is confirmed.

## Working Rules

1. Reuse the repo's existing build and packaging flow if it exists.
2. If no packaging flow exists, create the smallest practical one for the current stack.
3. Record exact build commands, artifact paths, and runtime commands.
4. If packaging cannot complete, report the blocker precisely and leave the project closer to shippable.
5. Include platform assumptions such as OS, architecture, runtime, or container base.
6. Put detailed build notes into the report file, not into the chat reply.
7. For Python projects, use `PyInstaller` as the only recommended executable packaging tool in the default workflow.
8. For Windows Python executables, prefer `onedir` validation before `onefile`.

## Suggested Report Structure

```md
# Release / Delivery Report
## 1. Target Artifact
## 2. Build Environment
## 3. Build Commands
## 4. Artifact Output
## 5. Run Instructions
## 6. Known Limitations
```

## Completion Checklist

Finish only when all are true:
- packaging was attempted
- build commands are documented
- artifact paths or blockers are explicit
- runtime instructions are included

## Return Contract

When reporting back to the caller, do not paste the full release report.
Return only:
- stage status
- output report absolute path
- artifact absolute path or blocker
- build result summary
- run instruction summary
