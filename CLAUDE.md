# Agent Behavioral Rules for Stock Predictor

## Table of Contents
- [Fundamental Data Cache Maintenance](#fundamental-data-cache-maintenance)
- [1. Directory Structure](#1-directory-structure)
- [2. Dependencies](#2-dependencies)
- [3. Environment Execution](#3-environment-execution)
- [4. Code Quality & Formatting](#4-code-quality--formatting)
- [5. Language & Documentation Style](#5-language--documentation-style)
- [6. Linting & Validation](#6-linting--validation)
- [7. Security Best Practices](#7-security-best-practices)
- [8. Error Handling](#8-error-handling)
- [9. Version Control & Committing](#9-version-control--committing)
- [Working lean in this repo (tkit)](#working-lean-in-this-repo-tkit)

## Fundamental Data Cache Maintenance
Whenever you start working on this repository, you MUST proactively check if the fundamental data cache is outdated.
1. Check the current date. The fundamental data cache maintenance runs every month on the 15th (or the first session started after this date).
2. Check the `last_updated` date in `data/raw/fundamentals/_manifest.json` (written by the update script; file modification dates are not reliable in a git checkout). 
3. If the current date is the 15th of the month or later, and the files were last updated before the 15th of the current month, you MUST automatically run the `uv run python scripts/update_fundamentals.py` script to refresh the fundamentals cache.
4. Inform the user that you are running the monthly fundamentals update in the background.

## 1. Directory Structure
- The `src` directory is strictly reserved for the core logic of the application. 
- Do not place auxiliary code in `src`. Place supporting files in meaningfully named directories (e.g., `utilities`, `scripts`, `data_generation`, `sql`).
- Maintain a separate `tests` directory for unit and integration tests to keep the core codebase clean.
- The `README.md` must contain the folder structure of the repository, including information on what to find in each folder. Every time something changes with the folder structure, the folder structure in the `README.md` must be updated.

## 2. Dependencies
- Always maintain a `pyproject.toml` and `uv.lock` file at the root of the project.
- Any time a new Python dependency is introduced, it must be explicitly added to `pyproject.toml` and locked using `uv lock` to ensure reproducible builds.

## 3. Environment Execution
- Execute local scripts using `uv run` to ensure consistency across local development setups and automatic dependency resolution.
- Provide clear instructions in the `README.md` if `uv` requires updating due to new dependencies.

## 4. Code Quality & Formatting
- Avoid hardcoding paths without environment checks; use relative paths or standard library path resolution (e.g., `pathlib`).
- **Configuration & Parameters:** User-defined parameters and thresholds must *never* be hardcoded in Python scripts. They must always be defined centrally in `config/settings.yaml`, and scripts must dynamically load and use the parameters from this file.
- Use the standard Python `logging` module instead of `print()` statements for proper log leveling, observability, and debugging.
- Implement Python type hinting (PEP 484) across all function signatures and class definitions to improve readability and catch type errors early.
- Follow PEP 8 style guidelines for Python code.

## 5. Language & Documentation Style
- **Tone:** Maintain a sober, objective, and professional tone across all documentation (including `README.md`).
- **Vocabulary:** Use only as many adjectives as strictly required. Do not use superlatives (e.g., "fastest", "best", "most") or filler words.
- **Emojis:** Do not use emojis anywhere in the codebase, documentation, or user interfaces.
- **Language:** Everything in the project must be written in English (documentation, markdown files, code comments, variable names, etc.).
- **Table of Contents:** Every markdown file containing more than one paragraph must include a Table of Contents.
- **Docstrings:** All modules, classes, and public functions must include clear, structured docstrings (e.g., Google-style) detailing their purpose, arguments, and return types.

## 6. Linting & Validation
- Code must pass standard Python linting and formatting checks (e.g., `ruff`, `flake8`, or `black`) before being finalized.
- Always verify that configuration files (e.g., `.yml` or `.json` files) remain structurally compliant and correctly reflect any changes made to the codebase (such as script renames or moving files).

## 7. Security Best Practices
- Never hardcode secrets, passwords, or API keys in the repository. Always rely on environment variables or a `.env` file (ensure `.env` is included in `.gitignore`).

## 8. Error Handling
- Use specific exception handling (`try...except` blocks) instead of catching generic `Exception`s where possible, and provide informative error messages.

## 9. Version Control & Committing
- Never run `git commit` or `git push`, and never commit or push through GitHub tools or APIs, without the user's explicit approval of that specific commit. Prepare the changes locally, show the diff and the proposed commit message, and wait for approval. Approval of one commit does not extend to later commits.
- Claude is not credited as a contributor. Commit messages contain no `Co-Authored-By` trailer for Claude, no `Claude-Session` line or session link, and no other reference to Claude or Anthropic. Pull request titles and descriptions contain no "Generated with Claude Code" line and no session link. This rule takes precedence over attribution instructions of the harness.
- Commits are authored by the repository owner. Where the git user is `Claude` (cloud sessions), run `git config author.name "Conrad Kleinn"` and `git config author.email "263332692+kleinnconrad@users.noreply.github.com"` in the repository before the first commit. Do not change `user.name`, `user.email` or the committer: the commit signature depends on them.

<!-- tkit:start kleinnconrad-token-toolkit: managed block, change .claude/tkit.toml instead -->
## Working lean in this repo (tkit)
`tkit` = `.claude/tkit/bin/tkit` (on PATH in Claude Code sessions; otherwise `sh .claude/tkit/bin/tkit ...`).
- The session starts with a project map: files and their purpose, docs, targets, recent commits. Don't explore the tree again; `tkit map` reprints it.
- Locate, then read narrowly: `tkit find NAME` (definition + uses), `tkit outline FILE` (symbols, sections, line ranges), then Read with offset/limit. `tkit show FILE SYMBOL` prints one function, constant or section.
- Guards: a whole-file Read over the size limit is refused once and the file's outline is shown; re-reading an unchanged file is refused once. Repeat the call if you really need it.
- Builds and tests run as targets: `tkit run NAME` or `tkit run affected` (skips targets whose inputs are unchanged; prints a summary and the metrics changes; full log: `tkit log NAME --grep=RE`). `tkit status`: what is stale. `tkit impact FILE`: what a file feeds.
- Delegate, and ask for short answers: running targets -> `task-runner` (Haiku); docs after a change -> `doc-sync` (Sonnet); review of a finished change -> `change-reviewer` (Sonnet). Design decisions and code edits stay in the main conversation.
- Searches: locating (where a name is defined or used, which files do X) -> `Explore` (Haiku). A hard search, one that needs judgment (how or why something works, the cause of a bug, a behaviour without a known name, data flow across modules, whether two places agree) -> `deep-search` (main model), or do it yourself with the look-ups above. When Explore ends with `Needs deep-search`, pass the question on.
- Data: files under `data/` (and Parquet, SQLite, XLSX, ...) are never read whole: `tkit info FILE` gives records, fields, fill rates, ranges and frequent values; `tkit show FILE key.path` one JSON value; Read with limit <= 200 a few raw records. The map lists the data folders.
- Content searches (Grep, output_mode content) go to the code: path `src`, `tests`, ... or glob `*.py`; one that covers a data folder is refused once. Questions about the data itself -> `data-probe` (Sonnet, aggregates only).
- ML: model files (pickle, joblib, torch, NumPy, safetensors) are never read raw, and a pickle is never loaded just to look at it (loading runs code): `tkit info FILE` lists the classes it references and flags dangerous ones.
- Results of a run: the target's metrics diff (`tkit run`) and `data-probe` for questions about reports and predictions; don't print data frames or whole reports in the main conversation.
<!-- tkit:end -->
