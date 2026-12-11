#!/usr/bin/env bash
# Usage: ./run_narrative.sh PT09 [more run_v2 options]
# (2026-12-01) The DDx Narrative v2.9 note of one patient (modules.narrative.run_v2: one reason+write run, citation
# check and repair -> modules/narrative/output/v2/<PID>_<timestamp>/08_narrative_run1.md), then modules.narrative_link
# on that newest note (a record sentence behind every finding, the evidence tied to diagnostic criteria ->
# modules/narrative_link/output/final/<PID>/note.html). The link step runs only when the note step exited 0.
# Needs LLM_BACKEND (and the host's QWEN38_* variables) in the environment, as the other run_module*.sh do.
set -e
cd "$(dirname "$0")"
PID=$1; shift
uv run python -m modules.narrative.run_v2 "$PID" --runs 1 --check "$@"
uv run python -m modules.narrative_link.run "$PID"
