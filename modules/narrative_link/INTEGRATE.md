# Running `modules/narrative_link/` after a DDx Narrative v2.9 note

## What it needs

- `modules/narrative/` (DDx Narrative v2.9, delivered earlier) and one finished run of the patient made with
  `--check`: `modules/narrative/output/v2/<PID>_<timestamp>/` holding `02_reason_run1.json` and
  `08_narrative_run1.md`, and the input that run was written from,
  `modules/narrative/output/inputs_v2/<PID>_input.json`. Nothing is imported from that folder; its files are read.
- `modules/module3_evidence/` (delivered earlier): `record_judge.py` judges the criteria, and `llm_call.py` reads
  the host's load. It does not have to be connected to Module 3's graph for this folder to run.
- `modules/backends.py` and `modules/module3_deterministic/llm.py` (`get_llm`). Packages: `openai`, `httpx`,
  `pydantic`.
- The record under `pending_diag/data/<PID>/<YYYYMMDD>/`.
- `modules/narrative_link/output/` in `.gitignore`.

Do not change the prompts (`RULES` in `recite.py`; `LINK_RULES`, `PHRASE_RULES`, `ROLE_RULES`, `DIRECTION_RULES`
in `criteria_link.py`): a change is a new version to be measured. `README.md` says what each file does, what the
code decides beside the prompts, what was measured and the limits.

## Run

```bash
LLM_BACKEND=<host> uv run python -m modules.narrative_link.run <PID> [<PID> ...]
```

- Works on the patient's newest v2.9 run that has `08_narrative_run1.md`. `--run-dir <folder name>` (one patient)
  picks another run under `modules/narrative/output/v2/`.
- Writes under `modules/narrative_link/output/`: `judgement/<PID>.json` (step 1), `qwen/<PID>/recited.md` and
  `recited.json` (step 2), `criteria/<PID>/note_B.md`, `link.json`, `tags.json` (step 3), and
  `final/<PID>/note.md`, `note.html`, `record.html` with `final/index.html` (step 4; `note.html` is the one to read).
- Every model answer is kept (`calls*.jsonl`, one file per candidate under `judgement/<PID>/`): a second run asks
  only what is missing, so an interrupted run is continued by running the same command again. `CACHE_ONLY=1` writes
  the outputs again from the kept answers without contacting a host.
- A step can be run alone: `python -m modules.narrative_link.judge <PID>`, `.recite <PID>`, `.criteria_link <PID>`,
  `.assemble <PID>`, in that order.
- Load: `llm.py` counts this process's own requests and admits up to sixteen while the host's KV cache is under
  50 % (six under 70 %, four under 85 %), never more than the host's `concurrency` in `backends.py`. On a host
  shared with others lower the first number of `KV_STEPS`. Step 1 sends the whole record in each request.

## Connect

Call the command above for a patient once its v2.9 note is written (`modules.narrative.run_v2 <PID> --runs 1
--check`), from the batch script or by hand. Nothing else imports this folder.

Step 1 judges the criteria by itself. If Module 3 already writes whole-record rows for every candidate (the
evidence package connected to its graph), `judge.py` is the one place to change: write
`output/judgement/<PID>.json` from those rows instead — a list of `{"id", "name", "rows"}` per candidate, the rows
as `record_judge.judge_candidate` returns them — and leave the other steps as they are.

## Check

One patient end to end:

- the run prints, for step 2, a line of counts in which `facts_with_sentence` equals `facts` or the difference is
  the number of findings marked `(확인 필요)`, and `model_errors` is 0 or small;
- `output/final/<PID>/note.md` has, in each top-three block, the lines 근거(기준), 근거(기준 밖) where there is one, 반대
  where the note had one, 검사, 판단, and no 기전 line;
- in `note.html` a footnote's sentence opens `record.html` at that line, highlighted, and a tag with a dotted
  underline shows its criterion and judgement on hover;
- running the same command a second time asks only what failed the first time and, when nothing failed, sends no
  request and leaves `note.md` unchanged.

Everything under `output/` carries patient text: local only.
