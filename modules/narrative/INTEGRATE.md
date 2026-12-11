# Running `modules/narrative/` (DDx Narrative v2.9) after the pipeline report

## What it needs

- `modules/backends.py` and `modules/throttle.py`, nothing else from the project. Packages: `langchain_openai`,
  `openai`, `httpx`, `pydantic`.
- The pipeline report HTML of the patient: `<PID>_pipeline_report*.html` in `reports/report_v7_1031/`, or in the
  folder named by `NARRATIVE_REPORTS_DIR`. `preprocess.load_report` reads the report's `window.__DATA__`
  (vignette, EMR documents, final and declined candidates with criteria, categories, evidence, routes, gaps). If
  the report's data has changed shape, that function is the one place to adapt.
- The style example `modules/narrative/output/style_example_PT07_brief.md`. It is patient-derived and travels in a
  separate local bundle, `narrative_style_example_LOCAL_ONLY.tar.gz`: extract it at the project root and never
  commit it. Without it the write pass stops.
- `modules/narrative/output/` in `.gitignore`.

Do not change `prompts_v2.py`: the rules are frozen at v2.9, and any change is a new version to be measured.
`README.md` says what each file does (three are the first version and four the comparison experiment; the run
below uses neither group), how long a patient takes and the known limits.

## Run

```bash
LLM_BACKEND=<host> uv run python -m modules.narrative.run_v2 <PID> --runs 1 --check
```

- Writes `modules/narrative/output/v2/<PID>_<timestamp>/`: `01_input.txt`, `02_reason_run1.json`,
  `03_narrative_run1.md` and `.html`, `04_checks.json`, `06_citation_check_run1.json`, `07_repair_run1.json`,
  `08_narrative_run1.md` and `.html` (the repaired note; this is the one to read), `<PID>_record.html`.
- `--runs 2` writes two independent notes. `--run-dir DIR` reuses the reason runs of a folder and rewrites the
  prose. `--only-run N --run-dir DIR` redoes one run that failed under server load.
- The reason and write requests carry the whole record: keep at most four of them in flight on one host, and do
  not start a patient while the host's KV cache is above 45 %. The citation check sends short requests, as many
  at once as the host's `concurrency` in `backends.py`, twelve at most.

## Connect

Call the command above for each patient once its report is written, from the batch script or by hand. Nothing in
Module 3 imports this folder and it imports nothing from Module 3.

## Check

One patient end to end: the eight files above exist, `04_checks.json` lists no problem that stopped the run,
the summary printed by the citation check shows no unsupported line left after repair, and the footnote links in
`08_narrative_run1.html` open `<PID>_record.html` at the quoted line. Everything under `output/` carries patient
text: local only.
