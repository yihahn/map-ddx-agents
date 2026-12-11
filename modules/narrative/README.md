# DDx Narrative v2.9 (frozen 2026-11-13)

From one patient's pipeline report — the vignette, every record document, and Module 3's candidates with their
criteria and evidence lines — writes a Korean bedside note in 개조식: key findings, the top three diagnoses argued,
ranks 4 to 10 in one or two points each, and management cautions. Every line that states a fact carries footnotes
that link to the quoted place in the record. A citation check and a repair pass follow. Model: Qwen3.8-27B,
reasoning on. `INTEGRATE.md` says how to run it after the report.

| File | What it does |
|---|---|
| `input_v2.py` | Builds the full input from the report HTML (`preprocess.load_report`): ids for documents (D#), candidates (C#), declined (X#) and evidence lines (E#). No model. |
| `prompts_v2.py` | The reason rules and the write rules, `PROMPT_VERSION = "v2.9"`, with the history of every change. Also the two control prompts of the comparison experiment. |
| `passes_v2.py` | Reason pass (one structured ranking of up to ten candidates with cited evidence) and write pass (the note), with the format checks that trigger a new attempt. |
| `run_v2.py` | Entry point. `--runs N` independent reason+write runs, `--check` adds the citation check and repair. |
| `verify_v2.py` | Citation check: for each cited line, a rule layer (numbers no cited source contains) and a model layer (two quick passes, a third with reasoning for any doubt). |
| `repair_v2.py` | Repairs the lines the check did not mark supported: adds the source that holds the value, or rewrites the one line against the record, or marks it 확인 필요. |
| `render_v2.py` | Footnotes, the note's HTML page and the record page it links into. |
| `llm_call.py` | The model requests of this folder (timeout and thinking switch per call), so no shared file needs a change. |
| `preprocess.py` | Reads the report HTML. `passes.py`, `prompts.py`, `run.py` are the first version (six prose paragraphs) and are not used by v2. |
| `control_v2.py`, `review_v2.py`, `summary_v2.py`, `three_arms_html.py` | The comparison experiment: notes written from the record alone, the blind review pages, the summary table. |

## Measured (8 patients, one run each, 2026-11-13/14)

- Note: 2,262 characters and 20 footnotes on average.
- Citation check: of 168 cited lines 150 supported, 17 partly, 1 unsupported.
- Time per patient: 3,190 s to reason and write, 3,270 s to check and repair.
- Against notes written by the same model from the record alone in the same form (`control_v2`, "format" arm):
  those took about half the time, their cited lines checked as well (148 supported, 14 partly, 0 unsupported of
  162), and a reading that was not blind did not find the pipeline's notes better; the blind review is still
  open. What the pipeline input adds is the link from a line to the evidence line of a criterion (E#) and more to
  say about ranks 4 to 10. Its candidate list also brings in names the record alone would not raise.

Re-run on one patient with the files of this folder as delivered, on another host (2026-11-23): every stage
completed; of 20 cited lines 19 supported and 1 partly, which the repair corrected.

## Limits

- The style example the write pass reads is one clinician-approved note of a real patient: a local file, never
  committed (`INTEGRATE.md`). That patient is never a generation target.
- The prompts were tuned on five patients and frozen before three hold-out patients were run once.
- `prompts_v2.py` still says that a refuted necessary or precondition criterion "excludes" a candidate, and the
  input heads the declined list with "a criterion the record refuted". Module 3's decline note now says a decline
  is not a medical exclusion; rewording these is the prompt owner's decision and changes the version.
- A whole-record request with a long answer can take 30 to 50 minutes. `output/` is patient-derived.
