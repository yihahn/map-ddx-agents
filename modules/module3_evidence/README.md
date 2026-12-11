# module3_evidence — evidence linkage for Module 3

Adds four things to Module 3. Each was measured on real cases with Qwen3.8-27B, reasoning on (2026-11).
`INTEGRATE.md` says where each one connects.

| File | What it does | Measured |
|---|---|---|
| `record_judge.py` | Judges all criteria of one diagnosis against the whole record in one request, asked twice. A judgement stands only where the two runs agree and its quote is verbatim in the record. A refuted precondition or necessary criterion is re-examined for counter-evidence, twice, before it may decline. Also gives the workup lines (missing test per unsettled criterion, in category order) and the wording of a decline. | Evidence lines correct: 78 % of 100 with per-document judging, 90 % of 96 with this (2 patients). Decline-deciding refutations on 4 patients (15 lines): wrong declines 2 before, 0 after; 2 correct declines lost. Rerun on one patient: same declines, 95 % of 154 criteria the same at supported/refuted/unsettled. |
| `standard_name.py` | When the criteria search finds nothing under a diagnosis's own name: proposes the standard disease name (two runs agree, exact MONDO or SNOMED CT term), repeats the search under it, and checks that the criteria found fit the diagnosis. | 50 of 201 diagnoses had no criteria; 23 of the 50 got usable criteria this way. Fit check on 32 unseen pairs: 12 of 15 wrong criteria sets rejected, 2 accepted, 11 of 12 right sets accepted. Because of the 2, these criteria support, rank and give workup lines but never decline a diagnosis and never mark it supported. |
| `case_profile.py` | For a diagnosis still without usable criteria: a feature profile from published case reports (PMC full text when at least two reports are served, PubMed abstracts otherwise), each feature with the reports and a verbatim quote; then each feature judged against the record. Profiles are stored by diagnosis name and reused. Runs after the report; never declines. | 18 of 20 diagnoses got a profile (2 have no case report). Record lines correct: 84 % from full text (79 lines), 76 % from abstracts (46 lines). Positive control: 23 of 23 lines correct. |
| `llm_call.py` | One structured request to the host named by `LLM_BACKEND`; waits for the host to have room. | |
| `prompts/` | The nine prompts, as measured. Changing one voids the numbers above. | |
| `run.py` | Stand-alone check: `uv run python -m modules.module3_evidence.run <PID>` judges the criteria of the patient's newest Module 3 run against the whole record and writes `output/<PID>/`. `python -m modules.module3_evidence.case_profile <PID>` does the same for the case-report step. | |

## Cost

- Record judging: two requests per diagnosis with the whole record in each, plus two per decline-deciding
  refutation. About 13 minutes per diagnosis on a shared host with eight requests in flight.
- Standard-name search: one minute for the name, then the cost of an ordinary criteria search.
- Case-report profile (off unless `MODULE3_CASE_PROFILES=on`): about 2.2 request-hours for a new diagnosis (78 minutes of wall time with four at once),
  16 minutes when the profile is already stored. 80 % of the cost does not depend on the patient.

## Limits

- Correctness was read by one reviewer, with a clinician ruling the ambiguous lines; the samples are small
  (2 patients for linkage accuracy, 4 for declines, 6 for profiles).
- The functions were checked stand-alone and not yet inside a full graph run. A fresh Claude Code session connected
  all five points from `INTEGRATE.md` alone in a copy of the repository (8 files, about 280 lines) and its changes
  passed compile, import and synthetic-data checks in two rounds; with the switches off the subgraph's output
  equalled the committed code's. A run on a real patient through the graph is still to be done.
- Requests are sent on the client of `get_llm()` directly and are not traced in Langfuse, as collapse's are not.
- A refuted precondition or necessary criterion whose counter-evidence check failed to run is left unconfirmed
  (`refutation_unchecked`) and reported in `run_errors`: it does not decline.
- A profile lists common findings as well as telling ones; its most useful lines are exposures and the tests that
  established the diagnosis in the reports.
- A record longer than the model's context raises `RecordTooLong`; the caller keeps its per-document method.
- `output/` is patient-derived and must never be committed. `embeddings/case_profiles/` holds literature only.
