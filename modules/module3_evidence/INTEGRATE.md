# Connecting `modules/module3_evidence/` to Module 3

## What this folder needs from the project

- `modules/backends.py`, `modules/throttle.py`, `modules/module3_deterministic/llm.py` (`get_llm`),
  `criteria_ddx.py` and `ddxcriteria_sources.py`: the branch that has the v3 criteria search has all of them.
  Points 4 and 5 name the report page and the Narrative input; where a tree has neither, skip that part and say so.
- `pending_diag/data/<PID>/<YYYYMMDD>/<file>`: the record, read whole by `record_judge.documents_of`.
- `data_prep/mondo.json`, and `modules/module3_deterministic/snomed.py` with the SNOMED CT extract
  `data_prep/snomed_*.csv`. The bundle carries `snomed.py` and `data_prep/extract_snomed_disorders.py` (the same
  files as on `origin/hahnyi/work`); the extract itself is licensed content and is built locally: put the SNOMED CT
  International RF2 release zip in `data_prep/` and run `python extract_snomed_disorders.py` there. Never commit the
  zip or the CSVs. Without the extract the standard-name step validates against MONDO only and finds fewer names;
  with neither ontology it proposes nothing.
- `embeddings/case_profiles/` is created by the case-report step (literature only, not tracked).

Do not edit the files in this folder or its `prompts/`: the prompts are the ones that were measured (`README.md`
has the numbers, the cost per diagnosis and the known limits). Every model request goes through `get_llm()` to the host named by `LLM_BACKEND` and waits for
that host to have room (`llm_call.py`), so the graph's concurrency setting needs no change;
`MODULE3_VERIFIER_BACKEND` does not apply to these requests. Add `modules/module3_evidence/output/` to `.gitignore`.
In `spec_docs/module3_deterministic.md` and `spec_docs/schema_examples.md` add a section for these changes; leave
the rest of the spec as it is.

Connect it at the five points below. Each has an environment switch; with the switch off the code path of today
must run unchanged.

## 1. Judge criteria against the whole record — `verify_with_emr`

Switch `MODULE3_VERIFIER`: `whole_record` (default) or `per_document` (today's walk over ranked documents).

```python
from ..module3_evidence import record_judge

rows = record_judge.judge_candidate(ddx_item.diagnosis_name, criteria, record_judge.documents_of(patient_id))
```

- `criteria` is the node's own `list[Criterion]`. One row comes back per criterion, in the same order.
- Build each `AttributedVerification` from `record_judge.as_pipeline_fields(row)` and set `history` to the document
  ids in `row["evidence"]`. `judgement` is already one of supported, refuted, unconfirmed, not_applicable, so
  `determine_status` and the ranking are not touched.
- Keep the rows in the branch state under a new key `record_rows`, declared on `DDxVerificationState` (LangGraph
  drops an undeclared key), and put each row whole into the verification log under `rows`, with
  `verifier: "whole_record"`. The log's existing keys stay: every document id of the record as the documents
  supplied, and one history step for the single read of the whole record.
- A row whose `run_errors` is not empty lost a run, an answer or its counter-evidence check to a failed request:
  add one line per diagnosis to the branch errors with the distinct error texts.
- On `record_judge.RecordTooLong` run the existing per-document code for that diagnosis and note the fallback in
  the diagnosis's branch file.
- On this path do not call `_recheck_refutations` and do not apply `refute_requires`: the two-run agreement, the
  verbatim-quote check and the counter-evidence check inside `judge_candidate` replace them.

## 2. Workup lines — `build_workup_gap`

No switch of its own: when the branch state holds `record_rows`, build the gaps from
`record_judge.workup_lines(rows)` with no model call — `missing_item` = `line["test"]`, `criterion` =
`line["criterion"]`, `recommended_action` = `f"Obtain: {line['test']}"`, and a new optional field `category` on
`schema.WorkupGap` = `line["category"]`. Keep the order returned: within a diagnosis, the test that would confirm
it comes first. Only a criterion that lacks a test result gives a line; one the record does not address, or on
which the two runs disagreed, gives none.

## 3. Search again under a standard name — `_fetch_web_criteria`

Switch `MODULE3_STANDARD_NAME`: `on` (default) or `off`. Only on the `ddx` source, and only when the search under
the diagnosis's own name left the criteria list empty (a failed search included):

```python
from ..module3_evidence import standard_name

alt = standard_name.search_under_standard_name(
    ddx_item.diagnosis_name, standard_name.patient_line(vignette), criteria_ddx.find_criteria, trail=sites)
```

- `vignette` is the patient's vignette text (the file `_rank_final` reads); pass it to each branch in the `Send`
  payload under a declared key `verify_vignette`.
- A missing vignette file gives `""`. Wrap the call so that a failure leaves the diagnosis without criteria and
  is recorded in the criteria log as `standard_name: {"error": ...}`.
- `alt` is `None` when no standard name stands. Otherwise put `alt` whole into the criteria log under the key
  `standard_name`, and when `alt["criteria"]` is not empty build the `Criterion` list from it (`text`, `category`,
  `scope`, `item_id`, `checkable_by`, `refute_requires`) with `source_doc=alt["source_doc"]` and no rules.
- The diagnosis keeps its own name everywhere. These criteria support, rank and give workup lines; they never
  decline the diagnosis and never mark it supported — the clinician's decision. `alt["criteria"]` already carries
  the categories that make it so; use them as given.

## 4. What a decline means

Switch `MODULE3_DECLINE_NOTE`: `on` (default) or `off`. Wherever your code lists declined diagnoses for a reader —
the report page's declined section, the Narrative input's heading of its declined list — say once, under the
section's heading, `record_judge.DECLINE_NOTE_KO` (Korean pages) or `DECLINE_NOTE_EN`, in place of the description
each declined diagnosis carries now. A line that says a diagnosis was declined through its parent stays. The
decline rule itself does not change. If a prompt of the Narrative step says a refuted criterion "excludes" a candidate,
leave it and tell the user: rewording a prompt is their decision.

## 5. Case-report profiles — after the run

Switch `MODULE3_CASE_PROFILES`: `off` (default) or `on`; skip it also whenever the run was given `--limit`. It is
off by default because a diagnosis met for the first time costs about two request-hours. Not part of the graph. After `module3_app.invoke` has returned and the run's files are written, for
the diagnoses whose criteria list is still empty, in final rank order:

```python
from ..module3_evidence import case_profile, record_judge

results = case_profile.run_patient(patient_id, names, record_judge.documents_of(patient_id))
```

Write `results` to `<run_dir>/09_case_profiles.json` (`[]` when no diagnosis qualifies) and show them in the report
as their own section when there are any, with
`case_profile.markdown(patient_id, results)` as the model for the text. Profiles are kept by diagnosis name and
reused: a new diagnosis costs about two request-hours, a known one two requests.

## Check

Without a model server: every changed file compiles and imports; with `MODULE3_VERIFIER=per_document` and
`MODULE3_STANDARD_NAME=off` the subgraph's outputs equal today's (the gap rows gain `category: null`, nothing else). With one patient: every criterion has a judgement; each refuted precondition or necessary
criterion has `counter` with two runs; within each diagnosis the gaps are in category order; a diagnosis the
search found nothing for has `standard_name` in its criteria log, and with `MODULE3_CASE_PROFILES=on` a case-report
profile when it still has no criteria. The stand-alone check
`uv run python -m modules.module3_evidence.run <PID>` judges the newest run's criteria without touching the graph.
Outputs and logs are patient-derived: never commit them.
