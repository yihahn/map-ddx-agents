# narrative_link — record sentences and criteria behind a DDx Narrative v2.9 note

Takes a finished DDx Narrative v2.9 note (`modules/narrative/`, file `08_narrative_run1.md`) and, without changing
its wording, ties it to the record and to the diagnostic criteria:

1. every finding of a cited line gets the record sentences that state it (v2.9 cites whole documents at the end of
   a line);
2. the evidence of each ranked diagnosis is sorted into three lines — 근거(기준): a criterion judged met,
   근거(기준 밖): a finding no criterion asks about, 반대 — each criterion-linked item tagged with the criterion's
   category;
3. the result is one note per patient as Markdown and as an HTML page whose footnotes open the record at the quoted
   line and whose tags show the criterion and its judgement.

Model: Qwen3.8-27B, reasoning on. `INTEGRATE.md` says what the folder needs and how to run it.

| File | What it does |
|---|---|
| `run.py` | Entry point: the four steps below for each patient. |
| `judge.py` | Step 1. Judges the criteria of the candidates behind the note's ranked diagnoses against the whole record, with `modules/module3_evidence/record_judge.py` (two runs, verbatim quote check, counter-evidence check). |
| `recite.py` | Step 2. Splits each cited line into findings and attaches record sentences: a rule fixes the sentence of a value that only one sentence holds, then the model is asked twice (a third time when the answers differ). Holds the prompt `RULES` and `Calls`, the on-disk store of every model answer. |
| `criteria_link.py` | Step 3. Matches findings to judged criteria (`LINK_RULES`), asks what each criterion row means for the diagnosis when met (`DIRECTION_RULES`), separates plans and points against from support (`ROLE_RULES`), writes a short item for a met criterion the note did not mention (`PHRASE_RULES`), and writes the ranked blocks again. |
| `assemble.py` | Step 4. Puts the note together and writes `note.md`, `note.html`, `record.html`. No model. |
| `llm.py` | The model request of this folder and the count of our own requests in flight (`Slots`). |

The five prompts are constants in `recite.py` and `criteria_link.py`. Changing one voids the numbers below.

## What the code decides, beside the prompts

- A sentence, a criterion, a direction or a role stands only when two answers give it; a third answer is asked
  when the first two differ.
- A value of a finding that exactly one candidate sentence holds is attached whatever the model answers.
- A fact for which no sentence is found in the documents its line cited is asked once more against the whole
  record, and is marked `(확인 필요)` when nothing or only part of it is found.
- On the support side only a criterion that speaks *for* the diagnosis when met counts: rows of scoring tables that
  give no points, and rows that only name a measurement, are not evidence even when judged met.
- A written item stands only when its values and Latin terms occur in the quoted sentences and the sentence check
  of step 2 accepts it; three tries.
- A criterion judged not met that the note does not mention is not written into the 반대 line.

## Measured (8 patients, 2026-11-24 to 2026-11-28)

- Citations: 870 marks at line ends, 575 of them to whole documents, became 636 marks that each point to one record
  sentence. All 312 fact findings got a sentence; 25 are flagged as covered in part.
- Read by one reviewer, not blind: 284 of the 312 findings fully stated by their sentences, 25 in part and flagged,
  3 in part and not flagged, none contradicted.
- Linking, top three diagnoses (24): of 107 fact findings 28 are evidence of a criterion judged the same way, 15
  speak to a criterion that was judged otherwise (kept, with a tag), 64 are outside the criteria. Ranks 4 to 10
  (51 diagnoses): of 90, 43 / 12 / 35.
- Direction check: 166 criterion rows asked, 150 for, 5 against, 11 neither.
- Requests for the eight patients: 899 in step 2 and 683 in step 3 (198 per patient on average); step 1 sends two
  per candidate and two more per decline-deciding refutation. Median seconds per request: 92 in step 2, 129 for a
  link, 19 to 27 for a direction, role or sentence check.

## Limits

- The note's wording is not changed: a statement the v2.9 note got wrong stays wrong, with or without a sentence.
- Criterion evidence is only as valid as the criteria rows and their judgement. Criteria lists that lost a cut-off,
  mix two criteria systems or come from a source about another condition pass through to the tags.
- The splitting of lines assumes the v2.9 note form (blocks 핵심 소견, N순위, 4~10위, 관리 주의; lines 근거, 반대, 검사,
  판단; findings divided by commas). Another form needs `recite.read_note` and `criteria_link.render` adapted.
- The readings above were made by one reviewer; a clinician read the top-three blocks of the eight notes.
- Requests are sent on the client of `get_llm()` directly and are not traced in Langfuse.
- `output/` carries patient text and model answers about it: local only, never committed.
