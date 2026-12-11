import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import assemble, criteria_link, judge, recite

# Input: patient ids whose DDx Narrative v2.9 run exists (modules/narrative/output/v2/<PID>_<timestamp>/ with
# 02_reason_run1.json and 08_narrative_run1.md) together with its input (modules/narrative/output/inputs_v2/
# <PID>_input.json) and the record (pending_diag/data/<PID>/). Output: modules/narrative_link/output/final/<PID>/
# note.md, note.html and record.html — the same note with a record sentence behind every finding and the evidence of
# each ranked diagnosis tied to its diagnostic criteria — and each step's own files under output/. Algorithm: four
# steps per patient, each skipping what an earlier run already answered: judge (the criteria of the note's diagnoses
# against the whole record), recite (a record sentence for every finding), criteria_link (findings matched to judged
# criteria, the ranked blocks written again) and assemble (text only). Patients run side by side; llm.Slots bounds
# the requests in flight.


def one(pid: str) -> None:
    judge.judge(pid)
    recite.recite(pid, "qwen")
    criteria_link.run(pid)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tie a DDx Narrative v2.9 note to record sentences and diagnostic criteria")
    parser.add_argument("patients", nargs="+")
    parser.add_argument("--run-dir", type=Path, help="the v2.9 run folder under modules/narrative/output/v2/ to work on "
                                                     "(one patient only; default: the patient's newest with a repaired note)")
    args = parser.parse_args()
    if args.run_dir:
        if len(args.patients) != 1:
            parser.error("--run-dir takes one patient")
        recite.RUNS[args.patients[0]] = args.run_dir.name
    judge.use_own_gate()
    with ThreadPoolExecutor(len(args.patients)) as pool:
        list(pool.map(one, args.patients))
    assemble.build(args.patients)


if __name__ == "__main__":
    main()
