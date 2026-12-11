import argparse
import sys

# Input: a step name (m3, narrative or link) and one patient id, with the same environment the original steps take
# (LLM_BACKEND and the QWEN38_* variables, MODULE3_* switches, NARRATIVE_REPORTS_DIR); LONG_RECORD_CHUNK_CHARS
# (default 100000) is the size of one part and LONG_RECORD_NARRATIVE_CHARS (default 80000) what the narrative reads
# of a long record. Output: exactly the original step's files — modules/module3_deterministic/output/<PID>_<ts>/,
# modules/narrative/output/v2/<PID>_<ts>/ (08_narrative_run1.md) and modules/narrative_link/output/final/<PID>/ —
# plus this folder's output/<PID>/ for a record the narrative could not read whole. Algorithm: nothing but
# arrangement. Each step switches the original code's whole-record reads to the part-by-part ones of this folder
# (judge.install, condense.prepare, recite_parts.install) and then calls the original entry point, so a record that
# fits one part runs the original code path unchanged. --keep-flagged lifts the write pass's redo threshold, as the
# 2026-11-25 full run of the virtual patients did.


def main() -> None:
    parser = argparse.ArgumentParser(description="Module 3, DDx Narrative v2.9 and narrative_link on a record read in parts")
    parser.add_argument("step", choices=["m3", "narrative", "link"])
    parser.add_argument("patient")
    parser.add_argument("--keep-flagged", action="store_true", help="narrative: never send the text back to the write pass")
    args = parser.parse_args()

    if args.step == "m3":
        from . import judge
        judge.install()
        from modules.module3_deterministic import run as module3
        sys.argv = ["module3", args.patient]
        module3.main()
    elif args.step == "narrative":
        from modules.narrative import repair_v2, run_v2
        from . import condense
        condense.prepare(args.patient)
        if args.keep_flagged:
            repair_v2.REWRITE_SHARE = 1.0
        print("Run directory done:", run_v2.run(args.patient, 1, None, False, None, True), flush=True)
    else:
        from modules.narrative_link import run as link
        from . import judge, recite_parts
        judge.install()
        recite_parts.install()
        sys.argv = ["narrative_link", args.patient]
        link.main()


if __name__ == "__main__":
    main()
