import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import record_judge as rj

# Input: a patient id and a Module 3 run folder (default: the newest modules/module3_deterministic/output/<PID>_*/),
# whose 02_criteria_log.json holds every diagnosis with its criteria; the record is read from pending_diag/data.
# --input takes instead a JSON with "candidates", "declined" and "documents" (the Narrative step's full input).
# Output: modules/module3_evidence/output/<PID>/judgement.json (per diagnosis: the row of every criterion from
# record_judge, its workup lines and whether a refuted precondition or necessary criterion of the whole condition
# declines it) and summary.md. Algorithm: record_judge.judge_candidate on each diagnosis that has criteria, a few at
# once. This is the stand-alone check of the judging module; inside Module 3 the same function is called from the
# verification node (see INTEGRATE.md).

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "modules" / "module3_deterministic" / "output"
INPUTS = ROOT / "modules" / "narrative" / "output" / "inputs_v2"  # the experiment's inputs; used by its scripts
OUT = Path(__file__).resolve().parent / "output"


def from_run_dir(patient_id: str, run_dir: Path | None = None) -> dict:
    """Candidates, criteria and documents of one Module 3 run, in the shape judge_patient reads."""
    if run_dir is None:  # the newest run that got as far as its criteria log
        done = [p for p in sorted(RUNS.glob(f"{patient_id}_*"), reverse=True) if (p / "02_criteria_log.json").exists()]
        if not done:
            raise FileNotFoundError(f"no Module 3 run of {patient_id} with 02_criteria_log.json under {RUNS}")
        run_dir = done[0]
    logs = json.loads((run_dir / "02_criteria_log.json").read_text(encoding="utf-8"))
    return {"documents": rj.documents_of(patient_id), "declined": [],
            "candidates": [{"id": f"C{i}", "name": log["diagnosis_name"], "status": None, "criteria": log.get("criteria") or []}
                           for i, log in enumerate(logs, 1)]}


def judge_patient(inp: dict, workers: int) -> list[dict]:
    todo = [c for c in inp["candidates"] + inp["declined"] if c["criteria"]]

    def one(c: dict) -> dict:
        started = time.time()
        try:
            rows = rj.judge_candidate(c["name"], c["criteria"], inp["documents"])
        except Exception as exc:  # noqa: BLE001 — one failed candidate must not sink the patient
            print(f'  {c["id"]} {c["name"][:40]} — ERROR {str(exc)[:120]}', flush=True)
            return {"id": c["id"], "name": c["name"], "error": str(exc)[:300], "rows": [], "workup": [], "declined_by": []}
        declined_by = [r["criterion"] for r in rows if r["judgement"] == "refuted" and r["category"] in rj.DECLINING and r["scope"] == "whole"]
        print(f'  {c["id"]} {c["name"][:40]} — {len(rows)} criteria, {time.time() - started:.0f}s', flush=True)
        return {"id": c["id"], "name": c["name"], "module3_status": c.get("status"), "rows": rows,
                "workup": rj.workup_lines(rows), "declined_by": declined_by}

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, todo))


def summary(pid: str, results: list[dict]) -> str:
    lines = [f"# {pid} — whole-record judgement", "", "| id | candidate | criteria | supported | refuted | not done | not in record | split | withdrawn | declined |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for c in results:
        n = {d: sum(1 for r in c["rows"] if r["detail"] == d) for d in ("supported", "refuted", "not_done", "not_in_record", "split", "refutation_withdrawn")}
        lines.append(f'| {c["id"]} | {c["name"]} | {len(c["rows"])} | ' + " | ".join(str(v) for v in n.values()) + f' | {"yes" if c["declined_by"] else ""} |')
    declined = [c for c in results if c["declined_by"]]
    if declined:
        lines += ["", "## Declined", "", rj.DECLINE_NOTE_KO, ""]
        lines += [f'- {c["id"]} {c["name"]}: {"; ".join(c["declined_by"])}' for c in declined]
    lines += ["", "## Workup lines"]
    for c in results:
        if c["workup"]:
            lines += ["", f'### {c["id"]} {c["name"]}'] + [f'- [{w["category"]}] {w["test"]} — for: {w["criterion"]}' for w in c["workup"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge every candidate's criteria against the whole record")
    parser.add_argument("patient")
    parser.add_argument("--run-dir", type=Path, help="Module 3 run folder (default: the patient's newest)")
    parser.add_argument("--input", type=Path, help="a JSON with candidates, declined and documents, instead of a run folder")
    parser.add_argument("--workers", type=int, default=3, help="candidates judged at once; each sends two requests")
    args = parser.parse_args()
    inp = json.loads(args.input.read_text(encoding="utf-8")) if args.input else from_run_dir(args.patient, args.run_dir)
    results = judge_patient(inp, args.workers)
    out = OUT / args.patient
    out.mkdir(parents=True, exist_ok=True)
    (out / "judgement.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "summary.md").write_text(summary(args.patient, results), encoding="utf-8")
    print(summary(args.patient, results).split("## Workup lines")[0])


if __name__ == "__main__":
    main()
