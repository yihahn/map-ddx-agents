import argparse
import os
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from . import passes_v3 as passes
from . import render_v2 as render
from . import repair_v3 as repair
from . import verify_v3 as verify
from .input_v2 import OUT_DIR as INPUTS_DIR
from .input_v2 import count_tokens, known_ids, report_path, write_input
from .preprocess import load_report
from .prompts_v3 import PROMPT_VERSION

# v3 (2026-11-26): run_v2.py with the v3 passes, check and repair (prompts_v3 says what changed) and its own output
# folder, output/v3/; the input (inputs_v2, made by input_v2 from the pipeline report) is shared with v2, so both
# versions read the same material.
# Input: a PT## patient id whose full Narrative input lies in modules/narrative/output/inputs_v2/ (built by input_v2
# when missing). Output: modules/narrative/output/v2/<PID>_<ts>/ with the input text used, one reason JSON and one
# narrative per run (02_reason_runN.json; 03_narrative_runN.md with footnotes and the cited evidence; 03_narrative_runN.html
# whose footnotes link into <PID>_record.html, the record page with an anchor per document and evidence line), and
# 04_checks.json: tokens, the backend, each run's timing, top three and full ranking, writer checks, the agreement
# of the runs' top-three sets, each text's sentence statistics, and the patient reference standard from the
# report's truth box for post-hoc review
# only. Algorithm: every run is an independent reason pass followed by its own write pass; runs go in parallel so
# the server's slots are used; --run-dir reuses a directory's saved reason runs and only rewrites the prose;
# --check runs the citation check and repair after the write pass (06/07/08 files, see verify_v2 and repair_v2).
# --only-run N does one run number alone (to redo a run that failed under server load), and 04_checks.json keeps
# the directory's other runs, each run number replaced by the newest result.

# v3.4: --vote reasons --runs times, keeps the run whose rank 1 most runs share (02_vote.json) and writes, checks and
# repairs that one run alone; before the write pass every run asks whether the cause of its rank 1 diagnosis is open
# (02_cause_run<N>.json, reused when present).
# v3.5: the cause file holds the vote over three cause calls; after the write pass 원인 미확정 is appended by code to
# the 판단 line of rank 1 (passes_v3.mark_open_cause), and lines where the writer used the phrase itself are listed
# under open_cause_stray.

OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "v3"


def _dump(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _one_run(n: int, text: str, inp: dict, run_dir: Path, reason_only: bool) -> dict:
    saved = run_dir / f"02_reason_run{n}.json"
    if saved.exists() and "reasoning" in json.loads(saved.read_text(encoding="utf-8")):
        reasoned = json.loads(saved.read_text(encoding="utf-8"))
        print(f"reason run {n}: reusing the saved run", flush=True)
    else:
        reasoned = passes.reason(text, n)
        _dump(saved, reasoned)
    out = {"run": n, "reason_seconds": reasoned["seconds"]}
    if "reasoning" not in reasoned:
        out["error"] = reasoned["error"]
        return out
    reasoning = reasoned["reasoning"]
    out["ranking"] = [(r["candidate_id"], r["name"]) for r in reasoning["ranking"]]
    out["consequences"] = {r["candidate_id"]: r.get("consequence_ids", []) for r in reasoning["ranking"] if r.get("consequence_ids")}
    out["dropped_duplicates"] = reasoned.get("dropped_duplicates", [])
    out["additions"] = [r["name"] for r in reasoning["ranking"] if r["candidate_id"] == "NEW"]
    out["unknown_ids"] = sorted(set(passes.cited_ids(reasoning)) - known_ids(inp))
    if reason_only:
        return out
    cause_path = run_dir / f"02_cause_run{n}.json"
    cause = json.loads(cause_path.read_text(encoding="utf-8")) if cause_path.exists() else passes.cause(text, reasoning)
    _dump(cause_path, cause)
    out["cause"] = {k: cause.get(k) for k in ("status", "open_cause", "votes", "error")}
    written = passes.write(reasoning, inp, cause)
    written["text"], out["open_cause_stray"] = passes.mark_open_cause(written["text"], cause)
    out["write_attempts"] = written["attempts"]
    out["text_stats"] = passes.text_stats(written["text"])
    body, notes = render.footnoted(written["text"], inp)
    out["citations"] = {"notes": len(notes), "unknown": [x["id"] for x in notes if not x["known"]]}
    record_name = f"{inp['pid']}_record.html"
    if not (run_dir / record_name).exists():
        (run_dir / record_name).write_text(render.record_html(inp), encoding="utf-8")
    from modules.backends import ACTIVE, BACKENDS
    title = f"{inp['pid']} 감별진단 서술 (DDx Narrative {PROMPT_VERSION}, run {n})"
    report = report_path(inp["pid"])
    meta = (f"출처: {report.name} · 모델: {BACKENDS[ACTIVE].model} ({ACTIVE}) · "
            f"생성: {datetime.now():%Y-%m-%d %H:%M}")
    (run_dir / f"03_narrative_run{n}.md").write_text(
        f"# {title}\n\n{meta}\n\n{body}\n\n{render.footnotes_md(notes, record_name)}\n\n{passes.appendix(reasoning, inp)}\n",
        encoding="utf-8")
    report_link = f"{os.path.relpath(report, run_dir)}#p1-emr"
    (run_dir / f"03_narrative_run{n}.html").write_text(
        render.narrative_html(title, meta, body, notes, record_name, report_link, inp), encoding="utf-8")
    print(f"narrative run {n}: {len(written['text'])} chars, {len(notes)} footnotes -> {run_dir / f'03_narrative_run{n}.md'}", flush=True)
    return out


def _vote(results: list[dict]) -> dict | None:
    """The run to write up out of several reasonings: its rank 1 is the candidate most runs rank first (a tie goes to
    the candidate standing higher over all runs, absent counting as place 11); among the runs that agree, the one
    whose top 3 shares most with the other runs, then the longer ranking, then the earlier run."""
    ranked = {r["run"]: [i if i != "NEW" else name.strip().lower() for i, name in r["ranking"]] for r in results if r.get("ranking")}
    if not ranked:
        return None
    firsts = Counter(ids[0] for ids in ranked.values())
    place = lambda c: sum(ids.index(c) if c in ids else 10 for ids in ranked.values())
    winner = min(firsts, key=lambda c: (-firsts[c], place(c)))
    shared = lambda n: sum(len(set(ranked[n][:3]) & set(ids[:3])) for m, ids in ranked.items() if m != n)
    run = max((n for n, ids in ranked.items() if ids[0] == winner), key=lambda n: (shared(n), len(ranked[n]), -n))
    names = {r["run"]: r["ranking"][0][1] for r in results if r.get("ranking")}
    return {"run": run, "rank1": names[run], "votes": firsts[winner], "of": len(ranked), "rank1_by_run": names}


def _merge_runs(checks_path: Path, results: list[dict]) -> list[dict]:
    """The directory's saved run entries with the run numbers of this invocation replaced, in run order."""
    saved = json.loads(checks_path.read_text(encoding="utf-8"))["runs"] if checks_path.exists() else []
    done = {r["run"] for r in results}
    return sorted([r for r in saved if r["run"] not in done] + results, key=lambda r: r["run"])


def run(patient_id: str, runs: int, run_dir: Path | None, reason_only: bool, only_run: int | None = None,
        check: bool = False, vote: bool = False) -> Path:
    inputs = INPUTS_DIR
    if not (inputs / f"{patient_id}_input.json").exists():
        write_input(patient_id, inputs)
    inp = json.loads((inputs / f"{patient_id}_input.json").read_text(encoding="utf-8"))
    text = (inputs / f"{patient_id}_input.txt").read_text(encoding="utf-8")
    if run_dir is None:
        run_dir = OUTPUT_DIR / f"{patient_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        run_dir.mkdir(parents=True)
    print(f"Run directory: {run_dir}", flush=True)
    (run_dir / "01_input.txt").write_text(text, encoding="utf-8")

    from modules.backends import ACTIVE, BACKENDS
    tokens = count_tokens(text)
    host = BACKENDS[ACTIVE]
    if tokens is not None and tokens + passes.REASON_MAX_TOKENS > host.context:
        print(f"note: {tokens} input tokens leave less than the {passes.REASON_MAX_TOKENS}-token output cap in the "
              f"{host.context} context of {ACTIVE}; the reason pass takes what is left", flush=True)
    print(f"input: {len(inp['candidates'])} candidates, {len(inp['declined'])} declined, {len(text)} chars, {tokens} tokens; "
          f"backend {ACTIVE} ({host.model}), {runs} runs", flush=True)

    numbers = [only_run] if only_run else list(range(1, runs + 1))
    with ThreadPoolExecutor(len(numbers)) as pool:
        results = list(pool.map(lambda n: _one_run(n, text, inp, run_dir, reason_only or vote), numbers))
    picked = _vote(results) if vote else None
    if picked:
        _dump(run_dir / "02_vote.json", picked)
        print(f"vote: run {picked['run']} ({picked['rank1']}), {picked['votes']} of {picked['of']} runs agree on rank 1: "
              f"{picked['rank1_by_run']}", flush=True)
        numbers = [picked["run"]]
        if not reason_only:
            results = [_one_run(r["run"], text, inp, run_dir, False) if r["run"] == picked["run"] else r for r in results]
    results = _merge_runs(run_dir / "04_checks.json", results)
    tops = [frozenset(i for i, _ in r["ranking"][:3]) for r in results if "ranking" in r]
    checks = {"pid": patient_id, "prompt_version": PROMPT_VERSION, "backend": ACTIVE, "model": host.model, "input_tokens": tokens,
              "candidates": len(inp["candidates"]), "declined": len(inp["declined"]), "runs": results, "vote": picked,
              "top3_agreement": len(tops) == runs and all(t == tops[0] for t in tops),
              "reference_standard": load_report(report_path(patient_id)).get("truth")}
    _dump(run_dir / "04_checks.json", checks)
    if check and not reason_only:  # the citation check and repair, one run after another (the check's requests are small, the repair's large)
        for n in numbers:
            if (run_dir / f"03_narrative_run{n}.md").exists():
                verify.verify(run_dir, n, model=True, recheck=True, workers=verify.WORKERS)
                repair.repair(run_dir, n)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="DDx Narrative v3: full record and pipeline output in one context")
    parser.add_argument("patient", help="Patient id, e.g. PT09")
    parser.add_argument("--runs", type=int, default=2, help="Independent reason+write runs (default 2)")
    parser.add_argument("--run-dir", type=Path, default=None, help="Continue this run directory, reusing its saved reason runs")
    parser.add_argument("--reason-only", action="store_true", help="Stop after the reason pass")
    parser.add_argument("--only-run", type=int, default=None, help="Do this run number alone (with --run-dir, to redo a failed run)")
    parser.add_argument("--check", action="store_true", help="After writing: citation check (verify_v3) and repair (repair_v3) per run")
    parser.add_argument("--vote", action="store_true", help="Reason --runs times, then write (and check) only the run whose rank 1 most runs share")
    args = parser.parse_args()
    if args.run_dir is not None and not args.run_dir.is_dir():
        raise SystemExit(f"Run directory not found: {args.run_dir}")
    if args.only_run is not None and not 1 <= args.only_run <= args.runs:
        raise SystemExit(f"--only-run must be between 1 and --runs ({args.runs})")
    if args.vote and args.only_run is not None:
        raise SystemExit("--vote chooses the run itself; it does not go with --only-run")
    run(args.patient, args.runs, args.run_dir, args.reason_only, args.only_run, args.check, args.vote)


if __name__ == "__main__":
    main()
