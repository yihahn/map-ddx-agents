import argparse
import os
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from . import passes_v2 as passes
from . import render_v2 as render
from . import repair_v2 as repair
from . import verify_v2 as verify
from .input_v2 import OUT_DIR as INPUTS_DIR
from .input_v2 import count_tokens, known_ids, report_path, write_input
from .preprocess import load_report
from .prompts_v2 import PROMPT_VERSION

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

OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "v2"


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
    out["additions"] = [r["name"] for r in reasoning["ranking"] if r["candidate_id"] == "NEW"]
    out["unknown_ids"] = sorted(set(passes.cited_ids(reasoning)) - known_ids(inp))
    if reason_only:
        return out
    written = passes.write(reasoning, inp)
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


def _merge_runs(checks_path: Path, results: list[dict]) -> list[dict]:
    """The directory's saved run entries with the run numbers of this invocation replaced, in run order."""
    saved = json.loads(checks_path.read_text(encoding="utf-8"))["runs"] if checks_path.exists() else []
    done = {r["run"] for r in results}
    return sorted([r for r in saved if r["run"] not in done] + results, key=lambda r: r["run"])


def run(patient_id: str, runs: int, run_dir: Path | None, reason_only: bool, only_run: int | None = None,
        check: bool = False) -> Path:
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
        results = list(pool.map(lambda n: _one_run(n, text, inp, run_dir, reason_only), numbers))
    results = _merge_runs(run_dir / "04_checks.json", results)
    tops = [frozenset(i for i, _ in r["ranking"][:3]) for r in results if "ranking" in r]
    checks = {"pid": patient_id, "prompt_version": PROMPT_VERSION, "backend": ACTIVE, "model": host.model, "input_tokens": tokens,
              "candidates": len(inp["candidates"]), "declined": len(inp["declined"]), "runs": results,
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
    parser = argparse.ArgumentParser(description="DDx Narrative v2: full record and pipeline output in one context")
    parser.add_argument("patient", help="Patient id, e.g. PT09")
    parser.add_argument("--runs", type=int, default=2, help="Independent reason+write runs (default 2)")
    parser.add_argument("--run-dir", type=Path, default=None, help="Continue this run directory, reusing its saved reason runs")
    parser.add_argument("--reason-only", action="store_true", help="Stop after the reason pass")
    parser.add_argument("--only-run", type=int, default=None, help="Do this run number alone (with --run-dir, to redo a failed run)")
    parser.add_argument("--check", action="store_true", help="After writing: citation check (verify_v2) and repair (repair_v2) per run")
    args = parser.parse_args()
    if args.run_dir is not None and not args.run_dir.is_dir():
        raise SystemExit(f"Run directory not found: {args.run_dir}")
    if args.only_run is not None and not 1 <= args.only_run <= args.runs:
        raise SystemExit(f"--only-run must be between 1 and --runs ({args.runs})")
    run(args.patient, args.runs, args.run_dir, args.reason_only, args.only_run, args.check)


if __name__ == "__main__":
    main()
