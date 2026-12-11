import argparse
import json
import os
from pathlib import Path

import httpx

from .preprocess import _source, load_report

# Input: one pipeline report HTML (reports/report_v7_1031/<PID>_pipeline_report_v7_1031.html), read with
# preprocess.load_report. Output: the full Narrative input — <PID>_input.json and <PID>_input.txt under
# modules/narrative/output/inputs_v2/ — carrying the vignette, every record document in full, every candidate in
# Module 3 rank order with all of its criteria (category, judgement, the quoted evidence and its document id), its
# criteria-set routes and open workup items, and the declined list with the evidence that refuted it.
# Algorithm: no LLM and no collapse. Ids are assigned in order (D# documents, C# candidates, X# declined, E# evidence
# lines), each evidence line is resolved to its D# through the report's document id, and the token count of the
# text comes from the active Qwen host's /tokenize. The truth box (patient reference standard) never enters the
# input. Measured 2026-11-10 on the nine v7_1031 reports: 19k-68k tokens, inside gpu200's 131k context.

# Where the pipeline reports lie: NARRATIVE_REPORTS_DIR, or the folder of the reports the step was developed on.
REPORTS_DIR = Path(os.environ.get("NARRATIVE_REPORTS_DIR") or Path(__file__).resolve().parents[2] / "reports" / "report_v7_1031")
OUT_DIR = Path(__file__).resolve().parent / "output" / "inputs_v2"


def report_path(patient_id: str) -> Path:
    """The patient's pipeline report: the newest <PID>_pipeline_report*.html in REPORTS_DIR."""
    found = sorted(REPORTS_DIR.glob(f"{patient_id}_pipeline_report*.html"))
    if not found:
        raise FileNotFoundError(f"no {patient_id}_pipeline_report*.html in {REPORTS_DIR}")
    return found[-1]


def _one_line(text: str) -> str:
    return " / ".join(part.strip() for part in text.splitlines() if part.strip())


def _candidate(item: dict, cid: str, next_e, doc_ids: dict, gaps: list[dict]) -> dict:
    by_criterion: dict[str, list[dict]] = {}
    for e in item.get("emr_evidence") or []:
        if e.get("content"):
            by_criterion.setdefault(e.get("criterion"), []).append(e)
    not_applicable = set(item.get("not_applicable") or [])
    criteria = []
    for i, text in enumerate(item.get("criteria") or []):
        category = (item.get("categories") or [None] * (i + 1))[i] or "unspecified"
        scope = (item.get("scopes") or [None] * (i + 1))[i]
        evidence = [{"id": next_e(), "quote": _one_line(e["content"]), "supports": bool(e.get("supports")),
                     "date": e.get("date"), "doc": doc_ids.get(e.get("doc"), e.get("doc"))}
                    for e in by_criterion.get(text, [])]
        if text in not_applicable:
            judgement = "not applicable"
        elif evidence:
            judgement = "supported" if all(e["supports"] for e in evidence) else "refuted"
        else:
            judgement = "unverified"
        criteria.append({"text": text, "category": category, "scope": scope if scope and scope != "whole" else None,
                         "judgement": judgement, "evidence": evidence})
    prior = [p for p in item.get("prior_evidence") or [] if p.get("content")]
    return {
        "id": cid, "name": item["name"], "status": item["status"], "rank": item.get("rank"),
        "source": _source(item.get("source") or ""), "criteria_source": item.get("ref") or None,
        "proposed_from": [_one_line(p["content"]) for p in prior if p.get("supports")],
        "against_in_vignette": [_one_line(p["content"]) for p in prior if not p.get("supports")],
        "criteria": criteria,
        "routes": [{"label": r.get("label"), "set": r.get("set"), "met": bool(r.get("met")),
                    "reachable": bool(r.get("reachable")), "share": r.get("share")} for r in item.get("routes") or []],
        "gaps": [{"item": g.get("item"), "action": g.get("action"), "criterion": g.get("criterion")} for g in gaps],
    }


def build_full_input(report: dict) -> dict:
    counter = {"E": 0}

    def next_e() -> str:
        counter["E"] += 1
        return f"E{counter['E']}"

    docs = [{"id": f"D{i}", "date": d.get("date"), "name": d.get("name"), "text": d.get("text", "")}
            for i, d in enumerate(report["emr"], 1)]
    doc_ids = {d.get("id"): f"D{i}" for i, d in enumerate(report["emr"], 1)}
    gaps = {g["name"]: g.get("items") or [] for g in report.get("gaps") or []}
    candidates = [_candidate(it, f"C{i}", next_e, doc_ids, gaps.get(it["name"], []))
                  for i, it in enumerate(report["final"], 1)]
    declined = [_candidate(it, f"X{i}", next_e, doc_ids, gaps.get(it["name"], []))
                for i, it in enumerate(report.get("declined") or [], 1)]
    return {"pid": report["pid"], "vignette": report["vignette"], "documents": docs,
            "candidates": candidates, "declined": declined}


def _doc_label(docs: dict, doc: str | None, date: str | None) -> str:
    d = docs.get(doc)
    if d:
        return f"[{d['id']}] {d['date']} {d['name']}"
    return ", ".join(str(x) for x in (date, doc) if x)


def _criterion_line(c: dict, docs: dict) -> str:
    head = f'- [{c["category"]}{" · " + c["scope"] if c["scope"] else ""}] {c["text"]}'
    if c["judgement"] == "unverified":
        return head + " → not verified (no matching record entry)"
    if c["judgement"] == "not applicable":
        return head + " → not applicable to this patient"
    quotes = "; ".join(f'[{e["id"]}] "{e["quote"]}" ({_doc_label(docs, e["doc"], e["date"])})' for e in c["evidence"])
    return f'{head} → {c["judgement"].upper()} {quotes}'


def _candidate_text(c: dict, docs: dict) -> str:
    lines = [f'### [{c["id"]}] {c["name"]} — status: {c["status"]}' + (f' — proposed by: {c["source"]}' if c["source"] else "")]
    if c["proposed_from"]:
        lines.append("Proposed from the vignette: " + " | ".join(c["proposed_from"]))
    if c["against_in_vignette"]:
        lines.append("Against it in the vignette: " + " | ".join(c["against_in_vignette"]))
    if c["criteria_source"]:
        lines.append(f'Criteria source: {c["criteria_source"]}')
    if c["criteria"]:
        lines.append("Criteria and what the record shows:")
        lines += [_criterion_line(x, docs) for x in c["criteria"]]
    else:
        lines.append("No diagnostic criteria could be retrieved for this name; it was not verified against the record.")
    if c["routes"]:
        lines.append("Published criteria sets: " + "; ".join(
            f'{r["label"]} [{r["set"]}] {"MET" if r["met"] else "not met"}, '
            f'{"still reachable" if r["reachable"] else "no longer reachable"}'
            + (f', {r["share"]:.0%} of its items confirmed' if isinstance(r["share"], (int, float)) else "")
            for r in c["routes"]))
    if c["gaps"]:
        lines.append("Open workup (not in the record yet):")
        lines += [f'- {g["item"]}: {g["action"]}' + (f' (for: {g["criterion"]})' if g.get("criterion") else "") for g in c["gaps"]]
    return "\n".join(lines)


def record_text(inp: dict) -> str:
    """The vignette and every record document with their ids — the part of the input the write pass also reads."""
    parts = ["## [V] Clinical vignette", inp["vignette"].strip(), "", "## Medical record documents (date order)"]
    for d in inp["documents"]:
        parts += [f'### [{d["id"]}] {d["date"]} {d["name"]}', d["text"].strip(), ""]
    return "\n".join(parts)


def known_ids(inp: dict) -> set[str]:
    ids = {"V"} | {d["id"] for d in inp["documents"]}
    for c in inp["candidates"] + inp["declined"]:
        ids.add(c["id"])
        ids |= {e["id"] for cr in c["criteria"] for e in cr["evidence"]}
    return ids


def full_input_text(inp: dict) -> str:
    by_id = {d["id"]: d for d in inp["documents"]}
    parts = [f'# {inp["pid"]} — Narrative input (full record and pipeline output)',
             "Legend: [V] clinical vignette; [D#] a record document, in date order; [C#] a candidate diagnosis in the "
             "pipeline's order, most supported first; [X#] a candidate the pipeline declined; [E#] a line quoted from a "
             "document as evidence for or against one criterion. Criterion categories: precondition, necessary, "
             "sufficient, specific, nonspecific, exclusion.",
             "", record_text(inp), "## Candidate diagnoses (pipeline order)"]
    parts += [_candidate_text(c, by_id) + "\n" for c in inp["candidates"]]
    if inp["declined"]:
        parts.append("## Declined candidates (a criterion the record refuted)")
        parts += [_candidate_text(c, by_id) + "\n" for c in inp["declined"]]
    return "\n".join(parts)


def count_tokens(text: str) -> int | None:
    """Token count from the active Qwen host's /tokenize (as run._count_tokens does); None when unavailable."""
    from modules.backends import ACTIVE, BACKENDS
    host = BACKENDS[ACTIVE]
    base = host.base_url.rstrip("/")
    base = base[:-3] if base.endswith("/v1") else base
    try:
        r = httpx.post(base + "/tokenize", headers={"Authorization": f"Bearer {host.api_key}"},
                       json={"model": host.model, "prompt": text}, timeout=120)
        return r.json()["count"] if r.status_code == 200 else None
    except httpx.HTTPError:
        return None


def write_input(patient_id: str, out_dir: Path = OUT_DIR, report_path: Path | None = None) -> dict:
    report = load_report(report_path or globals()["report_path"](patient_id))
    inp = build_full_input(report)
    text = full_input_text(inp)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{patient_id}_input.json").write_text(json.dumps(inp, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / f"{patient_id}_input.txt").write_text(text, encoding="utf-8")
    stats = {"pid": patient_id, "documents": len(inp["documents"]), "candidates": len(inp["candidates"]),
             "declined": len(inp["declined"]), "chars": len(text), "tokens": count_tokens(text)}
    with (out_dir / "tokens.tsv").open("a", encoding="utf-8") as f:
        f.write("\t".join(str(stats[k]) for k in ("pid", "documents", "candidates", "declined", "chars", "tokens")) + "\n")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the full Narrative input from pipeline report HTMLs")
    parser.add_argument("patients", nargs="*", help="Patient ids, e.g. PT09 PT11")
    parser.add_argument("--all", action="store_true", help="Every report in reports/report_v7_1031")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="Output directory (default: modules/narrative/output/inputs_v2)")
    args = parser.parse_args()
    patients = sorted({p.name[:4] for p in REPORTS_DIR.glob("PT*_pipeline_report*.html")}) if args.all else args.patients
    if not patients:
        raise SystemExit("Give patient ids or --all")
    for pid in patients:
        s = write_input(pid, args.out)
        print(f'{s["pid"]}: {s["documents"]} documents, {s["candidates"]} candidates, {s["declined"]} declined, '
              f'{s["chars"]:,} chars, {s["tokens"] if s["tokens"] is not None else "?"} tokens', flush=True)


if __name__ == "__main__":
    main()
