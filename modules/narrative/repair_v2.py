import argparse
import os
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from .llm_call import structured as _structured

from . import passes_v2 as passes
from . import render_v2 as render
from . import verify_v2 as verify
from .input_v2 import OUT_DIR as INPUTS_DIR
from .input_v2 import known_ids, record_text, report_path

# Input: a run directory of run_v2 with 03_narrative_runN.md and its citation check 06_citation_check_runN.json
# (made here when missing). Output: 07_repair_runN.json — what was done to every cited line the check did not mark
# supported — and 08_narrative_runN.md/.html, the narrative with those lines corrected or marked (확인 필요: …) and,
# on every cited line, the evidence lines the check added and the model did not judge "no".
# Algorithm, per flagged line: (1) a number that no cited source contains gets the first record document that
# contains it (its evidence line when one quotes it) added by code; (2) the line is verified again with thinking on;
# (3) if still not supported, Qwen rewrites that one line against the whole record — a source added or dropped, an
# unsourced fact removed or corrected to the record's own statement, nothing else — and the result is checked by rule
# and verified again; a repaired line that passes the rules but still leaves facts unsupported is kept, with those
# facts in a (확인 필요: …) note, when they were in the writer's line already (user's decision, 2026-11-13); (4) a line
# that fails otherwise keeps its text with the unsupported facts named in the note. When more than a third of the
# cited lines are flagged nothing is repaired: the write pass is redone instead. The verifier's dismissal of
# hypothesis-name, judgement and proposed-test "facts" (verify_v2.dismiss) applies to every verdict taken here, so a
# finding that names only the diagnosis never reaches the repair model; a repair that drops the test a 4~10위 line
# proposes is rejected by rule (proposal_changed), as one that changes the label is.

REPAIR_MAX_TOKENS = 32768
REPAIR_WORKERS = 4         # whole-record prompts, thinking on: kept within the server's load gate
REWRITE_SHARE = 1 / 3      # flagged share of the cited lines above which the text goes back to the write pass
OUTCOMES = ("verified", "rule_fixed", "repaired", "repaired_marked", "flagged")
_FLAG = "(확인 필요: "
_PREFIX = re.compile(r"^- ([^:\[\]]{1,120}): ")  # a 4~10위 line's label is a diagnosis name, which can be long


class Repair(BaseModel):
    line: str = Field(description='the corrected line, from "- " to the closing source bracket')
    note: str = Field(description="one sentence: what changed")


REPAIR_RULES = """You correct one line of a Korean bedside note. The line ends with the ids of the record sources it rests on
([E12, D3]: E# an evidence line quoted from a document, D# a document, V the clinical vignette). A verifier compared the
line with those sources and found facts that none of them states; its finding follows the line. The patient's whole
record stands above: the vignette [V], every document [D#] and the evidence lines [E#] with the document each quotes.
Rewrite the line so that every patient fact it states is stated by a source it cites. Add the source that states a
fact — the evidence line [E#] that quotes it when one exists, otherwise the document [D#], V only for what the vignette
alone says; drop a cited source that states none of the line's facts; a fact no source states is removed, or corrected
to what the record states about the same measurement or event when the record states it (then cite that source).
Nothing else changes: keep the label the line starts with (근거:, 반대:, 기록 계획:, a diagnosis name …) — the diagnosis
name, the ranking judgement (…로 남음, 유지, 뒤로, …이 낮춤) and the test the line proposes (a 검사: line, the test a
4~10위 line names after its final period) are the writer's reasoning, not patient facts, and stay as they are even
when the finding names them —, the note form (one "- " line, the bracket at the end with every source, ids
nowhere else), the facts that were already sourced, and every value, dose and date as the record writes it; hospital
days stay written 입원 N일차 as the note writes them, whatever form the record uses. Do not add a fact the finding did
not ask for, do not reword what was correct, do not explain. Output the JSON only: line = the corrected line from "- "
to the closing bracket; note = one sentence saying what changed."""


def _evidence(inp: dict) -> list[dict]:
    return [e for c in inp["candidates"] + inp["declined"] for cr in c["criteria"] for e in cr["evidence"]]


def _record(inp: dict) -> str:
    """The vignette and documents as the write pass saw them, then every evidence line with its document — the
    repair prompt starts with it so the server's prefix cache serves every line of the same patient."""
    docs = {d["id"]: d for d in inp["documents"]}
    rows = []
    for e in _evidence(inp):
        d = docs.get(e["doc"])
        rows.append(f'[{e["id"]}] ({e["doc"]}, {d["date"] + " " + d["name"] if d else "기록"}) "{e["quote"]}"')
    if not rows:  # a control arm: the record alone
        return record_text(inp)
    return record_text(inp) + "\n## Evidence lines quoted from the documents\n" + "\n".join(rows)


def first_source(value: str, inp: dict) -> str | None:
    """The first record document (date order) that contains the number — the primary entry; the vignette and later
    notes repeat values — or the evidence line of that document that quotes it, when one does."""
    for d in inp["documents"]:
        if verify.has_value(d["text"], value):
            quoted = [e["id"] for e in _evidence(inp) if e["doc"] == d["id"] and verify.has_value(e["quote"], value)]
            return quoted[0] if quoted else d["id"]
    return None


def _bracketed(clean: str, ids: list[str]) -> str:
    return f"- {clean} [{', '.join(ids)}]"


def _validate(line: str, original: str, block: str, inp: dict, texts: dict) -> tuple[str, str, list[str], list[str]]:
    """The repaired line normalised, its text without the bracket, its ids, and the rule problems found."""
    line = " ".join(line.strip().split())
    if not line.startswith("- "):
        line = "- " + line.lstrip("-•* ").strip()
    clean, cites = render.split_citations(line)
    ids = cites[0] if cites else []
    problems = []
    if not ids:
        problems.append("no_sources")
    if unknown := sorted(set(ids) - known_ids(inp)) + [i for i in ids if i[0] not in "VDE"]:
        problems.append("unknown:" + ",".join(unknown))
    m0, m1 = _PREFIX.match(original), _PREFIX.match(line)
    if m0 and (not m1 or m1.group(1) != m0.group(1)):
        problems.append("label_changed")
    prop = verify.proposal(render.split_citations(original)[0], block)
    if prop and prop not in clean.lower():
        problems.append("proposal_changed")
    if re.search(r"\[(?:V|D\d+|E\d+|C\d+|X\d+)\]", clean) or passes.bare_ids_not_in_record(clean, inp):
        problems.append("id_tags")
    if re.search(r"[一-鿿]", clean) or "**" in clean or "|" in clean:
        problems.append("markup_or_cjk")
    rules = verify.rule_check(clean[2:], ids, texts)
    if rules["unsupported_values"]:
        problems.append("values:" + ",".join(rules["unsupported_values"]))
    return line, clean[2:].strip(), ids, problems


def _in_original(fact: str, line: str) -> bool:
    """The unsupported fact stood in the writer's line already, so the repair did not introduce it."""
    fact = " ".join(fact.split())
    if fact and fact in line:
        return True
    tokens = verify._values(fact) + verify._ENG.findall(fact) + verify._HAN.findall(fact)
    return bool(tokens) and all(t in line for t in tokens)


def _marked(clean: str, facts: list[str], ids: list[str]) -> str:
    return _bracketed(f'{clean} {_FLAG}{"; ".join(f[:40] for f in facts[:3])})', ids)


def _verify_line(clean: str, ids: list[str], block: str, texts: dict, labels: dict) -> dict:
    return verify.model_check([{"line": clean, "sources": ids, "block": block}], texts, labels, thinking=True, workers=1)[0] or {}


def repair_line(item: dict, inp: dict, texts: dict, labels: dict, record: str) -> dict:
    """One flagged line through the three steps; returns the log entry with the line to put in the text."""
    t0 = time.time()
    original = _bracketed(item["line"], item["sources"])
    log = {"index": item["index"], "block": item["block"], "original": original, "check": item["final"],
           "evidence_added": list(item.get("kept_added", [])), "rule_added": []}
    ids = item["sources"] + [e for e in item.get("kept_added", []) if e not in item["sources"]]
    for value in item["rules"]["unsupported_values"]:
        src = first_source(value, inp)
        if src and src not in ids:
            ids.append(src)
            log["rule_added"].append({"value": value, "source": src})
    verdict = _verify_line(item["line"], ids, item["block"], texts, labels)
    log["after_rules"] = verdict
    if verdict.get("verdict") == "supported":
        log["outcome"] = "rule_fixed" if log["rule_added"] else "verified"
        log["final"] = _bracketed(item["line"], ids)
        log["seconds"] = round(time.time() - t0)
        return log
    current = _bracketed(item["line"], ids)
    finding = {k: verdict.get(k) for k in ("verdict", "unsupported_facts", "sources")}
    prompt = (f"# Record\n{record}\n\n# Task\n{REPAIR_RULES}\n\n# Line\n{current}\n\n# Verifier's finding\n"
              f"{json.dumps(finding, ensure_ascii=False)}")
    budget = passes.output_budget(prompt, REPAIR_MAX_TOKENS)
    try:
        rep = _structured(Repair, budget, timeout=passes.NARRATIVE_TIMEOUT, thinking=True)(prompt).model_dump()
    except Exception as exc:  # noqa: BLE001 — one failed repair must not sink the run
        rep = {"line": "", "note": f"error: {str(exc)[:200]}"}
    log["repair"] = rep
    problems = ["empty"] if not rep["line"] else []
    if not problems:
        line, clean, new_ids, problems = _validate(rep["line"], original, item["block"], inp, texts)
        if not problems:
            after = _verify_line(clean, new_ids, item["block"], texts, labels)
            log["after_repair"] = after
            if after.get("verdict") == "supported":
                log["outcome"], log["final"] = "repaired", line
                log["seconds"] = round(time.time() - t0)
                return log
            residual = after.get("unsupported_facts") or []
            if after.get("verdict") == "partial" and residual and all(_in_original(f, item["line"]) for f in residual):
                log["outcome"], log["final"] = "repaired_marked", _marked(clean, residual, new_ids)
                log["seconds"] = round(time.time() - t0)
                return log
            problems.append("verdict:" + after.get("verdict", "error"))
    log["problems"] = problems
    log["outcome"] = "flagged"
    log["final"] = _marked(item["line"], verdict.get("unsupported_facts") or ["출처 불일치"], ids)
    log["seconds"] = round(time.time() - t0)
    return log


def repair(run_dir: Path, run: int, workers: int = REPAIR_WORKERS, verify_workers: int = verify.WORKERS,
           evidence: bool = True) -> dict:
    pid = run_dir.name.split("_")[0]
    inp = json.loads((INPUTS_DIR / f"{pid}_input.json").read_text(encoding="utf-8"))
    if not evidence:  # a control arm never saw the pipeline's evidence lines: the record and the sources stay at document level
        inp = inp | {"candidates": [], "declined": []}
    check_path = run_dir / f"06_citation_check_run{run}.json"
    if not check_path.exists():
        verify.verify(run_dir, run, model=True, recheck=True, workers=verify_workers, evidence=evidence)
    check = json.loads(check_path.read_text(encoding="utf-8"))
    md = (run_dir / f"03_narrative_run{run}.md").read_text(encoding="utf-8")
    body, _ = verify.split_md(md)
    items = verify.cited_lines(md)
    if [i["line"] for i in items] != [c["line"] for c in check["lines"]]:
        raise SystemExit(f"{check_path.name} was made from another text than 03_narrative_run{run}.md")
    for item, chk in zip(items, check["lines"]):
        item["rules"], item["final"], item["kept_added"] = chk["rules"], chk.get("final", "error"), chk.get("kept_added", [])
    flagged = [i for i in items if i["final"] != "supported"]
    t0 = time.time()
    result = {"pid": pid, "run": run, "cited_lines": len(items), "flagged": len(flagged),
              "evidence_added": sum(len(i["kept_added"]) for i in items)}
    if len(flagged) > REWRITE_SHARE * len(items):
        result["decision"] = f"rewrite: {len(flagged)} of {len(items)} cited lines flagged — redo the write pass (run_v2 --only-run {run})"
        (run_dir / f"07_repair_run{run}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(result["decision"], flush=True)
        return result
    texts, labels = verify.sources_of(inp)
    record = _record(inp)
    with ThreadPoolExecutor(max(1, min(workers, len(flagged)))) as pool:
        logs = list(pool.map(lambda it: repair_line(it, inp, texts, labels, record), flagged))
    lines = body.splitlines()
    for item in items:  # footnote numbers back into source brackets, with the evidence lines the check added
        lines[item["index"]] = _bracketed(item["line"], item["sources"] + [e for e in item["kept_added"] if e not in item["sources"]])
    for log in logs:
        lines[log["index"]] = log["final"]
    text = "\n".join(lines)
    result["outcomes"] = {k: sum(1 for l in logs if l["outcome"] == k) for k in OUTCOMES}
    result["seconds"] = round(time.time() - t0)
    result["lines"] = logs
    (run_dir / f"07_repair_run{run}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    reason_path = run_dir / f"02_reason_run{run}.json"  # a control arm has no reason pass and no appendix
    appendix = passes.appendix(json.loads(reason_path.read_text(encoding="utf-8"))["reasoning"], inp) if reason_path.exists() else ""
    checks_path = run_dir / "04_checks.json"
    version = json.loads(checks_path.read_text(encoding="utf-8")).get("prompt_version", "v2") if checks_path.exists() else "v2"
    o = result["outcomes"]
    title = f"{pid} 감별진단 서술 (DDx Narrative {version}, run {run}, 인용 보정)"
    meta = (f"{md.split(chr(10) + chr(10), 2)[1]} · 보정: {datetime.now():%Y-%m-%d %H:%M}, "
            f"수정 {o['rule_fixed'] + o['repaired'] + o['repaired_marked']}줄, 확인 필요 {o['flagged'] + o['repaired_marked']}줄, "
            f"증거 줄 {result['evidence_added']}개 추가")
    body, notes = render.footnoted(text, inp)
    record_name = f"{pid}_record.html"
    (run_dir / f"08_narrative_run{run}.md").write_text(
        f"# {title}\n\n{meta}\n\n{body}\n\n{render.footnotes_md(notes, record_name)}\n\n{appendix}\n",
        encoding="utf-8")
    report_link = f"{os.path.relpath(report_path(pid), run_dir)}#p1-emr"
    (run_dir / f"08_narrative_run{run}.html").write_text(
        render.narrative_html(title, meta, body, notes, record_name, report_link, inp), encoding="utf-8")
    print(f"repair run {run}: {o} in {result['seconds']}s, evidence lines added {result['evidence_added']} -> {run_dir / f'08_narrative_run{run}.md'}", flush=True)
    for log in logs:
        print(f'  [{log["block"][:14]}] {log["outcome"]}: {log["original"][:70]}', flush=True)
        if log["rule_added"]:
            print(f'      rule: ' + ", ".join(f'{a["value"]} -> {a["source"]}' for a in log["rule_added"]), flush=True)
        if log["outcome"] in ("repaired", "repaired_marked", "flagged"):
            print(f'      {log["final"][:150]}', flush=True)
            print(f'      note: {log.get("repair", {}).get("note", "")[:150]}' + (f' | problems: {log["problems"]}' if log.get("problems") else ""), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Repair the citations a narrative's check flagged: rule, then Qwen, then a mark")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--workers", type=int, default=REPAIR_WORKERS, help="Flagged lines repaired at once")
    parser.add_argument("--verify-workers", type=int, default=verify.WORKERS, help="For the check, when it has to be made first")
    parser.add_argument("--no-evidence", action="store_true", help="Control arm: no evidence lines, documents only")
    args = parser.parse_args()
    repair(args.run_dir, args.run, args.workers, args.verify_workers, not args.no_evidence)


if __name__ == "__main__":
    main()
