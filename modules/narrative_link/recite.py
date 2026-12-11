import argparse
import csv
import hashlib
import json
import os
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .llm import asker

# Input: one frozen DDx Narrative v2.9 note (modules/narrative/output/v2/<run>/08_narrative_run1.md), whose cited
# lines end with footnote marks that point to whole documents (D#), evidence lines (E#) or the vignette (V), and the
# patient's input JSON (documents with id, date, file name and text). Output: under output/<backend>/<PID>/ the same
# note with its citations attached again — every finding of a cited line (a clause between commas) followed by the
# marks of the record sentences that state it, each footnote giving `date, file (exam), "sentence"` — as recited.md,
# the per-finding detail as recited.json, the lines before and after as compare.md, and every model answer in
# calls.jsonl (reused on a second run). The note's wording is not changed.
# Algorithm: the candidate sentences of a finding are the lines (rows, for a csv) of the documents its line cited.
# A rule anchors values: a value of the finding that exactly one candidate sentence holds (sharing a Latin term with
# the finding where it has one; a csv row preferred over a note line that repeats the value) is attached whatever
# the model says. Every finding is then asked to the model: the finding, its line, the
# diagnosis the line discusses and the numbered candidate sentences go in, the kind of finding (fact / absence /
# not_a_fact) and sentence numbers come out, so a footnote is always record text. The question is asked twice and a
# third time when the two answers differ; a sentence stands when two answers chose it. A fact for which no cited
# document yields a sentence is asked once more against the whole record, and is marked (확인 필요) when that fails
# too. First run, 2026-11-23: a rule alone settled 69 of 413 findings (a located value, or two Latin terms
# co-occurring in one sentence) and the model was asked only the rest; on the three notes read, 14 of the 25
# rule-settled findings had a sentence for their value only and none for the rest of the finding, and three
# term matches attached a sentence that names the test without stating the finding. Hence the anchor-only rule; the
# term rule is no longer applied.

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "modules" / "narrative" / "output" / "v2"
INPUTS = ROOT / "modules" / "narrative" / "output" / "inputs_v2"
OUT = Path(__file__).resolve().parent / "output"
WORKERS = {"qwen": 16}  # threads; the requests in flight are bounded in llm.py
MAX_TOKENS = {"qwen": 16384}


class _Runs(dict):
    """Patient id -> the name of the v2.9 run folder whose note is worked on: what run.py set for --run-dir, else
    the patient's newest run folder that holds a repaired note (08_narrative_run1.md)."""

    def __missing__(self, pid: str) -> str:
        found = sorted(p.name for p in V2.glob(f"{pid}_*")
                       if re.fullmatch(rf"{pid}_\d{{8}}_\d{{6}}", p.name) and (p / "08_narrative_run1.md").exists())
        if not found:
            raise FileNotFoundError(f"no DDx Narrative v2.9 run of {pid} with 08_narrative_run1.md under {V2}")
        self[pid] = found[-1]
        return found[-1]


RUNS = _Runs()

_MARK = re.compile(r"\s*\[(\d+)\]")
_NOTE = re.compile(r"^- \[(\d+)\] .* → \[([A-Z]\d*)\]\(", re.M)
_LABEL = re.compile(r"^([^:\[\]]{1,80}?): (.*)$")
_RANK_HEAD = re.compile(r"^\d+순위\s+(.*)$")
_EXAM = re.compile(r"^\[ 검사일: .+? - 결과확정일: \S+ - (.+) \]$")
_NUM = re.compile(r"(?<![A-Za-z\d.,])\d[\d,]*(?:\.\d+)?")
_NOISE = re.compile(r"\d{4}[-.]\d{2}[-.]\d{2}|입원\s*\d+(?:~\d+)?\s*일차|\d+\s*순위|\d+~\d+위|HD\s?\d+"
                    r"|[×x]\s?10(?:\^\d+|[⁰¹²³⁴⁵⁶⁷⁸⁹]+)")
_ENG = re.compile(r"[A-Za-z][A-Za-z0-9\-]{2,}")
_STOP = {"with", "from", "and", "the", "for", "not", "without", "after", "before", "level", "test", "high", "low",
         "none", "via", "per", "day", "min", "mmhg", "bpm", "mmol", "iu", "ng", "dl", "ml", "ul", "mg", "mcg"}

RULES = """You attach record sentences to one finding of a clinical note. The note is a differential-diagnosis note about one
patient, written in Korean note form. You are given one line of the note, the finding of that line to work on, and
numbered sentences of the patient's record with the document each comes from.

First decide what the finding is:
- "fact": it states something about the patient that a record sentence can state — a symptom, sign, history,
  exposure, test result, treatment, course, or a plan or assessment that the record itself wrote down.
- "absence": it says that something was not done, not reported, not recorded or is unknown (미시행, 미보고, 미확인,
  기록 없음, 병력 없음).
- "not_a_fact": it is only the note writer's own reasoning — a ranking judgement (…로 유지, 낮음, 뒤로), a mechanism,
  a diagnosis name, or a test or action the writer proposes.
A finding that states patient facts and ends with a judgement is a "fact": work on its facts and ignore the judgement.

Then choose sentences:
- for a "fact", the sentences that state it — the fewest that together cover the finding, one sentence per value when
  the finding gives several values or a trend. Paraphrase and translation between Korean and English count. A
  sentence that only mentions the same topic without stating the finding does not count.
- for an "absence", a sentence only if one says so in words (pending, not done, 없음); otherwise none.
- for "not_a_fact", none.
If the finding is a "fact" and the chosen sentences do not state all of it, name the part they do not state in
`missing`, in the finding's language; otherwise leave `missing` empty.
Judge only by the sentences given, never by what you know of medicine. Give sentence numbers only. Output the JSON only."""


class Pick(BaseModel):
    kind: Literal["fact", "absence", "not_a_fact"]
    sentences: list[int] = Field(description="numbers of the record sentences that state the finding; empty when none")
    missing: str = Field(description="the part of a fact the chosen sentences do not state; empty when all of it is stated")


def split_findings(content: str) -> list[str]:
    """The clauses of a line's content between commas that are outside brackets."""
    parts, depth, cur = [], 0, ""
    for i, ch in enumerate(content):
        depth += ch in "(["
        depth -= ch in ")]"
        in_number = content[i - 1:i].isdigit() and content[i + 1:i + 2].isdigit()  # 1,000 is one number
        if ch == "," and depth <= 0 and not in_number:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    parts.append(cur.strip())
    return [p for p in parts if p]


def read_note(path: Path) -> tuple[list[dict], str]:
    """The note's body as line records (cited "- " lines carry label, hypothesis, findings and source ids) and the
    block of merged candidates that follows the footnotes, if any."""
    text = path.read_text(encoding="utf-8")
    body, rest = text.split("\n각주", 1)
    source = {m.group(1): m.group(2) for m in _NOTE.finditer(rest)}
    merged = "함께 묶은 후보" + rest.split("\n함께 묶은 후보", 1)[1].split("\n근거 (추론", 1)[0] if "\n함께 묶은 후보" in rest else ""
    lines, block = [], ""
    for raw in body.splitlines():
        rec = {"raw": raw, "block": block, "cited": False}
        if raw.strip() and not raw.startswith("- ") and not raw.startswith("#") and not raw.startswith("출처:"):
            block = rec["block"] = raw.strip()
        elif raw.startswith("- ") and _MARK.search(raw):
            plain = _MARK.sub("", raw[2:]).strip()
            label, content = None, plain
            if block != "핵심 소견" and (m := _LABEL.match(plain)):
                label, content = m.group(1), m.group(2)
            rank = _RANK_HEAD.match(block)
            rec.update(cited=True, label=label, content=content, plain=plain,
                       hypothesis=rank.group(1) if rank else (label if block.startswith("4~10") else None),
                       sources=[source[n] for n in dict.fromkeys(_MARK.findall(raw)) if n in source],
                       findings=split_findings(content))
        lines.append(rec)
    return lines, merged.strip()


def numbers(text: str) -> list[str]:
    """The values of a text that can locate a sentence: dates, hospital days and ranks are left out, and a single
    digit locates nothing."""
    found = [m.group(0).replace(",", "").rstrip(".") for m in _NUM.finditer(_NOISE.sub(" ", text))]
    return list(dict.fromkeys(n for n in found if len(n.replace(".", "")) >= 2))


def terms(text: str) -> set[str]:
    return {w.lower() for w in _ENG.findall(text)} - _STOP


def record_sentences(inp: dict) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """D# -> its sentences (a text line, or a csv row shown as its fields without the date) and D# -> the label a
    footnote gives the document: `date, file (exam)`."""
    by_doc, label = {}, {}
    for d in inp["documents"]:
        rows = d["text"].lstrip("\ufeff").splitlines()  # some csv files begin with a byte-order mark
        is_csv = d["name"].endswith(".csv")
        exam = _EXAM.match(rows[0].strip()) if rows else None
        name = d["name"] + (" (" + re.sub(r"\s+", " ", re.sub(r"[(),]", " ", exam.group(1))).strip() + ")" if exam else "")
        label[d["id"]] = f'{d["date"]}, {name}'
        out = []
        skip = 1 if is_csv and rows and rows[0].lower().startswith("date,") else 0
        for i, raw in enumerate(rows, 1):
            if (is_csv and i == 1) or not re.search(r"[0-9A-Za-z가-힣]", raw):
                continue
            shown = ", ".join(c.strip() for c in next(csv.reader([raw]))[skip:] if c.strip()) if is_csv else raw.strip()
            out.append({"key": f'{d["id"]}:{i}', "doc": d["id"], "line": i, "text": shown, "raw": raw, "csv": is_csv,
                        "nums": set(numbers(shown)), "low": shown.lower()})
        by_doc[d["id"]] = out
    return by_doc, label


def value_sentences(finding: str, cands: list[dict]) -> list[dict]:
    """The sentences that hold a value of the finding: for each value, the one candidate sentence that holds it."""
    tms, picked = terms(finding), []
    for n in numbers(finding):
        has = [s for s in cands if n in s["nums"]]
        shared = [s for s in has if any(t in s["low"] for t in tms)]
        specific = "." in n or len(n) >= 3  # a two-digit integer alone is too common to locate a sentence
        pool = shared or (has if specific else [])
        rows = [s for s in pool if s["csv"]]
        pool = rows if len(pool) > 1 and len(rows) == 1 else pool
        if len(pool) == 1:
            picked.append(pool[0])
    return list({s["key"]: s for s in picked}.values())


def build_prompt(line: dict, finding: str, cands: list[dict], docs: dict[str, str]) -> str:
    listing, last = [], None
    for i, s in enumerate(cands, 1):
        if s["doc"] != last:
            listing.append(f'## {docs[s["doc"]]}')
            last = s["doc"]
        listing.append(f'[{i}] {s["text"]}')
    kind = " / ".join(x for x in (line["block"], line["label"] if line["label"] != line["hypothesis"] else None) if x)
    return (f'{RULES}\n\nDiagnosis the line discusses: {line["hypothesis"] or "none (a line about the patient as a whole)"}\n'
            f'Kind of line: {kind}\nLine: {line["plain"]}\nFinding to work on: {finding}\n\nRecord sentences:\n' + "\n".join(listing))


class Calls:
    """Model answers on disk, one JSON line per (prompt, run): a second run of the script asks only what is missing.
    With CACHE_ONLY=1 in the environment nothing is asked: a prompt without a cached answer comes back as an error
    row, as a failed request does, so the outputs can be rendered again without a model host. A request that ran to
    the token limit on all its tries is kept too and not asked again: it fails the same way each time and each try
    takes minutes."""

    def __init__(self, path: Path, backend: str, cls: type[BaseModel] = Pick):
        self.path, self.lock, self.done = path, threading.Lock(), {}
        self.ask = asker(backend, cls, MAX_TOKENS[backend])
        if path.exists():
            for row in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
                if "answer" in row or "finish_reason=length" in row.get("error", ""):
                    self.done.setdefault((row["key"], row["run"]), row)
                if "answer" in row:
                    self.done[(row["key"], row["run"])] = row

    def get(self, prompt: str, run: int, tag: str) -> dict:
        key = hashlib.sha1(prompt.encode()).hexdigest()[:16]
        if (key, run) in self.done:
            return self.done[(key, run)]
        if os.environ.get("CACHE_ONLY") == "1":
            return {"key": key, "run": run, "tag": tag, "error": "not cached (CACHE_ONLY)"}
        try:
            obj, meta = self.ask(prompt)
            row = {"key": key, "run": run, "tag": tag, "answer": obj.model_dump(), **meta}
        except Exception as exc:  # the request failed after its retries: the finding stays open, the error is kept
            row = {"key": key, "run": run, "tag": tag, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
        with self.lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if "answer" in row or "finish_reason=length" in row["error"]:
                self.done[(key, run)] = row
        return row


def vote(calls: Calls, prompt: str, cands: list[dict], tag: str) -> dict:
    """Two answers, a third when they differ: the kind two answers share and the sentences two answers chose."""
    rows = [calls.get(prompt, run, tag) for run in (1, 2)]
    answers = [r["answer"] for r in rows if "answer" in r]
    same = len(answers) == 2 and answers[0]["kind"] == answers[1]["kind"] and set(answers[0]["sentences"]) == set(answers[1]["sentences"])
    if not same:
        rows.append(calls.get(prompt, 3, tag))
        answers = [r["answer"] for r in rows if "answer" in r]
    kinds = Counter(a["kind"] for a in answers)
    kind, n = kinds.most_common(1)[0] if kinds else (None, 0)
    out = {"runs": len(rows), "errors": [r["error"] for r in rows if "error" in r], "first_two_same": same,
           "answers": answers, "kind": kind if n >= 2 else None, "sentences": [], "missing": ""}
    if out["kind"]:
        chosen = Counter(i for a in answers if a["kind"] == kind for i in set(a["sentences"]) if 1 <= i <= len(cands))
        out["sentences"] = [cands[i - 1] for i in sorted(chosen) if chosen[i] >= 2]
        gaps = [a["missing"].strip() for a in answers if a["kind"] == kind and a["missing"].strip()]
        out["missing"] = gaps[0] if len(gaps) >= 2 else ""
    return out


def recite(pid: str, backend: str) -> dict:
    out_dir = OUT / backend / pid
    out_dir.mkdir(parents=True, exist_ok=True)
    inp = json.loads((INPUTS / f"{pid}_input.json").read_text(encoding="utf-8"))
    lines, merged = read_note(V2 / RUNS[pid] / "08_narrative_run1.md")
    by_doc, doc_label = record_sentences(inp)
    doc_of = {e["id"]: e["doc"] for c in inp["candidates"] + inp["declined"] for cr in c["criteria"] for e in cr["evidence"]}
    everything = [s for d in inp["documents"] for s in by_doc[d["id"]]]
    order = {s["key"]: i for i, s in enumerate(everything)}  # record order, for the marks of a finding
    calls = Calls(out_dir / "calls.jsonl", backend)

    items = []  # one per finding of a cited line
    for li, line in enumerate(lines):
        if not line["cited"]:
            continue
        cited_docs = list(dict.fromkeys(d for d in (s if s.startswith("D") else doc_of.get(s) for s in line["sources"]) if d in by_doc))
        cands = [s for d in cited_docs for s in by_doc[d]] or everything
        for fi, finding in enumerate(line["findings"]):
            item = {"line": li, "index": fi, "finding": finding, "how": None, "kind": None, "sentences": [], "missing": "",
                    "whole_record": not cited_docs, "anchors": value_sentences(finding, cands)}
            items.append((item, line, cands))

    def ask(entry: tuple) -> None:
        item, line, cands = entry
        v = vote(calls, build_prompt(line, item["finding"], cands, doc_label), cands, f'{pid} L{item["line"]}.{item["index"]}')
        if v["kind"] == "fact" and not v["sentences"] and not item["anchors"] and not item["whole_record"]:
            item["first_scope"] = {k: v[k] for k in ("runs", "errors", "first_two_same", "answers")}
            v = vote(calls, build_prompt(line, item["finding"], everything, doc_label), everything, f'{pid} L{item["line"]}.{item["index"]} record')
            item["whole_record"] = True
        chosen = {s["key"] for s in v["sentences"]}
        item["anchors_model_chose"] = sum(s["key"] in chosen for s in item["anchors"])
        merged = {s["key"]: s for s in item["anchors"] + v["sentences"]}
        item.update(kind="fact" if item["anchors"] else v["kind"], sentences=sorted(merged.values(), key=lambda s: order[s["key"]]),
                    missing=v["missing"], how="value+model" if item["anchors"] else "model", runs=v["runs"],
                    errors=v["errors"], first_two_same=v["first_two_same"], answers=v["answers"], model_kind=v["kind"])
        print(f'  {pid} {backend} L{item["line"]}.{item["index"]} {item["kind"]} {len(item["sentences"])} sentence(s)'
              f'{" (whole record)" if item["whole_record"] else ""}: {item["finding"][:50]}', flush=True)

    print(f"{pid} {backend}: {len(items)} findings in {sum(l['cited'] for l in lines)} cited lines; "
          f"{sum(bool(e[0]['anchors']) for e in items)} with a value anchor", flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS[backend]) as pool:
        list(pool.map(ask, items))

    # the note again, each finding followed by its marks; footnotes numbered by first appearance
    numbers_of, notes, text = {}, [], []
    per_line: dict[int, list[dict]] = {}
    for item, _, _ in items:
        per_line.setdefault(item["line"], []).append(item)
    for li, line in enumerate(lines):
        if not line["cited"]:
            text.append(line["raw"])
            continue
        parts = []
        for item in per_line[li]:
            marks = ""
            for s in item["sentences"]:
                if s["key"] not in numbers_of:
                    numbers_of[s["key"]] = len(numbers_of) + 1
                    notes.append(f'- [{numbers_of[s["key"]]}] {doc_label[s["doc"]]}, "{s["text"]}"')
                marks += f'[{numbers_of[s["key"]]}]'
            open_fact = item["kind"] is None or (item["kind"] == "fact" and not item["sentences"])
            flag = " (확인 필요)" if open_fact else (f' (확인 필요: {item["missing"]})' if item["missing"] else "")
            body, dot = (item["finding"][:-1], ".") if item["finding"].endswith(".") else (item["finding"], "")
            parts.append(body + marks + flag + dot)
            item["marks"] = [numbers_of[s["key"]] for s in item["sentences"]]
        line["recited"] = "- " + (f'{line["label"]}: ' if line["label"] else "") + ", ".join(parts)
        text.append(line["recited"])
    title = text[0].replace("인용 보정", "인용 재부착") if text else ""
    note = "\n".join([title, "", f"원본: {RUNS[pid]}/08_narrative_run1.md · 인용 재부착: {backend} · 글은 그대로이고 인용만 다시 붙임", *text[2:]]).rstrip()
    note += "\n\n각주 (기록 일자, 서식명, \"소견이 적힌 문장\")\n" + "\n".join(notes) + ("\n\n" + merged if merged else "") + "\n"
    (out_dir / "recited.md").write_text(note, encoding="utf-8")
    compare = [f"# {pid} 인용 재부착 전후 ({backend})", ""]
    for line in lines:
        if line["cited"]:
            compare += ["전: " + line["raw"], "후: " + line["recited"], ""]
    (out_dir / "compare.md").write_text("\n".join(compare) + "\n각주\n" + "\n".join(notes) + "\n", encoding="utf-8")

    detail = [{**{k: v for k, v in item.items() if k not in ("sentences", "anchors")}, "anchors": [s["key"] for s in item["anchors"]],
               "block": line["block"], "label": line["label"], "hypothesis": line["hypothesis"], "line_text": line["plain"],
               "sentences": [{"key": s["key"], "doc": s["doc"], "line": s["line"], "label": doc_label[s["doc"]], "text": s["text"]}
                             for s in item["sentences"]]} for item, line, _ in items]
    kinds = Counter(d["kind"] or "undecided" for d in detail)
    facts = [d for d in detail if d["kind"] == "fact"]
    model = detail
    stats = {"pid": pid, "backend": backend, "cited_lines": sum(l["cited"] for l in lines), "findings": len(detail),
             "with_value_anchor": sum(bool(d["anchors"]) for d in detail), "anchor_sentences": sum(len(d["anchors"]) for d in detail),
             "anchor_sentences_model_also_chose": sum(d.get("anchors_model_chose", 0) for d in detail), "kinds": dict(kinds),
             "facts": len(facts), "facts_with_sentence": sum(bool(d["sentences"]) for d in facts),
             "facts_open": sum(not d["sentences"] for d in facts) + kinds.get("undecided", 0),
             "facts_part_missing": sum(bool(d["missing"]) for d in facts),
             "found_only_in_whole_record": sum(bool(d["sentences"]) and d["whole_record"] and "first_scope" in d for d in facts),
             "marks": sum(len(d["sentences"]) for d in detail), "footnotes": len(notes),
             "model_first_two_same": sum(bool(d.get("first_two_same")) for d in model),
             "model_errors": sum(len(d.get("errors") or []) for d in model)}
    done = [r for r in calls.done.values() if "seconds" in r]
    stats["requests"] = len(done)
    stats["request_seconds_median"] = sorted(r["seconds"] for r in done)[len(done) // 2] if done else None
    stats["completion_tokens_median"] = sorted(r["completion_tokens"] or 0 for r in done)[len(done) // 2] if done else None
    (out_dir / "recited.json").write_text(json.dumps({"stats": stats, "findings": detail}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False), flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Attach record sentences to the findings of the frozen v2.9 notes")
    parser.add_argument("patients", nargs="+")
    parser.add_argument("--backend", choices=("qwen",), default="qwen")
    args = parser.parse_args()
    for pid in args.patients:
        recite(pid, args.backend)


if __name__ == "__main__":
    main()
