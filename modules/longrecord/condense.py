import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from modules.narrative import input_v2, passes_v2, repair_v2
from modules.narrative.llm_call import structured
from modules.narrative.preprocess import load_report

from .chunks import CHUNK_CHARS, split_documents

# Input: a patient id whose pipeline report exists (what modules/narrative/input_v2 reads). Output: prepare(pid)
# writes the Narrative input files (inputs_v2/<PID>_input.json with every document in full, <PID>_input.txt as the
# reason pass will read it) and, for a record longer than one part, output/<PID>/selection.json (each part's answers,
# the kept lines per document, sizes) and output/<PID>/condensed_record.txt. Algorithm: a record of at most
# CHUNK_CHARS characters is left alone and DDx Narrative v2.9 runs as it is. A longer one is cut into parts
# (chunks.split_documents); each part goes to the model twice with the vignette and the candidate names, its lines
# numbered, and the model answers with line ranges and a priority each (prompts/reader.txt) — line numbers only, so
# everything passed on is record text. The two answers are united, the lines Module 3 quoted as evidence are always
# kept, and the selection is cut to NARRATIVE_CHARS by priority (within a priority every part gets an equal share,
# unused share going to the parts that need more). The three v2.9 passes that put the whole record into one request
# (reason, write, repair) then read the kept lines under their documents' own [D#] headings — input_v2.record_text
# is replaced for this process — while the citation check, the record page and narrative_link keep the full text.

OUT = Path(__file__).resolve().parent / "output"
RULES = (Path(__file__).resolve().parent / "prompts" / "reader.txt").read_text(encoding="utf-8").strip()
NARRATIVE_CHARS = int(os.environ.get("LONG_RECORD_NARRATIVE_CHARS", "80000"))
READER_MAX_TOKENS = 32768
RUNS = 2
MAX_RANGE = 60   # lines; a longer range is a part handed back unread, so it is cut to its first lines
GAP = "…"
NOTE = ("NOTE: this record is long ({docs} documents, {chars:,} characters) and was read in {parts} parts. Only the "
        "lines selected as relevant to the diagnosis are shown ({shown} documents). A line with only \"" + GAP + "\" "
        "marks omitted lines, and a document without a selected line is not shown: what is absent here is not "
        "thereby absent from the record.")
_DIFF_NOTE = "※ 압축 표기"  # the line realdata/run_real_case.py puts above an entry that lists changed lines only

_full_record_text = input_v2.record_text


class Range(BaseModel):
    first: int
    last: int
    priority: Literal[1, 2, 3]


class Selection(BaseModel):
    ranges: list[Range] = Field(description="most important first")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def numbered_parts(documents: list[dict]) -> list[dict]:
    """Each part of the record as the text the reader sees and its line numbers: number -> (document id, line index
    in the whole document). Blank lines carry no number."""
    cursor, parts = {}, []
    for docs in split_documents(documents):
        text, where = [], {}
        for d in docs:
            text.append(f'## [{d["id"]}] {d["date"]} {d["name"]}')
            for line in d["text"].splitlines():
                index = cursor.get(d["id"], 0)
                cursor[d["id"]] = index + 1
                if line.strip():
                    where[len(where) + 1] = (d["id"], index)
                    text.append(f"{len(where)}| {line}")
            text.append("")
        parts.append({"text": "\n".join(text), "where": where})
    return parts


def read_part(pid: str, k: int, part: dict, n_parts: int, inp: dict) -> dict:
    """Both answers for one part (kept on disk, so a second run asks only what is missing)."""
    path = OUT / pid / "parts" / f"part_{k:02d}.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["lines"] == len(part["where"]) and all("ranges" in r for r in saved["runs"]):
            return saved
    chars = sum(len(inp_line) for inp_line in part["text"].splitlines())
    target = max(20, round(NARRATIVE_CHARS / n_parts / max(1.0, chars / max(1, len(part["where"])))))
    names = "\n".join(f'- {c["name"]}' for c in inp["candidates"] + inp["declined"])
    prompt = (f'{RULES}\n\n# Clinical vignette\n{inp["vignette"].strip()}\n\n# Candidate diagnoses under consideration\n{names}\n\n'
              f'# Target size\nAbout {target} of the {len(part["where"])} numbered lines of this part.\n\n'
              f'# Part {k} of {n_parts} of the medical record (date order)\n{part["text"]}')
    call = structured(Selection, passes_v2.output_budget(prompt, READER_MAX_TOKENS), timeout=passes_v2.NARRATIVE_TIMEOUT)

    def one(_) -> dict:
        try:
            return {"ranges": [r.model_dump() for r in call(prompt).ranges]}
        except Exception as exc:  # noqa: BLE001 — reported below; a part nobody read stops the step
            return {"error": type(exc).__name__ + ": " + str(exc)[:200]}

    started = time.time()
    with ThreadPoolExecutor(RUNS) as pool:
        runs = list(pool.map(one, range(RUNS)))
    out = {"part": k, "lines": len(part["where"]), "chars": chars, "target_lines": target, "seconds": round(time.time() - started), "runs": runs}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f'  part {k} of {n_parts}: {out["lines"]} lines, {out["seconds"]}s, ranges ' +
          ", ".join(str(len(r["ranges"])) if "ranges" in r else "error" for r in runs), flush=True)
    return out


def _chosen(answer: dict, part: dict) -> dict[tuple[str, int], tuple[int, int]]:
    """(document, line) -> (priority, position in the listing), the better of the two answers for each line."""
    chosen, position = {}, 0
    for run in answer["runs"]:
        for r in run.get("ranges", []):
            for number in range(max(1, r["first"]), min(r["last"], r["first"] + MAX_RANGE - 1, len(part["where"])) + 1):
                key = part["where"][number]
                position += 1
                if key not in chosen or r["priority"] < chosen[key][0]:
                    chosen[key] = (r["priority"], chosen.get(key, (0, position))[1])
    return chosen


def evidence_lines(inp: dict) -> set[tuple[str, int]]:
    """The record lines Module 3 quoted for or against a criterion: always kept."""
    lines = {d["id"]: [_norm(x) for x in d["text"].splitlines()] for d in inp["documents"]}
    found = set()
    for c in inp["candidates"] + inp["declined"]:
        for criterion in c["criteria"]:
            for e in criterion["evidence"]:
                for piece in (_norm(x) for x in e["quote"].splitlines()):
                    if len(piece) >= 4:
                        found |= {(e["doc"], i) for i, line in enumerate(lines.get(e["doc"], [])) if piece in line}
    return found


def fit(chosen: list[dict], forced: set, cost: dict, budget: float) -> set[tuple[str, int]]:
    """The forced lines, then priority by priority what the budget still holds; where a priority does not fit, the
    parts share what is left equally (a part needing less passes its rest on) and each keeps its lines in listed order."""
    kept = set(forced)
    left = budget - sum(cost[k] for k in kept)
    for priority in (1, 2, 3):
        per_part = [sorted((k for k, (p, _) in part.items() if p == priority and k not in kept), key=lambda k: part[k][1])
                    for part in chosen]
        sizes = [sum(cost[k] for k in keys) for keys in per_part]
        if sum(sizes) <= left:
            kept |= {k for keys in per_part for k in keys}
            left -= sum(sizes)
            continue
        order = sorted(range(len(per_part)), key=lambda i: sizes[i])
        for n, i in enumerate(order):
            share, used = left / (len(order) - n), 0
            for k in per_part[i]:
                if used + cost[k] > share:
                    break
                kept.add(k)
                used += cost[k]
            left -= used
        break
    return kept


def with_titles(kept: set, inp: dict) -> dict[str, list[int]]:
    """Kept line indices per document, plus the title of each entry a kept line stands under (and the changed-lines
    notice above it) and the header row of a csv."""
    out = {}
    for d in inp["documents"]:
        mine = {i for doc, i in kept if doc == d["id"]}
        if not mine:
            continue
        lines = d["text"].splitlines()
        for i in sorted(mine):
            if d["name"].endswith(".csv"):
                mine.add(0)
                continue
            title = next((j for j in range(i, -1, -1) if lines[j].startswith("## ")), None)
            if title is not None:
                mine.add(title)
                if title > 0 and lines[title - 1].startswith(_DIFF_NOTE):
                    mine.add(title - 1)
        out[d["id"]] = sorted(mine)
    return out


def condensed_text(inp: dict, kept: dict[str, list[int]], parts: int) -> str:
    """input_v2.record_text with the kept lines only."""
    out = ["## [V] Clinical vignette", inp["vignette"].strip(), "", "## Medical record documents (date order)",
           NOTE.format(docs=len(inp["documents"]), chars=sum(len(d["text"]) for d in inp["documents"]), parts=parts, shown=len(kept)), ""]
    for d in inp["documents"]:
        if d["id"] not in kept:
            continue
        lines, last = d["text"].splitlines(), -1
        out.append(f'### [{d["id"]}] {d["date"]} {d["name"]}')
        for i in kept[d["id"]]:
            if any(x.strip() for x in lines[last + 1:i]):
                out.append(GAP)
            out.append(lines[i].rstrip())
            last = i
        if any(x.strip() for x in lines[last + 1:]):
            out.append(GAP)
        out.append("")
    return "\n".join(out)


def select(pid: str, inp: dict) -> dict:
    """The kept lines of a long record: {"kept": document -> line indices, "parts": n, ...}; saved as selection.json."""
    parts = numbered_parts(inp["documents"])
    print(f'{pid}: record of {sum(len(d["text"]) for d in inp["documents"]):,} characters in {len(inp["documents"])} documents, '
          f'read in {len(parts)} parts of at most {CHUNK_CHARS:,}', flush=True)
    with ThreadPoolExecutor(len(parts)) as pool:
        answers = list(pool.map(lambda kp: read_part(pid, kp[0], kp[1], len(parts), inp), enumerate(parts, 1)))
    unread = [a["part"] for a in answers if not any("ranges" in r for r in a["runs"])]
    if unread:
        raise RuntimeError(f"no answer for part(s) {unread} of the record; run again to ask only those")
    chosen = [_chosen(a, p) for a, p in zip(answers, parts)]
    forced = evidence_lines(inp)
    lines = {d["id"]: d["text"].splitlines() for d in inp["documents"]}
    cost = {k: len(lines[k[0]][k[1]]) + 1 for k in forced | {k for part in chosen for k in part}}
    budget = 0.92 * NARRATIVE_CHARS - len(inp["vignette"])
    while True:  # titles, headings and gap marks are not in the line costs: shrink until the text itself fits
        kept = with_titles(fit(chosen, forced, cost, budget), inp)
        text = condensed_text(inp, kept, len(parts))
        if len(text) <= NARRATIVE_CHARS or budget < 2000:
            break
        budget *= 0.93
    counts = {p: sum(1 for part in chosen for pr, _ in part.values() if pr == p) for p in (1, 2, 3)}
    result = {"pid": pid, "record_chars": sum(len(d["text"]) for d in inp["documents"]), "documents": len(inp["documents"]),
              "parts": len(parts), "chunk_chars": CHUNK_CHARS, "narrative_chars": NARRATIVE_CHARS,
              "selected_lines_by_priority": counts, "evidence_lines": len(forced),
              "kept_lines": sum(len(v) for v in kept.values()), "kept_documents": len(kept), "condensed_chars": len(text),
              "kept": kept}
    (OUT / pid).mkdir(parents=True, exist_ok=True)
    (OUT / pid / "selection.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / pid / "condensed_record.txt").write_text(text, encoding="utf-8")
    print(f'{pid}: selected lines by priority {counts}, evidence lines {len(forced)}; kept {result["kept_lines"]} lines of '
          f'{result["kept_documents"]} documents, {len(text):,} characters shown to the narrative', flush=True)
    return result


def install(kept: dict[str, list[int]], parts: int) -> None:
    """Make the v2.9 passes of this process read the kept lines where they read the whole record."""
    def record_text(inp: dict) -> str:
        return condensed_text(inp, kept, parts)

    def example_terms_not_in_input(text: str, inp: dict) -> list[str]:  # the patient's own terms: from the full record
        term = passes_v2._TERM
        example = {t.lower() for t in term.findall(passes_v2.style_example())}
        own = {t.lower() for t in term.findall(_full_record_text(inp) + " " + " ".join(c["name"] for c in inp["candidates"] + inp["declined"]))}
        return sorted((example & {t.lower() for t in term.findall(text)}) - own)

    input_v2.record_text = passes_v2.record_text = repair_v2.record_text = record_text
    passes_v2.example_terms_not_in_input = example_terms_not_in_input


def prepare(pid: str) -> dict:
    """Write the Narrative input of a patient and, when the record is longer than one part, switch this process to
    the kept lines. Returns {"condensed": bool, ...}."""
    inp = input_v2.build_full_input(load_report(input_v2.report_path(pid)))
    input_v2.OUT_DIR.mkdir(parents=True, exist_ok=True)
    (input_v2.OUT_DIR / f"{pid}_input.json").write_text(json.dumps(inp, ensure_ascii=False, indent=1), encoding="utf-8")
    result = {"condensed": False, "record_chars": len(_full_record_text(inp))}
    if result["record_chars"] > CHUNK_CHARS:
        result = select(pid, inp) | {"condensed": True}
        install(result["kept"], result["parts"])
    else:
        print(f'{pid}: record of {result["record_chars"]:,} characters fits one part — DDx Narrative v2.9 unchanged', flush=True)
    (input_v2.OUT_DIR / f"{pid}_input.txt").write_text(input_v2.full_input_text(inp), encoding="utf-8")
    return result
