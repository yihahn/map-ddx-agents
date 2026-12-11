import re
import time
from concurrent.futures import ThreadPoolExecutor

from typing import Literal

from pydantic import BaseModel, Field

from .llm_call import get_llm
from .llm_call import structured as _structured

from .input_v2 import count_tokens, record_text
from .prompts_v3 import CAUSE_RULES, REASON_RULES, WRITE_RULES, style_example
from .render_v2 import split_citations
from .verify_v3 import states_facts

# Copied from the first version's passes.py so that this file does not import it.
_ID_LIST = re.compile(r"\s*\[(?:(?:V|D\d+|E\d+|C\d+|X\d+)(?:,\s*)?)+\]")
_BARE_ID = re.compile(r"(?<![A-Za-z0-9])([CXDE]\d+)(?![A-Za-z0-9])")


def _plain(text: str, name: dict, place: dict) -> str:
    """Free text from the reason pass with id tags removed and bare ids replaced: candidates by their names,
    documents and evidence lines by the date and file they come from. The model writes ids into its sentences
    although the schema has separate id fields ("D18의 ..." inside a sentence, measured on PT07 and PT10), and the
    writer must not see them."""
    text = _ID_LIST.sub("", text)
    return _BARE_ID.sub(lambda m: place.get(m.group(1)) or name.get(m.group(1), m.group(1)), text)

# v3 (2026-11-26): a copy of passes_v2.py with the prompts of prompts_v3 and four code changes — an entry carries
# consequence_ids (candidates it explains, left out of the ranking, written as the 동반: line and in the appendix);
# dedupe() drops an entry whose candidate the ranking already holds (the 11-23 PT10 run repeated rank 2 at rank 10)
# and renumbers; the write pass is retried when the text has the wrong number of blocks or a block per candidate under
# 4~10위 (the 11-25 PT03 note wrote ranks 4-10 as five-line blocks, which v2 only reported); the ranking may hold one
# entry or more, not three or more.
# v3.1: the write pass is also retried when a fact line carries no source bracket (uncited_lines) — such a line
# never reaches the citation check (the v3.1 PT03 test wrote all seven 4~10위 lines and three more without sources).
# v3.2: the retry names the uncited lines to the writer and the attempt with the fewest problems is kept (the v3.1
# retry repeated the same prompt and kept the last attempt: PT06 went from 2 uncited lines to 13); what stays uncited
# is checked by verify_v3 and repair_v3.
# v3.4: the Reasoning schema is the v3.2 one again; whether the cause of the rank 1 diagnosis is open is asked in a
# call of its own (cause), after the ranking is chosen, and reaches the writer as the 원인 미확정 line of rank 1.
# v3.5: the cause call is asked CAUSE_CALLS times and the cause is open only when most calls say so; the writer gets
# the cause-free mechanism but not the phrase — mark_open_cause appends 원인 미확정 to the 판단 line of rank 1.
# Input: the full Narrative input (input_v2: dict and text). Output: the reason pass — one structured Reasoning per
# run (key finding, key negatives, a ranking of up to ten candidates with cited evidence, management notes) — and
# the write pass, which turns one Reasoning into the six-paragraph Korean bedside text and is checked by code for
# format. Algorithm: the reason pass uses collapse's streamed guided-JSON call over the whole material; the write
# pass sees the style example, this patient's vignette and record documents, and the Reasoning with every id
# resolved to a name or a quoted record line (a folded entry under the broader name the reasoning chose, its members
# named in the appendix only), so it can state values and dates exactly while ids never reach the prose. Checks that fail the text (empty, truncated, markup, ids, stray Chinese characters) trigger a new attempt; the rest are reported for review,
# including English terms that occur in the style example and the text but nowhere in this patient's input. Each
# call's output budget is the cap or what the host's context leaves after its prompt, and the calls use a long read
# timeout because a request preempted on a full KV cache streams nothing while it waits. Each "- " line of the text
# ends with its sources ([E12, D3]); the checks run on the text without them, and a cited id the reasoning never
# used is reported.

REASON_MAX_TOKENS = 65536  # output caps: thinking plus the answer; 40960 was reached by half the v2.3 calls
WRITE_MAX_TOKENS = 65536
CAUSE_MAX_TOKENS = 16384
CAUSE_CALLS = 3  # v3.5: the cause is open only when most of these calls say so
NARRATIVE_TIMEOUT = 3600  # seconds between streamed chunks
WRITE_ATTEMPTS = 3
RETRY_ON = {"empty", "truncated", "markup", "id_tags", "cjk", "paragraphs", "rank_blocks", "uncited"}


# Field order is decoding order: text before ids, points before mechanism and test, so each verdict is conditioned
# on its own reasoning (the collapse convention). Strings carry no length bound (a bound cuts mid-word under guided
# decoding); the rules ask for one sentence per point.
class Claim(BaseModel):
    text: str
    evidence_ids: list[str] = Field(description="ids from the material: V, D#, E#")


class RankedCandidate(BaseModel):
    rank: int
    candidate_id: str = Field(description="C# or X#, or NEW for a diagnosis that is not in the list")
    name: str
    grouped_ids: list[str] = Field(description="other C#/X# folded into this entry: the same hypothesis or a subtype of it, and every point made for the entry holds for them")
    consequence_ids: list[str] = Field(description="C#/X# that name a state, organ injury or complication this entry itself produces; left out of the ranking. Never a different cause")
    points_for: list[Claim] = Field(min_length=1, max_length=5)
    points_against: list[Claim] = Field(max_length=3)
    mechanism: str | None = Field(description="ranks 1-3: how this diagnosis explains the findings together; null for ranks 4-10")
    decisive_test: str | None = Field(description="the one test the record lacks that would settle it; null when the record already establishes the candidate or no feasible test would change its standing")
    no_test_reason: str | None = Field(description="ranks 1-3 with decisive_test null: one sentence on why no further test is needed; null otherwise")
    test_caveat: str | None = Field(description="ranks 1-3 with a decisive_test: what could make the test mislead here or how to request it; null otherwise")


class Reasoning(BaseModel):
    key_finding: Claim
    key_negatives: list[Claim] = Field(max_length=4)
    ranking: list[RankedCandidate] = Field(min_length=1, max_length=10)
    management_notes: list[Claim] = Field(max_length=4)


def output_budget(prompt: str, cap: int) -> int:
    """Output tokens for one call: the cap, or what the active host's context leaves after the prompt (estimated
    at two characters per token when the host cannot count)."""
    from modules.backends import ACTIVE, BACKENDS
    n = count_tokens(prompt)
    room = BACKENDS[ACTIVE].context - (n if n is not None else len(prompt) // 2) - 1024
    return max(8192, min(cap, room))


def reason(material: str, run: int) -> dict:
    """One structured judgement over the full material; errors are returned, not raised."""
    prompt = REASON_RULES + "\n\n# Material\n\n" + material
    budget = output_budget(prompt, REASON_MAX_TOKENS)
    call = _structured(Reasoning, budget, timeout=NARRATIVE_TIMEOUT)
    print(f"reason run {run}: output budget {budget} tokens", flush=True)
    t0 = time.time()
    try:
        out = {"reasoning": call(prompt).model_dump(), "seconds": round(time.time() - t0)}
        out["dropped_duplicates"] = dedupe(out["reasoning"])
        print(f"reason run {run}: {out['seconds']}s, top 3 = "
              f"{[(r['candidate_id'], r['name']) for r in out['reasoning']['ranking'][:3]]}", flush=True)
    except Exception as exc:
        out = {"error": str(exc)[:300], "seconds": round(time.time() - t0)}
        print(f"reason run {run}: failed after {out['seconds']}s: {out['error']}", flush=True)
    return out


class Trigger(BaseModel):
    name: str
    record: Literal["established", "present_unattributed", "excluded_by_test", "denied_by_patient", "not_recorded"]


class CauseSearch(BaseModel):
    triggers: list[Trigger] = Field(max_length=6)
    status: Literal["established", "none", "open"]
    open_cause: str | None = Field(description="status open: one Korean sentence naming the history to retake or the test that would find the cause; null otherwise")
    mechanism: str | None = Field(description="status open: one Korean sentence on how the diagnosis itself produces the findings, no trigger written as its cause; null otherwise")


def cause(material: str, reasoning: dict, calls: int = CAUSE_CALLS) -> dict:
    """Whether the record establishes the cause of the rank 1 diagnosis (CAUSE_RULES), asked `calls` times: the cause
    is open only when more than half of the calls that answered say open and name what to look for; the first such
    call gives open_cause and the mechanism that names no cause. Every call is kept under "calls". Errors are
    returned, not raised: the note is then written without 원인 미확정."""
    first = reasoning["ranking"][0]
    prompt = (CAUSE_RULES + "\n\n# Material\n\n" + material + "\n\n# Diagnosis ranked first\n\n" + first["name"]
              + "\n" + "\n".join("- " + c["text"] for c in first["points_for"]))
    call = _structured(CauseSearch, output_budget(prompt, CAUSE_MAX_TOKENS), timeout=NARRATIVE_TIMEOUT)

    def one(_: int) -> dict:
        t0 = time.time()
        try:
            out = call(prompt).model_dump()
            if out["status"] != "open" or not out["open_cause"]:
                out["open_cause"] = out["mechanism"] = None
        except Exception as exc:
            out = {"error": str(exc)[:300], "open_cause": None, "mechanism": None}
        return out | {"seconds": round(time.time() - t0)}

    t0 = time.time()
    with ThreadPoolExecutor(calls) as pool:
        outs = list(pool.map(one, range(calls)))
    answered = [o for o in outs if "status" in o]
    opens = [o for o in answered if o["open_cause"]]
    if not answered:
        out = {"error": outs[0]["error"], "open_cause": None, "mechanism": None}
    elif len(opens) * 2 > len(answered):
        out = dict(opens[0])
    else:  # the first call that found the cause settled, or an open call outvoted: written as not open
        out = dict(next((o for o in answered if not o["open_cause"]), answered[0])) | {"open_cause": None, "mechanism": None}
    out |= {"diagnosis": first["name"], "votes": {"open": len(opens), "of": len(answered)},
            "calls": outs, "seconds": round(time.time() - t0)}
    print(f"cause: {out['seconds']}s, {first['name']}: open in {len(opens)} of {len(answered)} calls "
          f"({[o.get('status', 'error') for o in outs]})" + (f" — {out['open_cause']}" if out["open_cause"] else ""), flush=True)
    return out


OPEN_CAUSE = "원인 미확정"


def mark_open_cause(text: str, cause: dict | None) -> tuple[str, list[str]]:
    """v3.5: 원인 미확정 is written by code, on the 판단 line of rank 1 and only when the cause call found the cause
    open: the phrase and what to look for go before the line's source bracket. Returns the text and the lines where
    the writer used the phrase on its own (reported in 04_checks, left as written)."""
    lines = text.splitlines()
    stray = [l.strip() for l in lines if OPEN_CAUSE in l]
    if not (cause and cause.get("open_cause")):
        return text, stray
    block = ""
    for k, line in enumerate(lines):
        if line.strip() and not line.lstrip().startswith("- "):
            block = line.strip()
        elif re.match(r"1\s*순위", block) and re.match(r"\s*- 판단:", line):
            body, bracket = re.match(r"^(.*?)((?:\s*\[[^\]]*\])*)\s*$", line).groups()
            found = cause["open_cause"].strip().rstrip(".")
            tail = f"찾을 병력·검사: {found}" if OPEN_CAUSE in body else f"{OPEN_CAUSE} — {found}"
            lines[k] = body.rstrip(" .") + ". " + tail + bracket
            return "\n".join(lines), stray
    return text, stray  # no 판단 line under rank 1: nothing to mark (the format check reports the block)


def dedupe(reasoning: dict) -> list[dict]:
    """Drops, in place, every entry whose candidate_id an earlier entry already holds (as its candidate_id, in
    grouped_ids or in consequence_ids), and ids an earlier entry holds from later grouped/consequence lists; ranks are
    renumbered. Returns the dropped entries as (rank, candidate_id, name)."""
    seen: set[str] = set()
    kept, dropped = [], []
    for r in reasoning["ranking"]:
        cid = r["candidate_id"]
        if cid != "NEW" and cid in seen:
            dropped.append({"rank": r["rank"], "candidate_id": cid, "name": r["name"]})
            continue
        r["grouped_ids"] = [i for i in r["grouped_ids"] if i not in seen and i != cid]
        r["consequence_ids"] = [i for i in r.get("consequence_ids", []) if i not in seen and i != cid and i not in r["grouped_ids"]]
        seen.update([cid] + r["grouped_ids"] + r["consequence_ids"])
        kept.append(r)
    for n, r in enumerate(kept, 1):
        r["rank"] = n
    reasoning["ranking"] = kept
    if dropped:
        print(f"dedupe: dropped repeated entries {dropped}", flush=True)
    return dropped


def _tables(inp: dict) -> tuple[dict, dict]:
    """id -> name (for V, D#, C#, X#) or quoted record line (E#); id -> '<date> <file>' place for D# and E#."""
    name = {"V": "clinical vignette"}
    place = {}
    docs = {d["id"]: d for d in inp["documents"]}
    for d in inp["documents"]:
        name[d["id"]] = place[d["id"]] = f'{d["date"]} {d["name"]}'
    for c in inp["candidates"] + inp["declined"]:
        name[c["id"]] = c["name"]
        for cr in c["criteria"]:
            for e in cr["evidence"]:
                doc = docs.get(e["doc"])
                where = f'{doc["date"]} {doc["name"]}' if doc else (e.get("date") or "기록")
                name[e["id"]] = f'"{e["quote"]}" ({where})'
                place[e["id"]] = where
    return name, place


def cited_ids(reasoning: dict) -> list[str]:
    ids = list(reasoning["key_finding"]["evidence_ids"])
    ids += [i for c in reasoning["key_negatives"] for i in c["evidence_ids"]]
    for r in reasoning["ranking"]:
        ids.append(r["candidate_id"])
        ids += r["grouped_ids"] + r.get("consequence_ids", [])
        ids += [i for c in r["points_for"] + r["points_against"] for i in c["evidence_ids"]]
    ids += [i for c in reasoning["management_notes"] for i in c["evidence_ids"]]
    return list(dict.fromkeys(i for i in ids if i != "NEW"))


def _label(r: dict, name: dict) -> str:
    """The name an entry is written under: the reasoning's own for an addition or a folded entry, else the list's."""
    return r["name"] if r["candidate_id"] == "NEW" or r["grouped_ids"] else name.get(r["candidate_id"], r["name"])


def writer_material(reasoning: dict, inp: dict, cause: dict | None = None) -> str:
    """The Reasoning with ids resolved to names and quoted record lines — what the write pass reads."""
    name, place = _tables(inp)

    def plain(text: str | None) -> str:
        return _plain(text or "", name, place)

    def claims(items: list[dict]) -> list[str]:
        return [f'  - {plain(c["text"])}  근거: ' + "; ".join(f"[{i}] {name.get(i, i)}" for i in c["evidence_ids"]) for c in items]

    lines = ["핵심 소견: " + plain(reasoning["key_finding"]["text"]),
             "  근거: " + "; ".join(f"[{i}] {name.get(i, i)}" for i in reasoning["key_finding"]["evidence_ids"])]
    if reasoning["key_negatives"]:
        lines += ["틀을 잡는 음성 소견:"] + claims(reasoning["key_negatives"])
    lines.append("")
    for r in reasoning["ranking"]:
        # A folded entry keeps the broader name the reasoning chose; its members are named in the appendix only.
        lines.append(f'{r["rank"]}위: {_label(r, name)}' + (" [목록 외 추가]" if r["candidate_id"] == "NEW" else ""))
        lines += ["  지지:"] + claims(r["points_for"])
        if r["points_against"]:
            lines += ["  반대/부족:"] + claims(r["points_against"])
        # v3.4: when the cause call found the cause of rank 1 open, its mechanism (which names no cause) is the one
        # written; v3.5: the phrase itself is not shown to the writer (mark_open_cause adds it afterwards)
        open_cause = cause["open_cause"] if cause and r["rank"] == 1 else None
        if r["mechanism"]:
            lines.append("  기전: " + plain(open_cause and cause["mechanism"] or r["mechanism"]))
        if r["decisive_test"]:
            lines.append("  결정 검사: " + plain(r["decisive_test"]))
        if r.get("no_test_reason"):
            lines.append("  검사 불필요: " + plain(r["no_test_reason"]))
        if r["test_caveat"]:
            lines.append("  검사 주의: " + plain(r["test_caveat"]))
        if r.get("consequence_ids"):
            lines.append("  동반 병태 (이 후보가 설명하는 상태, 순위에서 뺌): " + ", ".join(name.get(i, i) for i in r["consequence_ids"]))
        lines.append("")
    if reasoning["management_notes"]:
        lines += ["관리 메모 (감별진단 밖):"] + claims(reasoning["management_notes"])
    return "\n".join(lines)


def write(reasoning: dict, inp: dict, cause: dict | None = None) -> dict:
    """Six-paragraph prose from one Reasoning; retried when the reply is empty, cut off at the output budget, or
    carries format violations."""
    prompt = (WRITE_RULES
              + "\n\n# Example of voice and structure (a DIFFERENT patient; nothing in it applies here)\n\n" + style_example()
              + "\n\n# This patient's vignette and record\n\n" + record_text(inp)
              + "\n\n# Reasoning to write up\n\n" + writer_material(reasoning, inp, cause))
    budget = output_budget(prompt, WRITE_MAX_TOKENS)
    llm = get_llm(max_tokens=budget, timeout=NARRATIVE_TIMEOUT)
    print(f"write: output budget {budget} tokens", flush=True)
    attempts, best, feedback = [], None, ""
    for attempt in range(WRITE_ATTEMPTS):
        t0 = time.time()
        message = llm.invoke(prompt + feedback)
        text = (message.content or "").strip()
        clean, cites = split_citations(text)
        problems = check_text(clean, inp)
        if missing := uncited_lines(text):
            problems.append(f"uncited:{len(missing)}")  # v3.1: a fact line without sources escapes the citation check
        unknown = sorted({i for line in cites for i in line} - set(cited_ids(reasoning)))
        if unknown:
            problems.append("citations:" + ",".join(unknown))  # reported only: ids the reasoning never cited
        if message.response_metadata.get("finish_reason") == "length":
            problems.append("truncated")  # the budget ran out: whatever text exists is cut off, so it is never kept
        attempts.append({"seconds": round(time.time() - t0), "chars": len(text),
                         "paragraphs": len(_paragraphs(clean)),
                         "finish_reason": message.response_metadata.get("finish_reason"), "problems": problems,
                         "usage": getattr(message, "usage_metadata", None)})
        print(f"write attempt {attempt + 1}: {attempts[-1]['seconds']}s, {len(text)} chars, "
              f"{attempts[-1]['paragraphs']} paragraphs, finish = {attempts[-1]['finish_reason']}, problems = {problems}", flush=True)
        retry = {p.split(":")[0] for p in problems} & RETRY_ON
        score = (len(retry - {"uncited"}), len(missing))  # v3.2: the best attempt is kept, not the last
        if best is None or score < best[0]:
            best = (score, text)
        if not retry:
            break
        feedback = ("\n\n# Your previous draft left these lines without their sources — every line that states a patient "
                    "fact ends with its source bracket\n" + "\n".join(missing)) if missing else ""
    return {"text": best[1], "attempts": attempts}


def _paragraphs(text: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", text) if p.strip()]


def text_stats(text: str) -> dict:
    """Lines per block and the longest line, for the review of the one-idea-per-line rule."""
    text, cites = split_citations(text)
    blocks = [[l for l in p.splitlines() if l.strip()] for p in _paragraphs(text)]
    return {"chars": len(text), "lines_per_block": [len(b) for b in blocks],
            "max_line_chars": max((len(l) for b in blocks for l in b), default=0),
            "back_reference_markers": len(re.findall(r"(?:같은|위의|해당) ", text)),
            "content_lines": sum(1 for l in text.splitlines() if l.startswith("- ")),
            "lines_cited": sum(1 for c in cites if c)}


_TERM = re.compile(r"[A-Za-z][A-Za-z0-9\-]{3,}")


def example_terms_not_in_input(text: str, inp: dict) -> list[str]:
    """English terms the style example and the text share that this patient's input never mentions — leakage candidates."""
    example = {t.lower() for t in _TERM.findall(style_example())}
    own = {t.lower() for t in _TERM.findall(record_text(inp) + " " + " ".join(c["name"] for c in inp["candidates"] + inp["declined"]))}
    used = {t.lower() for t in _TERM.findall(text)}
    return sorted((example & used) - own)


def bare_ids_not_in_record(text: str, inp: dict) -> set[str]:
    """Bare C#/X#/D#/E# tokens in the text that the patient's own vignette and documents never use — a token
    the record itself contains (vitamin D3, hospital-day D1, complement C3) is vocabulary, not a leaked id."""
    own = set(_BARE_ID.findall(inp["vignette"] + " " + " ".join(d["text"] for d in inp["documents"])))
    return set(_BARE_ID.findall(text)) - own


def uncited_lines(text: str) -> list[str]:
    """Lines that state patient facts (verify_v3.states_facts) but carry no source bracket."""
    _, cites = split_citations(text)
    out, block = [], ""
    for line, ids in zip(text.splitlines(), cites):
        stripped = line.strip()
        if stripped and not stripped.startswith("- "):
            block = stripped
        elif stripped and not ids and states_facts(block, stripped):
            out.append(stripped)
    return out


def check_text(text: str, inp: dict) -> list[str]:
    """Format checks: empty, truncated, markup, ids, stray CJK (retried); block count and example-term leakage (reported)."""
    problems = []
    if not text:
        return ["empty"]
    if re.search(r"^\s*(#|[*•]\s)", text, re.M) or "**" in text or "|" in text:  # "- " lines are the note form
        problems.append("markup")
    if re.search(r"\[(?:V|D\d+|E\d+|C\d+|X\d+)\]", text) or bare_ids_not_in_record(text, inp):
        problems.append("id_tags")
    paragraphs = _paragraphs(text)
    n = len(paragraphs)
    if not 4 <= n <= 6:  # 4~10위 and 관리 주의 may be omitted
        problems.append(f"paragraphs:{n}")
    if re.search(r"^(?:[4-9]|10)\s*순위", text, re.M):  # ranks 4-10 are "- " lines under one 4~10위 label
        problems.append("rank_blocks")
    if re.search(r"[一-鿿]", text):
        problems.append("cjk")
    leaked = example_terms_not_in_input(text, inp)
    if leaked:
        problems.append("example_terms:" + ",".join(leaked))
    return problems


def appendix(reasoning: dict, inp: dict) -> str:
    """Folded candidates and the evidence the reasoning cited, resolved to names and record lines — appended under
    the prose for traceability."""
    name, _ = _tables(inp)
    folded = [f'- {_label(r, name)}: ' + ", ".join(name.get(i, i) for i in r["grouped_ids"])
              for r in reasoning["ranking"] if r["grouped_ids"]]
    consequences = [f'- {_label(r, name)}: ' + ", ".join(name.get(i, i) for i in r["consequence_ids"])
                    for r in reasoning["ranking"] if r.get("consequence_ids")]
    rows = [f"- {i}: {name[i]}" for i in cited_ids(reasoning) if i in name and i[0] in "EDV"]
    head = "함께 묶은 후보 (추론 패스가 한 항목으로 본 후보)\n" + "\n".join(folded) + "\n\n" if folded else ""
    if consequences:
        head += "동반 병태로 순위에서 뺀 후보 (상위 후보가 설명하는 상태)\n" + "\n".join(consequences) + "\n\n"
    return head + "근거 (추론 패스가 인용한 기록)\n" + "\n".join(rows)
