import re
import time

from pydantic import BaseModel, Field

from .llm_call import get_llm
from .llm_call import structured as _structured

from .input_v2 import count_tokens, record_text
from .prompts_v2 import REASON_RULES, WRITE_RULES, style_example
from .render_v2 import split_citations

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
NARRATIVE_TIMEOUT = 3600  # seconds between streamed chunks
WRITE_ATTEMPTS = 3
RETRY_ON = {"empty", "truncated", "markup", "id_tags", "cjk"}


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
    points_for: list[Claim] = Field(min_length=1, max_length=5)
    points_against: list[Claim] = Field(max_length=3)
    mechanism: str | None = Field(description="ranks 1-3: how this diagnosis explains the findings together; null for ranks 4-10")
    decisive_test: str | None = Field(description="the one test the record lacks that would settle it; null when the record already establishes the candidate or no feasible test would change its standing")
    no_test_reason: str | None = Field(description="ranks 1-3 with decisive_test null: one sentence on why no further test is needed; null otherwise")
    test_caveat: str | None = Field(description="ranks 1-3 with a decisive_test: what could make the test mislead here or how to request it; null otherwise")


class Reasoning(BaseModel):
    key_finding: Claim
    key_negatives: list[Claim] = Field(max_length=4)
    ranking: list[RankedCandidate] = Field(min_length=3, max_length=10)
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
        print(f"reason run {run}: {out['seconds']}s, top 3 = "
              f"{[(r['candidate_id'], r['name']) for r in out['reasoning']['ranking'][:3]]}", flush=True)
    except Exception as exc:
        out = {"error": str(exc)[:300], "seconds": round(time.time() - t0)}
        print(f"reason run {run}: failed after {out['seconds']}s: {out['error']}", flush=True)
    return out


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
        ids += r["grouped_ids"]
        ids += [i for c in r["points_for"] + r["points_against"] for i in c["evidence_ids"]]
    ids += [i for c in reasoning["management_notes"] for i in c["evidence_ids"]]
    return list(dict.fromkeys(i for i in ids if i != "NEW"))


def _label(r: dict, name: dict) -> str:
    """The name an entry is written under: the reasoning's own for an addition or a folded entry, else the list's."""
    return r["name"] if r["candidate_id"] == "NEW" or r["grouped_ids"] else name.get(r["candidate_id"], r["name"])


def writer_material(reasoning: dict, inp: dict) -> str:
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
        if r["mechanism"]:
            lines.append("  기전: " + plain(r["mechanism"]))
        if r["decisive_test"]:
            lines.append("  결정 검사: " + plain(r["decisive_test"]))
        if r.get("no_test_reason"):
            lines.append("  검사 불필요: " + plain(r["no_test_reason"]))
        if r["test_caveat"]:
            lines.append("  검사 주의: " + plain(r["test_caveat"]))
        lines.append("")
    if reasoning["management_notes"]:
        lines += ["관리 메모 (감별진단 밖):"] + claims(reasoning["management_notes"])
    return "\n".join(lines)


def write(reasoning: dict, inp: dict) -> dict:
    """Six-paragraph prose from one Reasoning; retried when the reply is empty, cut off at the output budget, or
    carries format violations."""
    prompt = (WRITE_RULES
              + "\n\n# Example of voice and structure (a DIFFERENT patient; nothing in it applies here)\n\n" + style_example()
              + "\n\n# This patient's vignette and record\n\n" + record_text(inp)
              + "\n\n# Reasoning to write up\n\n" + writer_material(reasoning, inp))
    budget = output_budget(prompt, WRITE_MAX_TOKENS)
    llm = get_llm(max_tokens=budget, timeout=NARRATIVE_TIMEOUT)
    print(f"write: output budget {budget} tokens", flush=True)
    attempts = []
    for attempt in range(WRITE_ATTEMPTS):
        t0 = time.time()
        message = llm.invoke(prompt)
        text = (message.content or "").strip()
        clean, cites = split_citations(text)
        problems = check_text(clean, inp)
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
        if not set(problems) & RETRY_ON:
            break
    return {"text": text, "attempts": attempts}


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


def check_text(text: str, inp: dict) -> list[str]:
    """Format checks: empty, truncated, markup, ids, stray CJK (retried); block count and example-term leakage (reported)."""
    problems = []
    if not text:
        return ["empty"]
    if re.search(r"^\s*(#|[*•]\s)", text, re.M) or "**" in text or "|" in text:  # "- " lines are the note form
        problems.append("markup")
    if re.search(r"\[(?:V|D\d+|E\d+|C\d+|X\d+)\]", text) or bare_ids_not_in_record(text, inp):
        problems.append("id_tags")
    n = len(_paragraphs(text))
    if not 5 <= n <= 6:
        problems.append(f"paragraphs:{n}")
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
    rows = [f"- {i}: {name[i]}" for i in cited_ids(reasoning) if i in name and i[0] in "EDV"]
    head = "함께 묶은 후보 (추론 패스가 한 항목으로 본 후보)\n" + "\n".join(folded) + "\n\n" if folded else ""
    return head + "근거 (추론 패스가 인용한 기록)\n" + "\n".join(rows)
