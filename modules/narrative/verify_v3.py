import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from modules.backends import ACTIVE, BACKENDS

from .llm_call import structured as _structured

from .input_v2 import OUT_DIR as INPUTS_DIR

# v3 (2026-11-26): a copy of verify_v2.py whose check prompt also leaves general medical knowledge unchecked — a
# statement of how a disease, test or treatment usually behaves (드묾, 흔함, 전형적) is not a patient fact (the 11-25
# PT11 note had "구리 알레르기로 아나필락시스 수준 전신 반응 드묾" marked 확인 필요) — and whose line labels include 동반.
# Input: a run directory of run_v3 (03_narrative_runN.md with footnotes) and the patient's input JSON (inputs_v2).
# Output: 06_citation_check_runN.json — for every "- " line that cites sources, the rule layer's finding (numbers of
# the line that no cited source contains), the evidence lines code adds as candidate sources (those of a cited
# document that quote a value or term of the line: the write pass cites documents even where the reasoning cited the
# evidence line, and the evidence line's anchor takes the reader to the quoted place), and the model layer's verdicts
# (per source yes/partial/no with the supporting span, the line's unsupported facts, the line verdict), with a
# summary — printed as well. Algorithm: the rules are lexical and deterministic; the model pass asks one narrow
# entailment question per line with thinking off, twice (sampling at T=0.6 lets one pass miss what the other catches —
# the CRRT item of PT09 v2.7, 2026-11-13), and a line either pass does not mark supported is asked once more with
# thinking on. Nothing is rewritten here; repair_v2 acts on the findings and drops an added evidence line the model
# judged "no". The diagnosis name a line or its block names and the writer's ranking judgement (…로 남음, 유지, 뒤로)
# are not patient facts: the prompt says so and dismiss() drops them from a verdict's unsupported facts — on the
# first v2.7 runs five of six remaining flags named only the hypothesis. The same holds for the test a 4~10위 line
# proposes after its final period and for a judgement (…이 낮춤) about values the sources do state: the v2.8 PT09
# repair had deleted both from a line (2026-11-13). A number glued to letters (S100, CD68, IgG4)
# is an identifier, not a value, and is not checked. The word-overlap rule of the first version (cited sources sharing
# no number or word with the line) flagged only paraphrases and was dropped (user's decision, 2026-11-13).
# v3.2 (2026-11-27): a line that states patient facts without citing a source (states_facts) is listed too, with no
# sources and the final verdict "unsupported", so repair_v3 searches the record for its facts — the check read cited
# lines only, and 22 uncited lines of four v3.1 notes (13 in PT06) were never checked.
# v3.3 (2026-11-27): set_ranking() reads the run's reasoning before a check or repair. (a) The final sentence of a
# 4~10위 line is a proposed test only when the reasoning names a test for that candidate, the sentence shares a term
# with it and does not say that something was not done or not found: taking every final sentence for a proposal was
# wrong for 13 of the 15 such lines of the v3.1/v3.2 notes — their facts were dismissed unchecked ("subpleural
# consolidation·reversed halo sign 부재") and two good repairs were rejected as proposal_changed (PT01, PT11).
# (b) A diagnosis the note ranks is the note's reasoning in every line, not only under its own heading: the check
# prompt lists the ranked names and dismiss() drops a "fact" that is only such a name (the v3.2 PT01 plan line got
# "횡문근융해증(확인 필요)", the rank 1 diagnosis). Without a reasoning (a control arm) both behave as before.

MODEL_MAX_TOKENS = 2048
RECHECK_MAX_TOKENS = 32768  # thinking on; 16384 cut two five-source lines off mid-reasoning (2026-11-12)
WORKERS = min(12, BACKENDS[ACTIVE].concurrency)  # one line per request, a few thousand tokens each; never more than the host takes
FAST_PASSES = 2  # thinking-off passes; the union of their flags goes to the thinking-on recheck (user's decision, 2026-11-13)

_NUM = re.compile(r"(?<![A-Za-z\d.,])(?:\d[\d,.]*\d|\d)")  # not the digits of S100, CD68, IgG4
_NOISE = re.compile(r"\d{4}-\d{2}-\d{2}|[×x]\s?10(?:\^\d+|[⁰¹²³⁴⁵⁶⁷⁸⁹]+)")  # ISO dates locate nothing; ×10³ is a unit's multiplier
_ENG = re.compile(r"[A-Za-z][A-Za-z0-9\-/]+")
_HAN = re.compile(r"[가-힣]{2,}")
_MARK = re.compile(r"\[(\d+)\]")
_SRC_ID = re.compile(r"V(?!\w)|[DE]\d+")
_NOTE = re.compile(r"^- \[(\d+)\] (.*) → \[([A-Z]\d*)\]\(", re.M)
# Words that describe or judge rather than name a patient fact, and units; they never count as a shared term.
_STOP_ENG = {"with", "from", "level", "test", "after", "before", "into", "high", "low", "none", "acute", "syndrome",
             "disease", "induced", "drug", "multi", "organ", "failure", "systemic", "involvement",
             "ms", "hr", "min", "day", "sec", "cm", "mm", "kg", "mg", "mcg", "ng", "dl", "ml", "ul", "iu", "mmol", "bpm", "hpf", "mmhg"}
_STOP_HAN = {"미시행", "미확인", "미기재", "기록", "고려", "유지", "설명", "가능", "어려움", "낮음", "없음", "음성", "정상", "상승",
             "저하", "급감", "소견", "증가", "감소", "지속", "추가", "확인", "결정", "계획", "제안", "근거", "반대", "검사", "판단",
             "기전", "가장", "다음", "먼저", "우선", "경우", "때문", "아님", "묶임", "겹침", "전신", "다장기", "부전", "미만"}
# Labels that name the kind of line, not a hypothesis; a line's label that is none of these is the diagnosis it discusses.
_TYPE_LABELS = {"근거", "반대", "검사", "기전", "판단", "기록 계획", "제안", "지지", "반대/부족", "동반"}
# The ranking judgement a fact may end with; what is left after removing it is the fact itself.
_JUDGE_TAIL = re.compile(r"\s*(?:으로|로|이|가)?\s*(?:남음|유지|뒤로|낮음|낮춤|높임|진단|배제에 가까움|순위 변화 없음)\s*[.)]?\s*$")
_PROPOSAL_BLOCK = "4~10위"  # the block whose lines end with the proposed test after the final period, unlabelled
_NOT_DONE = re.compile(r"미시행|미확인|미기재|기록 없음|부재|음성")  # a final sentence saying this states a finding, it proposes no test
_RANKED: dict[str, str | None] | None = None  # v3.3: ranked diagnosis name (lower case) -> its decisive test; None = no reasoning read
_RANKED_NAMES: list[str] = []  # the same names as the note writes them, for the check prompt
_RANK_HEAD = re.compile(r"^\d+순위\s+")
_SUPPORT_RANK = {"yes": 2, "partial": 1, "no": 0}


class SourceVerdict(BaseModel):
    source: str = Field(description="the source id exactly as given: D#, E# or V")
    supports: Literal["yes", "partial", "no"]
    quote: str = Field(description="the shortest verbatim span of the source that carries the support; empty when no")


class LineVerdict(BaseModel):
    sources: list[SourceVerdict]
    unsupported_facts: list[str] = Field(description="facts of the line that none of the sources states; empty when all are covered")
    verdict: Literal["supported", "partial", "unsupported"]


CHECK_RULES = """You check one line of a clinical note against the record sources it cites. The line states patient facts in note
form; each source is one document of the patient's record, the clinical vignette, or one quoted evidence line, given
in full below. For each source say whether it supports the line: "yes" when it states every fact of the line that
falls within what that source could contain (same values, same findings — paraphrase and translation between Korean
and English count), "partial" when it states some of the line's facts, "no" when it states none of them or
contradicts one. Quote the shortest verbatim span of the source that carries the support (empty when "no"). Then
list the facts of the line that none of the sources states (unsupported_facts; empty when every fact is covered) and
give the line's verdict: "supported" when every fact of the line is stated by at least one source, "partial" when
some are, "unsupported" when none is.
Rules: the line may begin with a label — the name of the candidate diagnosis it discusses (also given as the hypothesis
below) or the kind of line (근거:, 반대:, 검사:) — and a fact may end with the writer's ranking judgement (…로 남음,
유지, 뒤로, 순위 변화 없음); the diagnosis name, in either language, and the judgement are the writer's reasoning, not
patient facts, and are never listed as unsupported — a judgement (…이 낮춤) about values the sources state is
covered by those values. A test, plan or action the line proposes (검사:, 제안:, the test a 4~10위 line names after its
final period) is not a fact to verify — verify only what the line says about the patient; a mechanism statement is not
a fact to verify; a statement of general medical knowledge — how a disease, test or treatment usually behaves, what is
rare, common or typical for a diagnosis (드묾, 흔함, 전형적, 비전형적) — is not a patient fact and is never listed as
unsupported, while the patient finding it is applied to is; a
claim that something was not done, not recorded or unknown (미시행, 미확인, 미기재, 기록 없음) is supported when the
sources say so or simply do not contain it; a value quoted at a different precision or unit is the same value when it
is the same measurement; 입원 N일차 in the line is the record's hospital day N (HD N, D N). Judge only against the
sources given, never against what you know of medicine. Quotes are verbatim; unsupported_facts are written in the
line's language. Output the JSON only."""


def sources_of(inp: dict) -> tuple[dict[str, str], dict[str, str]]:
    """id -> text and id -> label for V, every D# and every E#."""
    texts = {"V": inp["vignette"]}
    labels = {"V": "임상 요약(vignette)"}
    docs = {d["id"]: d for d in inp["documents"]}
    for d in inp["documents"]:
        texts[d["id"]] = d["text"]
        labels[d["id"]] = f'{d["date"]} {d["name"]}'
    for c in inp["candidates"] + inp["declined"]:
        for cr in c["criteria"]:
            for e in cr["evidence"]:
                doc = docs.get(e["doc"])
                texts[e["id"]] = e["quote"]
                labels[e["id"]] = (f'{doc["date"]} {doc["name"]}' if doc else "기록") + " (증거 줄)"
    return texts, labels


def evidence_by_doc(inp: dict) -> dict[str, list[tuple[str, str]]]:
    """D# -> [(E#, quote)] for the evidence lines quoted from that document, one id per distinct quote."""
    out: dict[str, list[tuple[str, str]]] = {}
    seen: set[tuple[str, str]] = set()
    for c in inp["candidates"] + inp["declined"]:
        for cr in c["criteria"]:
            for e in cr["evidence"]:
                if (e["doc"], e["quote"]) not in seen:
                    seen.add((e["doc"], e["quote"]))
                    out.setdefault(e["doc"], []).append((e["id"], e["quote"]))
    return out


def split_md(md: str) -> tuple[str, dict[int, str]]:
    """The narrative body of a footnoted 03 file (title and meta line removed) and its footnote number -> id table."""
    body = md.split("\n\n", 2)[2].split("\n\n각주 (")[0]
    notes = md.split("\n\n각주 (")[1] if "\n\n각주 (" in md else ""
    return body, {int(m.group(1)): m.group(3) for m in _NOTE.finditer(notes)}


_FACT_BLOCKS = ("핵심 소견", "4~10위", "관리 주의")  # every "- " line of these states patient facts


def states_facts(block: str, line: str) -> bool:
    """Whether a "- " line must carry sources: every line of 핵심 소견, 4~10위 and 관리 주의, and the 근거:/반대: lines of
    a ranked block (반대: 기록상 반대 소견 없음 excepted); 기전, 검사, 판단 and 동반 lines carry reasoning or names."""
    return block.startswith(_FACT_BLOCKS) or bool(re.match(r"\d+\s*순위", block) and re.match(r"- (근거|반대):", line)
                                                  and "기록상 반대 소견 없음" not in line)


def cited_lines(md: str) -> list[dict]:
    """Every "- " line of the footnoted narrative that cites sources, with the ids its footnote numbers stand for and
    its index in the body — and every line that states patient facts without a source (sources empty)."""
    body, num2id = split_md(md)
    out, block = [], ""
    for k, line in enumerate(body.splitlines()):
        if not line.strip():
            continue
        if not line.startswith("- "):
            block = line.strip()
            continue
        marks = [int(x) for x in _MARK.findall(line)]
        if marks or states_facts(block, line):
            out.append({"index": k, "block": block, "line": _MARK.sub("", line[2:]).strip(),
                        "sources": [num2id[m] for m in marks if m in num2id]})
    return out


def _values(line: str) -> list[str]:
    return [t for t in _NUM.findall(_NOISE.sub(" ", line)) if len(t) >= 2 and not re.fullmatch(r"20\d\d", t)]


def _terms(line: str) -> list[str]:
    """Test, drug and finding names of the line: English words of four letters or more, abbreviations (EF, QTc, CK),
    Korean words — none of the stop words and no unit."""
    return ([w for w in _ENG.findall(line) if w.lower() not in _STOP_ENG and "/" not in w
             and (len(w) >= 4 or (len(w) >= 2 and w != w.lower()))]
            + [w for w in _HAN.findall(line) if w not in _STOP_HAN])


def _contains(text: str, token: str) -> bool:
    t = text.lower()
    return any(f in t for f in {token.lower(), token.lower().replace(",", ""), token.lower().replace("–", "-")})


def has_value(text: str, value: str) -> bool:
    """The number as a whole: 4.9 is not found in 14.9 or 4.95; a thousands comma may be written or not."""
    return any(re.search(rf"(?<![\d.]){re.escape(f)}(?![\d.]|\d)", text) for f in {value, value.replace(",", "")})


def rule_check(line: str, sources: list[str], texts: dict[str, str]) -> dict:
    """Numbers of the line that no cited source contains."""
    return {"unsupported_values": [v for v in _values(line) if not any(has_value(texts.get(s, ""), v) for s in sources)]}


def evidence_candidates(line: str, sources: list[str], evidence: dict[str, list[tuple[str, str]]]) -> list[str]:
    """Evidence lines of the line's cited documents that quote one of its values or terms and are not cited yet. The
    model layer judges them with the cited sources; repair_v2 keeps those it did not judge "no"."""
    values, terms = _values(line), _terms(line)
    out: list[str] = []
    for d in sources:
        for e_id, quote in evidence.get(d, []):
            if e_id in sources or e_id in out:
                continue
            if any(has_value(quote, v) for v in values) or any(_contains(quote, t) for t in terms):
                out.append(e_id)
    return out


def hypothesis(line: str, block: str) -> list[str]:
    """The diagnosis the line discusses: its own label (a 4~10위 line) or the one its block heading names (1~3순위)."""
    label = line.split(": ", 1)[0].strip() if ": " in line else ""
    head = _RANK_HEAD.sub("", block) if _RANK_HEAD.match(block) else ""
    return [n for n in (label if label not in _TYPE_LABELS and len(label) <= 120 else "", head) if n]


def set_ranking(run_dir: Path, run: int, inp: dict) -> None:
    """Reads the run's reasoning so that proposal(), dismiss() and the check prompt know the diagnoses the note ranks
    and which of them carries a test; leaves both unset when the directory has no reasoning (a control arm)."""
    global _RANKED, _RANKED_NAMES
    path = run_dir / f"02_reason_run{run}.json"
    if not path.exists():
        _RANKED, _RANKED_NAMES = None, []
        return
    from . import passes_v3  # here, not at the top: passes_v3 imports this module
    names = passes_v3._tables(inp)[0]
    ranked, written = {}, []
    for r in json.loads(path.read_text(encoding="utf-8"))["reasoning"]["ranking"]:
        written.append(passes_v3._label(r, names))
        for n in (written[-1], r["name"]):  # the name the note writes and the reasoning's own
            ranked[n.strip().lower()] = r["decisive_test"]
    _RANKED, _RANKED_NAMES = ranked, written


def proposal(line: str, block: str) -> str:
    """The test a 4~10위 line proposes: what follows its final period (the writer's rule 5), else empty. With the
    reasoning read (set_ranking), only when it names a test for the line's candidate, the final sentence shares a
    term with that test and does not say that something was not done or not found."""
    label, body = line.split(": ", 1) if ": " in line else ("", line)
    if block != _PROPOSAL_BLOCK or ". " not in body:
        return ""
    tail = body.rsplit(". ", 1)[1].strip(" .")
    if _RANKED is None:
        return tail.lower()
    test = _RANKED.get(label.lstrip("- ").strip().lower())
    return tail.lower() if test and not _NOT_DONE.search(tail) and any(_contains(test, t) for t in _terms(tail)) else ""


def dismiss(verdict: dict, line: str, block: str, texts: dict[str, str] | None = None) -> dict:
    """The verdict without unsupported facts that only name the hypothesis, the ranking judgement (or a judgement
    about values the cited sources state — the values are then the fact, and they are supported) or the proposed
    test; a partial verdict with nothing else unsupported becomes supported. What was dropped is kept under
    "dismissed"."""
    names = [n.lower() for n in hypothesis(line, block)]
    prop = proposal(line, block)
    cited = [s["source"] for s in verdict.get("sources") or [] if s.get("supports") != "no"]
    kept, dropped = [], []
    for fact in verdict.get("unsupported_facts") or []:
        core = _JUDGE_TAIL.sub("", fact).strip(" .,()").lower()
        judged = core != fact.strip(" .,()").lower()
        values = _values(core) if judged and texts else []
        drop = (not core or any(core in n for n in names) or core in (_RANKED or {}) or (prop and core in prop)
                or (values and all(any(has_value(texts.get(c, ""), v) for c in cited) for v in values)))
        (dropped if drop else kept).append(fact)
    if dropped:
        verdict["unsupported_facts"], verdict["dismissed"] = kept, dropped
        if not kept and verdict.get("verdict") == "partial":
            verdict["verdict"] = "supported"
    return verdict


def _material(item: dict, texts: dict[str, str], labels: dict[str, str]) -> str:
    ids = item["sources"] + [e for e in item.get("added", []) if e not in item["sources"]]
    srcs = "\n\n".join(f"## [{s}] {labels.get(s, s)}\n{texts.get(s, '(없음)')}" for s in ids)
    names = hypothesis(item["line"], item.get("block", ""))
    hyp = f"\n\n# Hypothesis the line discusses (a candidate diagnosis, not a patient fact)\n{names[0]}" if names else ""
    if _RANKED_NAMES:  # v3.3: a ranked diagnosis named in another block is the note's reasoning as well
        hyp += "\n\n# Diagnoses the note ranks (candidate diagnoses in either language, not patient facts)\n" + "; ".join(_RANKED_NAMES)
    return f"{CHECK_RULES}\n\n# Line\n{item['line']}{hyp}\n\n# Sources\n{srcs}"


def model_check(items: list[dict], texts: dict[str, str], labels: dict[str, str], thinking: bool, workers: int) -> list[dict | None]:
    """One LineVerdict per item, in order; None where the call failed."""
    call = _structured(LineVerdict, RECHECK_MAX_TOKENS if thinking else MODEL_MAX_TOKENS, thinking=thinking)

    def one(item: dict) -> dict | None:
        try:
            verdict = call(_material(item, texts, labels)).model_dump()
            for s in verdict["sources"]:  # the id alone, even when the model echoed the whole "[D5] date name" header
                s["source"] = m.group(0) if (m := _SRC_ID.search(s["source"])) else s["source"]
            return dismiss(verdict, item["line"], item.get("block", ""), texts)
        except Exception as exc:  # noqa: BLE001 — one failed line must not sink the batch
            return {"error": str(exc)[:200]}

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, items))


def _supported(verdict: dict | None) -> bool:
    return bool(verdict) and verdict.get("verdict") == "supported"


def source_support(item: dict, source: str) -> str:
    """What the model layer said of one source of a line: the recheck's word, else the best word of the fast passes;
    "no" when it said nothing."""
    recheck = item.get("recheck")
    verdicts = [recheck] if recheck and not recheck.get("error") else item.get("fast", [])
    words = [s["supports"] for v in verdicts if v and not v.get("error") for s in v.get("sources", []) if s.get("source") == source]
    return max(words, key=lambda w: _SUPPORT_RANK.get(w, 0)) if words else "no"


def kept_added(item: dict) -> list[str]:
    """The added evidence lines the model layer did not judge "no"."""
    return [e for e in item.get("added", []) if source_support(item, e) != "no"]


def verify(run_dir: Path, run: int, model: bool, recheck: bool, workers: int, evidence: bool = True) -> dict:
    pid = run_dir.name.split("_")[0]
    inp = json.loads((INPUTS_DIR / f"{pid}_input.json").read_text(encoding="utf-8"))
    if not evidence:  # a control arm never saw the pipeline's evidence lines: sources and footnotes stay at document level
        inp = inp | {"candidates": [], "declined": []}
    texts, labels = sources_of(inp)
    set_ranking(run_dir, run, inp)
    evidence = evidence_by_doc(inp)
    md = (run_dir / f"03_narrative_run{run}.md").read_text(encoding="utf-8")
    items = cited_lines(md)
    for item in items:
        item["rules"] = rule_check(item["line"], item["sources"], texts)
        item["added"] = evidence_candidates(item["line"], item["sources"], evidence)
        item["kept_added"] = []
    t0 = time.time()
    seconds = {}
    if model:
        cited = [i for i in items if i["sources"]]  # a line without sources has nothing to compare: repair takes it
        passes = [model_check(cited, texts, labels, thinking=False, workers=workers) for _ in range(FAST_PASSES)]
        for item, *verdicts in zip(cited, *passes):
            item["fast"] = verdicts
        seconds["fast_seconds"] = round(time.time() - t0)
        flagged = [i for i in cited if not all(_supported(v) for v in i["fast"])]
        if recheck and flagged:
            for item, verdict in zip(flagged, model_check(flagged, texts, labels, thinking=True, workers=workers)):
                item["recheck"] = verdict
            seconds["recheck_seconds"] = round(time.time() - t0) - seconds["fast_seconds"]
        for item in items:
            if not item["sources"]:
                item["fast"], item["final"] = [], "unsupported"
            elif item.get("recheck"):
                item["final"] = item["recheck"].get("verdict", "error")
            else:
                others = [(v or {}).get("verdict", "error") for v in item["fast"] if not _supported(v)]
                item["final"] = others[0] if others else "supported"
            item["kept_added"] = kept_added(item)
    summary = {"lines": len(items), "uncited": sum(1 for i in items if not i["sources"]),
               "sources_cited": sum(len(i["sources"]) for i in items),
               "evidence_added": sum(len(i["added"]) for i in items),
               "rule_value_failures": sum(1 for i in items if i["rules"]["unsupported_values"]),
               "model_seconds": round(time.time() - t0)} | seconds
    if model:
        summary |= {k: sum(1 for i in items if i.get("final") == k) for k in ("supported", "partial", "unsupported", "error")}
        summary["rechecked"] = sum(1 for i in items if "recheck" in i)
        summary["evidence_kept"] = sum(len(i["kept_added"]) for i in items)
    result = {"pid": pid, "run": run, "summary": summary, "lines": items}
    (run_dir / f"06_citation_check_run{run}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Check a narrative's citations against the record: rules, then Qwen")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--no-model", action="store_true", help="Rule layer only")
    parser.add_argument("--no-recheck", action="store_true", help="No thinking-on recheck of lines the fast passes flagged")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--no-evidence", action="store_true", help="Control arm: no evidence lines, documents only")
    args = parser.parse_args()
    result = verify(args.run_dir, args.run, not args.no_model, not args.no_recheck, args.workers, not args.no_evidence)
    print(json.dumps(result["summary"], ensure_ascii=False))
    for item in result["lines"]:
        flags = []
        if item["rules"]["unsupported_values"]:
            flags.append("values " + ",".join(item["rules"]["unsupported_values"]))
        if item["added"]:
            flags.append("added " + ",".join(item["added"]) + " kept " + ",".join(item["kept_added"]))
        if item.get("final") and item["final"] != "supported":
            final = item.get("recheck") or next((v for v in item.get("fast", []) if not _supported(v)), None) or {}
            flags.append(f'{item["final"]}: {"; ".join(final.get("unsupported_facts") or [])}'[:160])
        if flags:
            print(f'[{item["block"][:14]}] {item["line"][:70]} <- {item["sources"]}\n    ' + " | ".join(flags))


if __name__ == "__main__":
    main()
