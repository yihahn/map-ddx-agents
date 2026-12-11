import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from ..backends import ACTIVE, BACKENDS
from .llm_call import structured

# Input: one candidate diagnosis, its criteria (text, category, scope) and every document of the patient's record.
# Output: judge_candidate(name, criteria, documents) -> one row per criterion: the pipeline judgement (supported,
# refuted, unconfirmed, not_applicable), the detail behind it (not_done, not_in_record, split, quote_not_in_record,
# refutation_withdrawn, refutation_unchecked), the verbatim record quotes with their documents, and for not_done the missing test;
# workup_lines(rows) -> the missing tests of a candidate in category order. Algorithm: the whole record and all of
# the candidate's criteria go into one request (prompts/judge.txt), asked twice; a judgement stands only where the
# two runs agree, and a supported or refuted one only if a quote is found verbatim in the record. A refuted
# precondition or necessary criterion — the kind that declines a diagnosis — is then put to the record again with the
# opposite question (prompts/counter.txt), twice, and stands only when both runs find nothing against it. Measured on
# four patients (2026-11): linkage accuracy 78 % -> 90 %, wrong declines 0, missed declines 2 of 15 deciding lines.

PROMPTS = Path(__file__).parent / "prompts"
JUDGE_RULES = (PROMPTS / "judge.txt").read_text(encoding="utf-8").strip()
COUNTER_RULES = (PROMPTS / "counter.txt").read_text(encoding="utf-8").strip()
EMR_ROOT = Path(__file__).resolve().parents[2] / "pending_diag" / "data"
JUDGE_MAX_TOKENS, COUNTER_MAX_TOKENS = 32768, 16384
RUNS = 2
DECLINING = ("precondition", "necessary")  # graph.DECLINING_CATEGORIES
CATEGORY_ORDER = ("sufficient", "specific", "necessary", "precondition", "exclusion", "nonspecific")
# What a decline means, in the clinician's wording (2026-11-21). Shown wherever declined diagnoses are listed.
DECLINE_NOTE_KO = "정의된 필수 조건 또는 전제 조건이 기록에서 충족되지 않은 진단입니다. 의학적으로 배제되었다는 뜻은 아닙니다."
DECLINE_NOTE_EN = ("A defined necessary or precondition criterion of this diagnosis is not met in the record. "
                   "This does not mean the diagnosis is medically excluded.")
PIPELINE = {"supported": "supported", "refuted": "refuted", "not_applicable": "not_applicable"}  # anything else: unconfirmed
_CHARS_PER_TOKEN = 2.5  # measured on the nine records: Korean and tables run well below four characters a token


class Evidence(BaseModel):
    doc_id: str = Field(description="the document id exactly as given, D#")
    quote: str = Field(description="text copied verbatim from that document")


class Judgement(BaseModel):
    criterion_number: int
    judgement: Literal["supported", "refuted", "not_done", "not_in_record", "not_applicable"]
    evidence: list[Evidence] = Field(description="one to three quotes for supported, refuted or not_applicable; empty otherwise")
    missing_test: str = Field(description="for not_done: the test or examination whose result is missing; empty otherwise")


class Judgements(BaseModel):
    judgements: list[Judgement]


class Counter(BaseModel):
    verdict: Literal["stands", "withdrawn"]
    refuting_text_kind: Literal["result_or_finding", "history", "impression_or_plan"]
    counter_evidence: list[Evidence] = Field(description="verbatim quotes that speak against the refutation; empty when it stands")
    reason: str = Field(description="one or two sentences")


class RecordTooLong(ValueError):
    """The record does not fit the host's context with the answer budget; the caller keeps its per-document method."""


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _field(item, name: str, default=None):
    return item.get(name, default) if isinstance(item, dict) else getattr(item, name, default)


def documents_of(patient_id: str) -> list[dict]:
    """Every record document of a patient in date order: id (the path under the patient's folder, as emr.py names
    documents), date, name, text."""
    docs = []
    for path in sorted((EMR_ROOT / patient_id).glob("*/*")):
        text = path.read_text(encoding="utf-8", errors="ignore") if path.is_file() else ""
        if text.strip():
            day = path.parent.name
            docs.append({"id": str(path.relative_to(EMR_ROOT / patient_id)), "date": f"{day[:4]}-{day[4:6]}-{day[6:8]}",
                         "name": path.stem, "text": text})
    return docs


def _record(documents: list[dict]) -> tuple[str, dict[str, dict]]:
    """The record as one text with a short label per document, and label -> document."""
    labelled = {f"D{i}": d for i, d in enumerate(documents, 1)}
    text = "\n\n".join(f'## [{k}] {d.get("date", "")} {d.get("name", "")}\n{d["text"].strip()}' for k, d in labelled.items())
    return text, labelled


def _fits(prompt: str) -> None:
    if len(prompt) / _CHARS_PER_TOKEN + JUDGE_MAX_TOKENS > BACKENDS[ACTIVE].context:
        raise RecordTooLong(f"{len(prompt):,} characters of rules, record and criteria")


def _quote_check(evidence: list[dict], texts: dict[str, str]) -> list[dict]:
    """The quotes found verbatim in the record, each with the label of the document that holds it."""
    found = []
    for e in evidence:
        label = m.group(0) if (m := re.search(r"D\d+", e["doc_id"])) else e["doc_id"]
        # a quote of several record lines is checked line by line: the model joins rows that are not adjacent
        parts = [_norm(x) for x in e["quote"].splitlines() if _norm(x)]
        whole = _norm(e["quote"])
        if parts and all(x in texts.get(label, "") for x in parts):
            found.append({"label": label, "quote": e["quote"]})
        elif whole and (other := next((k for k, t in texts.items() if whole in t), None)):
            found.append({"label": other, "quote": e["quote"]})
    return found


def _counter_check(name: str, record: str, texts: dict[str, str], row: dict) -> dict:
    """Both runs of the opposite question for one decline-deciding refutation; stands only when both say so."""
    quotes = "\n".join(f'- [{e["label"]}] "{e["quote"]}"' for e in row["_found"])
    prompt = (f"{COUNTER_RULES}\n\n# Medical record\n{record}\n\n# Candidate diagnosis\n{name}\n\n"
              f"# Criterion ({row['category']})\n{row['criterion']}\n\n# Text the reviewer quoted as refuting it\n{quotes}")
    call = structured(Counter, COUNTER_MAX_TOKENS)

    def one(_) -> dict:
        try:
            c = call(prompt).model_dump()
            c["counter_evidence"] = _quote_check(c["counter_evidence"], texts)
            return c
        except Exception as exc:  # noqa: BLE001 — a failed check must not let a refutation stand unchecked
            return {"verdict": "error", "reason": str(exc)[:200], "counter_evidence": [], "refuting_text_kind": ""}

    with ThreadPoolExecutor(RUNS) as pool:
        runs = list(pool.map(one, range(RUNS)))
    return {"stands": all(r["verdict"] == "stands" for r in runs), "runs": runs}


def judge_candidate(name: str, criteria: list, documents: list[dict], rules: str = JUDGE_RULES) -> list[dict]:
    """One row per criterion, in the order given. criteria: objects or dicts with text, category and scope (as
    graph.Criterion); documents: dicts with id, date, name and text (documents_of). rules: the judging prompt, for a
    caller that judges something other than diagnostic criteria (case_profile). Raises RecordTooLong when the record
    cannot be read whole."""
    if not criteria:
        return []
    record, labelled = _record(documents)
    texts = {k: _norm(d["text"]) for k, d in labelled.items()}
    listed = "\n".join(f'{i}. [{_field(c, "category", "necessary")}] {_field(c, "text")}' for i, c in enumerate(criteria, 1))
    prompt = f"{rules}\n\n# Medical record\n{record}\n\n# Candidate diagnosis\n{name}\n\n# Criteria\n{listed}"
    _fits(prompt)
    call = structured(Judgements, JUDGE_MAX_TOKENS)

    def one(_) -> dict:
        try:
            return {j.criterion_number: j.model_dump() for j in call(prompt).judgements}
        except Exception as exc:  # noqa: BLE001 — a failed run leaves every criterion of it unagreed, not the pipeline down
            return {"error": str(exc)[:200]}

    with ThreadPoolExecutor(RUNS) as pool:
        runs = list(pool.map(one, range(RUNS)))
    rows = []
    for i, c in enumerate(criteria, 1):
        answers = [r.get(i) for r in runs]
        words = [a["judgement"] if a else "error" for a in answers]
        detail = words[0] if len(set(words)) == 1 and words[0] != "error" else "split"
        found = _quote_check(answers[0]["evidence"], texts) if detail in ("supported", "refuted", "not_applicable") else []
        # the graph reads a judgement that names no source as unconfirmed, so one without a verbatim quote is that here too
        if detail in ("supported", "refuted", "not_applicable") and not found:
            detail = "quote_not_in_record"
        errors = [r["error"] if "error" in r else f"run {k} gave no answer for this criterion"
                  for k, (r, a) in enumerate(zip(runs, answers), 1) if a is None]
        rows.append({"criterion": _field(c, "text"), "category": _field(c, "category", "necessary"),
                     "scope": _field(c, "scope", "whole") or "whole", "detail": detail, "runs": words, "_found": found,
                     "missing_test": answers[0]["missing_test"] if detail == "not_done" else "", "counter": None,
                     "run_errors": errors})
    deciding = [r for r in rows if r["detail"] == "refuted" and r["category"] in DECLINING]
    with ThreadPoolExecutor(max(1, len(deciding))) as pool:
        for row, counter in zip(deciding, pool.map(lambda r: _counter_check(name, record, texts, r), deciding)):
            row["counter"] = counter
            failed = [r["reason"] for r in counter["runs"] if r["verdict"] == "error"]
            if failed:  # the check itself did not run: the refutation is neither confirmed nor withdrawn, and does not decline
                row["detail"], row["run_errors"] = "refutation_unchecked", row["run_errors"] + [f"counter-evidence check: {x}" for x in failed]
            elif not counter["stands"]:
                row["detail"] = "refutation_withdrawn"
    for row in rows:
        row["judgement"] = PIPELINE.get(row["detail"], "unconfirmed")
        row["evidence"] = [{"doc_id": labelled[e["label"]]["id"], "date": labelled[e["label"]].get("date"),
                            "name": labelled[e["label"]].get("name"), "quote": e["quote"]} for e in row.pop("_found")]
        if row["counter"]:
            for run in row["counter"]["runs"]:
                run["counter_evidence"] = [{"doc_id": labelled[e["label"]]["id"], "quote": e["quote"]} for e in run["counter_evidence"]]
    return rows


def workup_lines(rows: list[dict]) -> list[dict]:
    """The tests a candidate still needs, one per criterion the record could not settle for want of a result: the
    test that would confirm the diagnosis outright first, then specific findings, then the conditions it requires."""
    lines = [{"test": r["missing_test"], "criterion": r["criterion"], "category": r["category"], "scope": r["scope"]}
             for r in rows if r["detail"] == "not_done" and r["missing_test"]]
    rank = {c: i for i, c in enumerate(CATEGORY_ORDER)}
    return sorted(lines, key=lambda x: rank.get(x["category"], len(rank)))


def as_pipeline_fields(row: dict) -> dict:
    """The fields graph.AttributedVerification is built from: the first quote as content and source, and the
    detail as the flag of an unconfirmed judgement."""
    first = row["evidence"][0] if row["evidence"] else {}
    return {"criterion": row["criterion"], "content": first.get("quote", ""), "judgement": row["judgement"],
            "source": first.get("name"), "date": first.get("date"),
            "flag": row["detail"] if row["judgement"] == "unconfirmed" else None}
