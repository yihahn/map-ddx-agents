from concurrent.futures import ThreadPoolExecutor

from modules.module3_evidence import record_judge as rj

from .chunks import CHUNK_CHARS, split_documents

# Input: what module3_evidence.record_judge.judge_candidate takes — a candidate diagnosis, its criteria and every
# document of the record. Output: the same rows (one per criterion: judgement, detail, verbatim quotes with their
# documents, missing test, counter-evidence check), with "parts" (the detail each part of the record gave) added.
# Algorithm: a record that fits one part goes to the original function unchanged. A longer one is cut into parts of
# at most CHUNK_CHARS characters (chunks.split_documents) and every part is judged by the original function, whole
# criteria list, two runs, quote check and all. Per criterion the parts are then put together: when only one kind of
# quoted judgement occurs (supported, refuted or not_applicable) it stands with the quotes of the parts that gave
# it; when the parts disagree (supported in one, refuted in another), the documents both sides quoted are judged
# again as one small record; when no part has a quoted judgement the criterion stays unconfirmed (not_done before
# the weaker reasons). A refuted precondition or necessary criterion — the kind that declines a diagnosis — is put to
# every other part with the opposite question (the original counter-evidence prompt) and stands only when no part
# speaks against it. install() makes this function the one Module 3's graph and narrative_link's judge call.

QUOTED = ("supported", "refuted", "not_applicable")
UNQUOTED = ("not_done", "refutation_withdrawn", "refutation_unchecked", "split", "quote_not_in_record", "not_in_record")
MAX_QUOTES = 6  # a merged row keeps at most this many quotes: each part's first before any part's second

_whole = rj.judge_candidate


def _quotes(answers: list[dict], detail: str) -> list[dict]:
    """The quotes of the parts that gave this detail, at most MAX_QUOTES, back in record order."""
    lists = [a["evidence"] for a in answers if a["detail"] == detail]
    picked = [(p, i) for i in range(max((len(x) for x in lists), default=0)) for p, x in enumerate(lists) if i < len(x)]
    return [lists[p][i] for p, i in sorted(picked[:MAX_QUOTES])]


def _small_record(evidence: list[dict], documents: list[dict]) -> list[dict]:
    """The documents the quotes come from, in record order; cut down to the quoted text when they pass one part."""
    ids = {e["doc_id"] for e in evidence}
    docs = [d for d in documents if d["id"] in ids]
    if sum(len(d["text"]) for d in docs) > CHUNK_CHARS:
        docs = [d | {"text": "\n".join(e["quote"] for e in evidence if e["doc_id"] == d["id"])} for d in docs]
    return docs


def _counter_elsewhere(name: str, row: dict, parts: list[list[dict]], skip: set[int]) -> None:
    """The opposite question in every part not in skip; the refutation stands only when all of them let it."""
    quoted = [{"label": f'{e.get("date") or ""} {e.get("name") or ""}'.strip() or "record", "quote": e["quote"]}
              for e in row["evidence"]]
    ask = {"_found": quoted, "category": row["category"], "criterion": row["criterion"]}

    def one(part: list[dict]) -> dict:
        record, labelled = rj._record(part)
        counter = rj._counter_check(name, record, {k: rj._norm(d["text"]) for k, d in labelled.items()}, ask)
        for run in counter["runs"]:
            run["counter_evidence"] = [{"doc_id": labelled[e["label"]]["id"], "quote": e["quote"]} for e in run["counter_evidence"]]
        return counter

    others = [p for k, p in enumerate(parts) if k not in skip]
    if not others:
        return
    with ThreadPoolExecutor(len(others)) as pool:
        counters = list(pool.map(one, others))
    runs = (row["counter"]["runs"] if row["counter"] else []) + [r for c in counters for r in c["runs"]]
    row["counter"] = {"stands": all(r["verdict"] == "stands" for r in runs), "runs": runs}
    failed = [r["reason"] for r in runs if r["verdict"] == "error"]
    if failed:
        row["detail"] = "refutation_unchecked"
        row["run_errors"] = row["run_errors"] + [f"counter-evidence check: {x}" for x in failed]
    elif not row["counter"]["stands"]:
        row["detail"] = "refutation_withdrawn"


def _merge(name: str, answers: list[dict], parts: list[list[dict]], documents: list[dict], rules: str) -> dict:
    first = answers[0]
    row = {"criterion": first["criterion"], "category": first["category"], "scope": first["scope"], "missing_test": "",
           "counter": None, "evidence": [], "parts": [a["detail"] for a in answers],
           "run_errors": [f"part {k}: {e}" for k, a in enumerate(answers, 1) for e in a["run_errors"]]}
    kinds = [k for k in QUOTED if any(a["detail"] == k for a in answers)]
    checked: set[int] = set()  # the parts whose own counter-evidence check a refutation already passed
    if len(kinds) == 1:
        row["detail"] = kinds[0]
        row["evidence"] = _quotes(answers, kinds[0])
        checked = {k for k, a in enumerate(answers) if a["detail"] == "refuted"}
        runs = [r for a in answers if a["detail"] == "refuted" and a["counter"] for r in a["counter"]["runs"]]
        row["counter"] = {"stands": True, "runs": runs} if runs else None
    elif kinds:  # the parts disagree: what both sides quoted is read together
        both = [e for a in answers if a["detail"] in QUOTED for e in a["evidence"]]
        again = _whole(name, [{"text": row["criterion"], "category": row["category"], "scope": row["scope"]}],
                       _small_record(both, documents), rules)[0]
        row.update(detail=again["detail"], evidence=again["evidence"], missing_test=again["missing_test"],
                   counter=again["counter"], reconciled=True)
        row["run_errors"] += again["run_errors"]
    else:
        row["detail"] = next(k for k in UNQUOTED if any(a["detail"] == k for a in answers))
        row["evidence"] = [e for a in answers if a["detail"] == row["detail"] for e in a["evidence"]][:MAX_QUOTES]
        row["counter"] = next((a["counter"] for a in answers if a["detail"] == row["detail"] and a["counter"]), None)
        if row["detail"] == "not_done":
            row["missing_test"] = next(a["missing_test"] for a in answers if a["detail"] == "not_done")
    if row["detail"] == "refuted" and row["category"] in rj.DECLINING:
        _counter_elsewhere(name, row, parts, checked)
    row["runs"] = [row["detail"]] * rj.RUNS
    row["judgement"] = rj.PIPELINE.get(row["detail"], "unconfirmed")
    return row


def judge_candidate(name: str, criteria: list, documents: list[dict], rules: str = rj.JUDGE_RULES) -> list[dict]:
    parts = split_documents(documents)
    if len(parts) <= 1 or not criteria:
        return _whole(name, criteria, documents, rules)
    with ThreadPoolExecutor(len(parts)) as pool:
        per_part = list(pool.map(lambda part: _whole(name, criteria, part, rules), parts))
    with ThreadPoolExecutor(min(8, len(criteria))) as pool:
        return list(pool.map(lambda i: _merge(name, [p[i] for p in per_part], parts, documents, rules), range(len(criteria))))


def install() -> None:
    rj.judge_candidate = judge_candidate
