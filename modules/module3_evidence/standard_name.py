import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, Field

from .llm_call import structured

# Input: a candidate name under which the criteria search found nothing, the patient's age and sex, and the
# pipeline's own search function. Output: search_under_standard_name(name, patient, find_criteria) -> None when no
# standard name stands, else the name searched, the source and items found, the fit verdict and the criteria to use
# (borrowed_criteria). Algorithm: the model names the disease entity whose criteria one would look up
# (prompts/standard_name.txt), twice; the name stands only if both runs give it, it differs from the candidate's
# name and it is an exact MONDO label or synonym or an exact SNOMED CT term. The criteria search is repeated under
# that name, and a second question (prompts/criteria_fit.txt), again twice, says what the items found describe
# compared with the candidate. Criteria of the same or a broader disease from a source about that disease, and
# criteria of one component or one kind, are handed over as specific findings: they support, rank and give workup
# lines, and can neither decline the candidate nor mark it supported (the clinician's decision, 2026-11-22). Any
# other verdict leaves the candidate without criteria. Measured 2026-11: 20 of 20 validated names right. Fit check
# on 32 unseen pairs: of 15 criteria sets of a neighbouring disease or another form 12 were rejected and 2 accepted
# as a broader disease, both runs agreeing; 11 of 12 right sets accepted, 5 of 5 partial ones read as partial.

PROMPTS = Path(__file__).parent / "prompts"
NAME_RULES = (PROMPTS / "standard_name.txt").read_text(encoding="utf-8").strip()
FIT_RULES = (PROMPTS / "criteria_fit.txt").read_text(encoding="utf-8").strip()
MONDO_JSON = Path(__file__).resolve().parents[2] / "data_prep" / "mondo.json"
# Criteria found under a standard name never decide the candidate's status (the clinician's decision, 2026-11-22:
# they are not used to decline). The fit check let 2 of 15 wrong criteria sets through, and one of those would
# decline, or confirm, a diagnosis it does not define. See borrowed_criteria.
COVERS = {"same": "whole", "broader": "whole", "component": "part", "narrower": "part",
          "other_form": "mismatch", "other_disease": "mismatch"}


class Name(BaseModel):
    number: int
    standard_name: str
    has_standard_name: bool
    other_entities: list[str] = Field(description="standard names of other conditions the name joins; empty when none")
    dropped: list[str] = Field(description="modifiers removed from the name; empty when none")
    kind: Literal["disease", "state"]


class Names(BaseModel):
    names: list[Name]


class Fit(BaseModel):
    relation: Literal["same", "broader", "component", "narrower", "other_form", "other_disease"]
    source: Literal["about_diagnosis", "incidental"]
    reason: str = Field(description="one short sentence")


def _norm(name: str) -> str:
    name = re.sub(r"\(disease\)$", "", name.lower().replace("’", "'"))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", name)).strip()


_load_lock = threading.Lock()


@lru_cache(maxsize=1)
def _mondo() -> frozenset[str]:
    """Normalised MONDO labels and exact synonyms of the terms that are not deprecated; empty without mondo.json."""
    if not MONDO_JSON.exists():
        return frozenset()
    names = set()
    for node in json.loads(MONDO_JSON.read_text(encoding="utf-8"))["graphs"][0]["nodes"]:
        meta = node.get("meta") or {}
        if "MONDO_" not in node.get("id", "") or not node.get("lbl") or meta.get("deprecated"):
            continue
        names.add(_norm(node["lbl"]))
        names.update(_norm(s["val"]) for s in meta.get("synonyms", []) if s.get("pred") == "hasExactSynonym")
    return frozenset(names)


@lru_cache(maxsize=1)
def _snomed() -> dict:
    """Lower-cased SNOMED CT terms of the local licensed extract; empty when snomed.py or the extract is missing."""
    try:
        from ..module3_deterministic.snomed import load_terms

        return load_terms().term2ids
    except (ImportError, OSError):
        return {}


def ontologies() -> list[str]:
    """Which ontologies can validate a name here. With neither, no standard name can stand."""
    with _load_lock:  # the first callers are the graph's parallel branches: load each table once
        return (["MONDO"] if _mondo() else []) + (["SNOMED"] if _snomed() else [])


def in_ontology(name: str) -> list[str]:
    ontologies()
    plain = name.strip().lower()
    return (["MONDO"] if _norm(name) in _mondo() else []) + (["SNOMED"] if plain in _snomed() or plain.replace("-", " ") in _snomed() else [])


def propose(name: str) -> dict | None:
    """The standard name both runs agree on, when it is another name than the candidate's and an exact ontology
    term; None otherwise. The candidate's own name is never replaced — this is only the name to search under."""
    if not ontologies():  # nothing to validate a name against: do not spend the two requests
        return None
    call = structured(Names, 16384)

    def one(_) -> Name | None:
        try:
            return next(iter(call(f"{NAME_RULES}\n\n1. {name}").names), None)
        except Exception:  # noqa: BLE001 — no proposal, the candidate simply stays without criteria
            return None

    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(one, range(2))
    if not a or not b or _norm(a.standard_name) != _norm(b.standard_name) or _norm(a.standard_name) == _norm(name):
        return None
    ontology = in_ontology(a.standard_name)
    if not ontology:
        return None
    return {"name": a.standard_name.strip(), "ontology": ontology, "other_entities": a.other_entities, "dropped": a.dropped}


def use_of(a: dict, b: dict) -> str:
    """usable, partial, weak, mismatch or needs_review from the two fit runs, compared on what they mean for use."""
    covers = {COVERS[a["relation"]], COVERS[b["relation"]]}
    if len(covers) > 1:
        return "needs_review"
    if covers == {"mismatch"}:
        return "mismatch"
    if covers == {"part"}:
        return "partial"
    return "usable" if a["source"] == b["source"] == "about_diagnosis" else "weak"


def fit(name: str, patient: str, searched: str, source_doc: str, items: list) -> dict:
    """{"runs": [two verdicts], "use": ...}; items are criteria_extract.Item tuples or dicts with text, category, scope."""
    get = lambda it, key: it.get(key) if isinstance(it, dict) else getattr(it, key)  # noqa: E731
    listed = "\n".join(f'- [{get(it, "category")}{" · " + get(it, "scope") if (get(it, "scope") or "whole") != "whole" else ""}] {get(it, "text")}'
                       for it in items)
    prompt = (f"{FIT_RULES}\n\n# Candidate diagnosis\n{name}\n\n# Patient\n{patient}\n\n"
              f"# Name the search was repeated under\n{searched}\n\n# Source found\n{source_doc}\n\n# Items extracted\n{listed}")
    call = structured(Fit, 16384)

    def one(_) -> dict | None:
        try:
            return call(prompt).model_dump()
        except Exception:  # noqa: BLE001
            return None

    with ThreadPoolExecutor(2) as pool:
        runs = list(pool.map(one, range(2)))
    return {"runs": runs, "use": use_of(*runs) if all(runs) else "error"}


def patient_line(vignette: str) -> str:
    """Age and sex as the vignette states them — all the fit check is told about the patient. An age is a number
    of years said as an age ("67세", "67-year-old", "67/M"), so that "for 3 days" or "for 5 years" before it is not
    read as one; failing that, an infant's age."""
    sex = re.search(r"(남자|여자|남성|여성|남아|여아|\bmale\b|\bfemale\b|\bman\b|\bwoman\b|\bboy\b|\bgirl\b)", vignette, flags=re.I)
    slashed = re.search(r"\b(\d{1,3})\s*/\s*([MF])\b", vignette)
    age = (re.search(r"\d{1,3}\s*세|\d{1,3}[- ]?(years?|yrs?)[- ]old", vignette, flags=re.I)
           or (None if slashed else re.search(r"생후\s*\d{1,3}\s*(개월|주|일)|\d{1,3}[- ]?(month|week|day)s?[- ]old", vignette, flags=re.I)))
    if not age and slashed:
        return f"{slashed.group(1)} years {'male' if slashed.group(2) == 'M' else 'female'}"
    return " ".join(m.group(0) for m in (age, sex) if m)


def borrowed_criteria(items: list) -> list[dict]:
    """The items as criteria for the candidate. Every item that plays a deciding role in Module 3's status rule
    (precondition, necessary, exclusion, sufficient) becomes a specific finding: it then supports and ranks, and can
    neither decline the candidate nor mark it supported on its own. The role the source gave it is kept in
    original_category."""
    get = lambda it, key, default=None: it.get(key, default) if isinstance(it, dict) else getattr(it, key, default)  # noqa: E731
    return [{"text": get(it, "text"), "scope": get(it, "scope", "whole") or "whole", "item_id": get(it, "id", ""),
             "checkable_by": get(it, "checkable_by", ""), "refute_requires": list(get(it, "refute_requires", []) or []),
             "original_category": get(it, "category"),
             "category": get(it, "category") if get(it, "category") in ("specific", "nonspecific") else "specific"}
            for it in items]


def search_under_standard_name(name: str, patient: str, find_criteria: Callable, trail: dict | None = None) -> dict | None:
    """Called only when the search under the candidate's own name found nothing. find_criteria is
    criteria_ddx.find_criteria; trail is its dict of the pages opened, when the caller logs them. Returns None when
    no standard name stands; otherwise a dict whose "criteria" is the list to verify (empty unless the fit is usable
    or partial) and whose "source_doc" says under which name and from which document they came."""
    proposal = propose(name)
    if not proposal:
        return None
    extraction, source_doc, detail, _ = find_criteria(proposal["name"], trail=trail) if trail is not None else find_criteria(proposal["name"])
    out = {"searched_as": proposal["name"], "ontology": proposal["ontology"], "found": bool(extraction and extraction.items),
           "detail": detail, "fit": None, "use": "none", "criteria": [], "rules": [], "source_doc": None,
           "extraction": extraction.meta if extraction else None}
    if not out["found"]:
        return out
    out["fit"] = fit(name, patient, proposal["name"], source_doc, extraction.items)
    out["use"] = out["fit"]["use"]
    if out["use"] in ("usable", "partial"):
        out["criteria"] = borrowed_criteria(extraction.items)
        # the source's combination and points rules count necessary items, which are not kept as such: no rules
        out["source_doc"] = f'Criteria of {proposal["name"]} ({"the head disease" if out["use"] == "usable" else "one part"} of this candidate): {source_doc}'
    return out
