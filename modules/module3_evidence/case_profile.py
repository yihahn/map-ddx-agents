import argparse
import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from . import record_judge as rj
from .llm_call import structured

# Input: the candidates Module 3 left without usable criteria, and the patient's record. Output: build_profile(name)
# -> the feature profile of a diagnosis from published case reports (each feature with its kind, the reports that
# state it and a verbatim quote from each), kept under embeddings/case_profiles/ by diagnosis name and reused for
# every later patient; link_profile(name, profile, documents) -> each feature judged against the whole record. The
# command line runs both for one patient after the Module 3 report exists and writes
# modules/module3_evidence/output/<PID>/case_profiles.json and .md. Algorithm: the model splits the name into the
# disease phrase a title carries and its qualifiers; code searches PubMed for case reports and reads the abstracts;
# two screening runs keep the reports of this diagnosis or one kind of it (reports of the same disease from another
# cause are added when fewer than MIN_KEPT remain); when PubMed Central serves the full text of at least MIN_PAPERS
# kept reports the findings are taken one report per request and grouped, otherwise from the abstracts in one
# request; code keeps a finding only when its quote is found in the text. A profile is not a diagnostic criterion:
# it gives supported lines and workup lines and never declines. Measured 2026-11: 84 % of linked lines right from
# full text, 76 % from abstracts; 2.2 request-hours per new diagnosis, of which 80 % is cached by name.

PROMPTS = Path(__file__).parent / "prompts"
SEARCH_RULES, SCREEN_RULES, ABSTRACT_RULES, REPORT_RULES, MERGE_RULES = (
    (PROMPTS / f"profile_{n}.txt").read_text(encoding="utf-8").strip() for n in ("search", "screen", "abstracts", "report", "merge"))
# The judging prompt of record_judge with its first sentence saying what is judged here.
_FIRST = "You judge diagnostic criteria of one candidate diagnosis"
assert _FIRST in rj.JUDGE_RULES
LINK_RULES = rj.JUDGE_RULES.replace(_FIRST, "Each numbered criterion below is a finding that published case reports of one "
                                    "candidate diagnosis describe in their patients. You judge these findings")
ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "embeddings" / "case_profiles"  # by diagnosis name, no patient data; embeddings/ is not tracked
OUT = Path(__file__).resolve().parent / "output"
VERSION = 1           # raise when a prompt or rule here changes: older cached profiles are then rebuilt
PER_QUERY, WANT = 12, 12
MIN_KEPT = 3          # below this many reports of the diagnosis itself, same-disease reports of another cause are added
MIN_PAPERS = 2        # full texts needed before the profile is built from full text
MIN_BODY_CHARS = 2000
OWN = ("same", "narrower")
WIDER = (*OWN, "other_cause_or_setting")
Kind = Literal["exposure_or_trigger", "symptom_or_sign", "laboratory", "imaging", "pathology", "course_or_response", "diagnostic_basis"]
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


class Search(BaseModel):
    term: str = Field(description="the disease phrase alone, as a case report title would word it")
    alternatives: list[str] = Field(description="up to two other wordings of that same phrase; empty if none")
    qualifiers: list[str] = Field(description="each cause, organism, site or age group the name adds, as one short search phrase; empty if none")


class Screen(BaseModel):
    pmid: str
    reported_diagnosis: str = Field(description="the final diagnosis of the reported patient, in the abstract's words")
    verdict: Literal["same", "narrower", "other_cause_or_setting", "neighbour", "different", "not_a_case"]


class Screens(BaseModel):
    reports: list[Screen]


class Cite(BaseModel):
    pmid: str
    quote: str = Field(description="words copied verbatim from that abstract")


class Feature(BaseModel):
    feature: str = Field(description="one finding, stated so that it can be checked in another patient's record")
    kind: Kind
    reports: list[Cite]


class Profile(BaseModel):
    features: list[Feature]


class Finding(BaseModel):
    finding: str = Field(description="one finding, stated so that it can be checked in another patient's record")
    kind: Kind
    quote: str = Field(description="words copied verbatim from the report")


class Findings(BaseModel):
    findings: list[Finding]


class Group(BaseModel):
    feature: str = Field(description="the shared finding, worded at the level at which it recurs")
    kind: Kind
    members: list[str] = Field(description="ids of the findings that are this same observation")


class Groups(BaseModel):
    features: list[Group]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _sources():
    from ..module3_deterministic import ddxcriteria_sources  # PubMed and PMC access, with NCBI's rate limit

    return ddxcriteria_sources


def _cache_path(name: str) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:60]
    return CACHE / f"{slug}_{hashlib.sha1(_norm(name).encode()).hexdigest()[:8]}.json"


def _search(name: str) -> dict:
    clean = lambda xs: [x.strip().strip('"') for x in xs if x.strip().strip('"')]  # noqa: E731
    try:
        s = structured(Search, 16384)(f"{SEARCH_RULES}\n\n# Candidate diagnosis\n{name}")
        return {"term": s.term.strip().strip('"') or name, "alternatives": clean(s.alternatives)[:2], "qualifiers": clean(s.qualifiers)}
    except Exception:  # noqa: BLE001 — the name itself is then the search phrase
        return {"term": name, "alternatives": [], "qualifiers": []}


def _queries(search: dict) -> list[str]:
    """Most specific first: the phrase in the title with every qualifier, with any qualifier, alone, then anywhere."""
    phrases = [search["term"], *search["alternatives"]]
    title = " OR ".join(f'"{p}"[Title]' for p in phrases)
    anywhere = " OR ".join(f'"{p}"[Title/Abstract]' for p in phrases)
    quals = [f'"{q}"[Title/Abstract]' for q in search["qualifiers"]]
    tiers = ([f"({title}) AND " + " AND ".join(quals)] if quals else []) + \
            ([f"({title}) AND (" + " OR ".join(quals) + ")"] if len(quals) > 1 else []) + [f"({title})", f"({anywhere})"]
    return [t + " AND case reports[pt] AND hasabstract" for t in tiers]


def _retrieve(search: dict) -> tuple[list[dict], list[dict]]:
    src = _sources()
    pmids, queries = [], []
    phrases = [p.lower() for p in (search["term"], *search["alternatives"])]
    for term in _queries(search):
        count, ids, warns = src.pubmed_search(term, PER_QUERY)
        queries.append({"term": term, "count": count, "warnings": warns})
        lost = {w.split('"')[1].lower() for w in warns if w.count('"') >= 2}
        if all(p in lost for p in phrases):  # PubMed found none of the phrases and searched the rest: not this diagnosis
            continue
        pmids += [p for p in ids if p not in pmids]
        if len(pmids) >= WANT:
            break
    meta = src.pubmed_meta(pmids[:WANT])
    reports = [{"pmid": p, "pmcid": meta[p].get("pmcid", ""), "title": meta[p]["title"], "year": meta[p]["year"],
                "journal": meta[p]["journal"], "abstract": meta[p]["abstract"]} for p in pmids[:WANT] if p in meta and meta[p]["abstract"]]
    return reports, queries


def _abstracts(reports: list[dict]) -> str:
    return "\n\n".join(f'## PMID {r["pmid"]} ({r["journal"]}, {r["year"]})\n{r["title"]}\n{r["abstract"]}' for r in reports)


def _screen(name: str, reports: list[dict]) -> dict[str, list[dict]]:
    call = structured(Screens, 32768)
    prompt = f"{SCREEN_RULES}\n\n# Candidate diagnosis\n{name}\n\n# Abstracts\n{_abstracts(reports)}"
    with ThreadPoolExecutor(2) as pool:
        runs = [{s.pmid.strip(): s.model_dump() for s in out.reports} for out in pool.map(call, [prompt, prompt])]
    blank = {"reported_diagnosis": "", "verdict": "not_a_case"}
    return {r["pmid"]: [run.get(r["pmid"], {"pmid": r["pmid"], **blank}) for run in runs] for r in reports}


def _keep(screened: dict[str, list[dict]]) -> tuple[list[str], str]:
    own = [p for p, runs in screened.items() if all(s["verdict"] in OWN for s in runs)]
    if len(own) >= MIN_KEPT:
        return own, "this diagnosis"
    wider = [p for p, runs in screened.items() if all(s["verdict"] in WIDER for s in runs)]
    return wider, "this diagnosis" if len(wider) == len(own) else "same disease, other cause or setting included"


def _pmc_text(pmcid: str) -> str | None:
    """Title, abstract and body of a PMC article with section titles as ## lines; None when PMC serves no body."""
    root, _ = _sources().ncbi("efetch.fcgi", {"db": "pmc", "id": pmcid.replace("PMC", ""), "retmode": "xml"})
    if root is None:
        return None
    text = lambda el: " ".join("".join(el.itertext()).split())  # noqa: E731
    head, body = [], []
    if (title := root.find(".//article-title")) is not None:
        head.append("# " + text(title))
    if (abstract := root.find(".//abstract")) is not None:
        head += ["## Abstract", text(abstract)]

    def walk(node) -> None:
        for child in node:
            if child.tag == "sec":
                if (heading := child.find("title")) is not None:
                    body.append("## " + text(heading))
                walk(child)
            elif child.tag == "table-wrap":
                for row in child.iter("tr"):
                    cells = [text(c) for c in row if c.tag in ("td", "th")]
                    if any(cells):
                        body.append(" | ".join(cells))
            elif child.tag in ("p", "list", "disp-quote", "boxed-text") and text(child):
                body.append(text(child))

    for b in root.findall(".//body"):
        walk(b)
    return "\n".join(head + body) if sum(len(x) for x in body) >= MIN_BODY_CHARS else None


def _from_abstracts(name: str, reports: list[dict]) -> list[dict]:
    out = structured(Profile, 49152)(f"{ABSTRACT_RULES}\n\n# Diagnosis\n{name}\n\n# Abstracts\n{_abstracts(reports)}").features
    text = {r["pmid"]: _norm(r["title"] + " " + r["abstract"]) for r in reports}
    features = []
    for f in out:
        cites = []
        for c in f.reports:
            pmid = m.group(0) if (m := re.search(r"\d+", c.pmid)) else c.pmid
            if pmid in text and _norm(c.quote) and _norm(c.quote) in text[pmid]:
                cites.append({"pmid": pmid, "quote": c.quote})
        if cites:
            features.append({"feature": f.feature.strip(), "kind": f.kind, "n": len({c["pmid"] for c in cites}), "reports": cites})
    return sorted(features, key=lambda f: -f["n"])


def _from_full_texts(name: str, papers: list[dict]) -> list[dict]:
    call = structured(Findings, 32768)

    def read(paper: dict) -> list[dict]:
        out = call(f"{REPORT_RULES}\n\n# Diagnosis\n{name}\n\n# Case report (PMID {paper['pmid']})\n{paper['text']}").findings
        text = _norm(paper["text"])
        return [{"finding": f.finding.strip(), "kind": f.kind, "quote": f.quote} for f in out if _norm(f.quote) and _norm(f.quote) in text]

    with ThreadPoolExecutor(3) as pool:
        found = list(pool.map(read, papers))
    items = {f"P{i}.{j}": (p["pmid"], f) for i, (p, fs) in enumerate(zip(papers, found), 1) for j, f in enumerate(fs, 1)}
    listed = "\n".join(f'{k} [{f["kind"]}] {f["finding"]}' for k, (_, f) in items.items())
    groups = structured(Groups, 49152)(f"{MERGE_RULES}\n\n# Diagnosis\n{name}\n\n# Findings\n{listed}").features if items else []
    used, features = set(), []
    for g in groups:
        members = [m.strip() for m in g.members if m.strip() in items and m.strip() not in used]
        used |= set(members)
        if members:
            features.append({"feature": g.feature.strip(), "kind": g.kind, "members": members})
    # a finding the grouping left out, or named twice, stays a feature of its own
    features += [{"feature": f["finding"], "kind": f["kind"], "members": [k]} for k, (_, f) in items.items() if k not in used]
    for f in features:
        f["reports"] = [{"pmid": items[m][0], "quote": items[m][1]["quote"]} for m in f.pop("members")]
        f["n"] = len({r["pmid"] for r in f["reports"]})
    return sorted(features, key=lambda f: -f["n"])


def build_profile(name: str) -> dict:
    """The profile of one diagnosis name, from the cache when it was built before. Every finished step is saved, so
    an interrupted build resumes; two threads asking for the same name build it once."""
    path = _cache_path(name)
    with _locks_guard:
        lock = _locks.setdefault(str(path), threading.Lock())
    with lock:
        p = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if p.get("version") != VERSION:
            p = {"version": VERSION, "name": name}
        if p.get("done"):
            return p
        CACHE.mkdir(parents=True, exist_ok=True)

        def save() -> None:
            path.write_text(json.dumps(p, ensure_ascii=False, indent=1), encoding="utf-8")

        if "search" not in p:
            p["search"] = _search(name)
        if "reports" not in p:
            p["reports"], p["queries"] = _retrieve(p["search"])
            save()
        if "screen" not in p:
            p["screen"] = _screen(name, p["reports"]) if p["reports"] else {}
            save()
        p["kept"], p["basis"] = _keep(p["screen"])
        kept = [r for r in p["reports"] if r["pmid"] in p["kept"]]
        if "full_texts" not in p:
            p["full_texts"] = [{"pmid": r["pmid"], "pmcid": r["pmcid"], "text": t} for r in kept if r["pmcid"] and (t := _pmc_text(r["pmcid"]))]
            save()
        if len(p["full_texts"]) >= MIN_PAPERS:
            p["read_from"], p["n_reports"] = "full text", len(p["full_texts"])
            p["features"] = _from_full_texts(name, p["full_texts"])
        else:
            p["read_from"], p["n_reports"] = "abstracts", len(kept)
            p["features"] = _from_abstracts(name, kept) if kept else []
        p["done"] = True
        save()
        return p


def link_profile(name: str, profile: dict, documents: list[dict]) -> list[dict]:
    """The profile's features judged against the whole record (record_judge rows). A finding of a single report is
    an anecdote: it is judged only where it is the exposure or the diagnostic basis, or where too few reports were
    read for any finding to recur."""
    n = profile["n_reports"]
    chosen = [f for f in profile["features"] if n < 3 or f["n"] >= 2 or f["kind"] in ("diagnostic_basis", "exposure_or_trigger")]
    criteria = [{"text": f["feature"], "category": f'{f["kind"]}, {f["n"]} of {n} case reports', "scope": "whole"} for f in chosen]
    rows = rj.judge_candidate(name, criteria, documents, rules=LINK_RULES)
    for row, f in zip(rows, chosen):
        row["pmids"] = sorted({r["pmid"] for r in f["reports"]})
    return rows


def run_patient(patient_id: str, names: list[str], documents: list[dict], workers: int = 3) -> list[dict]:
    """Profiles and their record lines for the candidates named; the step that runs after the Module 3 report."""
    def one(name: str) -> dict:
        try:
            profile = build_profile(name)
            rows = link_profile(name, profile, documents) if profile["features"] else []
        except Exception as exc:  # noqa: BLE001 — one failed candidate must not sink the patient
            return {"name": name, "error": str(exc)[:300], "rows": []}
        print(f'  {patient_id} {name[:45]} — {profile["read_from"]}, {profile["n_reports"]} reports, {len(rows)} features judged', flush=True)
        return {"name": name, "read_from": profile["read_from"], "basis": profile["basis"], "n_reports": profile["n_reports"],
                "pmids": [r["pmid"] for r in profile["reports"] if r["pmid"] in profile["kept"]], "rows": rows,
                "workup": rj.workup_lines(rows)}

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, names))


def markdown(patient_id: str, results: list[dict]) -> str:
    lines = [f"# {patient_id} — case-report profiles of the candidates without criteria", "",
             "A profile lists what published case reports describe; it supports and names tests, it never declines.", ""]
    for c in results:
        lines += ["", f'## {c["name"]}']
        if c.get("error") or not c["rows"]:
            lines.append(c.get("error") or "No case report of this diagnosis was found.")
            continue
        lines.append(f'{c["n_reports"]} case reports read from {c["read_from"]} ({c["basis"]}): PMID {", ".join(c["pmids"])}')
        for detail in ("supported", "refuted", "not_done", "not_in_record", "not_applicable", "quote_not_in_record", "split"):
            for r in (x for x in c["rows"] if x["detail"] == detail):
                quotes = "; ".join(f'"{e["quote"]}" ({e["date"]} {e["name"]})' for e in r["evidence"])
                lines.append(f'- {detail} [{r["category"]}] {r["criterion"]}' + (f' — {quotes or r["missing_test"]}' if quotes or r["missing_test"] else ""))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Case-report profiles for one patient's candidates without criteria")
    parser.add_argument("patient")
    parser.add_argument("--run-dir", type=Path, help="Module 3 run folder (default: the patient's newest)")
    parser.add_argument("--input", type=Path, help="a JSON with candidates, declined and documents, instead of a run folder")
    parser.add_argument("--names", nargs="*", help="diagnosis names; default: every diagnosis without criteria")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    from .run import from_run_dir

    inp = json.loads(args.input.read_text(encoding="utf-8")) if args.input else from_run_dir(args.patient, args.run_dir)
    names = args.names or [c["name"] for c in inp["candidates"] + inp["declined"] if not c["criteria"]]
    results = run_patient(args.patient, names, inp["documents"], args.workers)
    out = OUT / args.patient
    out.mkdir(parents=True, exist_ok=True)
    (out / "case_profiles.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "case_profiles.md").write_text(markdown(args.patient, results), encoding="utf-8")


if __name__ == "__main__":
    main()
