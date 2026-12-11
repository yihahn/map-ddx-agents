import argparse
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from . import recite

# Input: for one patient, the frozen v2.9 note and its reasoning file (rank -> candidate ids), the note's findings with
# their record sentences from recite.py (output/qwen/<PID>/recited.json), and the whole-record criterion judgements
# (output/judgement/<PID>.json from judge.py: per diagnosis each criterion with category, judgement and quoted evidence). Output: under output/criteria/<PID>/ two versions of the note's ranked diagnoses — note_A.md,
# whose evidence holds only what a judged criterion carries (Module 3's way), and note_B.md, which keeps the note's
# other findings beside it (the form the user chose for the DDx Narrative) — with link.json (every finding and
# criterion with how they were matched) and the counts printed. A top-three block has the lines 근거(기준),
# 근거(기준 밖), 반대, 검사, 판단 (no 기전 line; the user's decision, 2026-11-24); a 4~10위 diagnosis keeps its one line.
# Algorithm: a diagnosis's criteria are those of its candidate names in the judgement file. Each fact finding given
# for or against it is asked to the model twice (a third time when the answers differ): which criteria ask about the
# same observation, and does the finding meet, partly meet or contradict each. Only a match in the direction the
# finding is given counts (meets for support, contradicts for a point against): the finding is then (i) criterion
# evidence when that criterion was judged the same way (met, or refuted) and carries the criterion's category,
# (ii) tagged AT_ODDS_TAG when the criterion was judged otherwise, and (iii) outside the criteria when none asks
# about it in that direction — a point against that meets a criterion argues that the observation is not specific,
# which no criterion states. In a top-three block a criterion judged met that no finding speaks to gets a short
# phrase written by the model from those of its quoted sentences the line does not already show; a phrase stands
# only when its values and Latin terms occur in those sentences and the sentence check of recite.py accepts it. A
# criterion judged refuted that the note does not mention is not written into the 반대 line, and a point against that
# contradicts a refuted criterion is tagged 미충족, "not met", not 반박: outside the necessary conditions a criterion
# that is not met does not speak against the diagnosis (the user's decisions, 2026-11-24).
# Before a criterion carries support it is asked (twice, a third time on a difference; once per candidate, without the
# patient) what it means for the diagnosis when it is met: for, against or neither. Criteria lists taken from scoring
# tables hold bands that give no points and rows that only name a measurement; such a row judged met is not evidence.
# Only a criterion that speaks for the diagnosis is used on the support side (the user's decision, 2026-11-25). A
# supporting finding that contradicts such a criterion judged refuted keeps its place and is tagged 미충족 too, and a
# criterion that belongs to a grouped candidate of another name is shown with that candidate's name.
# A clause of the note often joins several observations (천명·호산구·관절통): the model names, for each matched
# criterion, the words of the finding it asks about, and the tag is written right after those words; a tag after the
# citation marks belongs to the whole clause (the user's decision, 2026-11-27).
# A supporting finding that is not criterion evidence is asked once more (twice, a third time on a difference) whether
# some of it is not support at all: a point against the diagnosis, or a plan with no result yet. What two answers
# agree on is shown — a plan is tagged 계획; a point against moves to the 반대 line of a top-three block, and is tagged
# 반대 근거 where it cannot move (inside a clause, in a 4~10위 line) (the user's decisions, 2026-11-27).

ROOT = recite.ROOT
OUT = recite.OUT / "criteria"
BACKEND = "qwen"
# "exclusion" criteria state that another cause or condition is ruled out; shown as 다른 원인 배제, not 배제 조건, which
# reads as a condition that excludes the diagnosis itself (the user's instruction, 2026-11-27)
CATEGORY = {"precondition": "전제 조건", "necessary": "필수 조건", "sufficient": "충분 조건", "specific": "특이적 소견",
            "nonspecific": "비특이적 소견", "exclusion": "다른 원인 배제"}
ORDER = ("sufficient", "specific", "necessary", "precondition", "exclusion", "nonspecific")
STATE = {"supported": "충족", "refuted": "미충족", "not_done": "미시행", "not_in_record": "기록에 없음",
         "split": "두 번의 답이 갈림", "not_applicable": "해당 없음", "quote_not_in_record": "인용문이 원문과 다름",
         "refutation_withdrawn": "미충족 판정 철회", "refutation_unchecked": "미충족 판정 미확인"}
# How a finding is shown that speaks to a criterion the judgement did not settle the same way: "tag" keeps it in its
# line with AT_ODDS_TAG (the user's decision, 2026-11-24); "plain" would keep it without the tag, "drop" leave it out.
AT_ODDS = "tag"
AT_ODDS_TAG = "해당 기준은 판정 보류"
AT_ODDS_SETTLED = {"supported": "해당 기준은 충족 판정", "refuted": "해당 기준은 미충족 판정"}
NOT_MET = "미충족"
PHRASE_TRIES = 3
ROLE_TAG = {"plan": "계획", "against": "반대 근거"}
DIRECTION_PART = 6  # criteria asked about in one direction request; 21 at once ran into the token limit three times
_FOR_TAIL = re.compile(r"(유지|남음|높임)\s*[.)]?\s*$")

LINK_RULES = """You match one finding of a clinical note to the diagnostic criteria of the diagnosis it is listed under. The note
is written in Korean note form; the criteria are published criteria of that diagnosis, each with its category.
A criterion speaks to the finding when what it asks about is the same observation as the finding: the same test
result, sign, symptom, history item, exposure or course. A criterion about a different observation does not count,
even when both concern the same organ or the same diagnosis.
For each criterion that speaks to the finding give its number and the relation: "meets" when the finding as written
satisfies what the criterion requires, "partly" when it is the same observation but does not show all that the
criterion requires, "contradicts" when it shows the opposite of what the criterion requires.
Give every criterion that asks about this same observation — the list may hold one criterion twice or in two
wordings — and none when no criterion asks about it; most findings match none or one. A finding often lists several
observations in one clause, joined by ·, /, + or 와/과: for each criterion give as `part` the words of the finding that
are the one observation this criterion asks about, copied exactly as they stand in the finding, and the whole
finding when it is a single observation. Use what you know of medicine only to read the words; do not judge whether
the diagnosis is right. Output the JSON only."""

PHRASE_RULES = """Write one item of a line of a Korean clinical note. You are given a diagnostic criterion and the sentences of the
patient's record that were judged to {verb} it. Write, as one short noun phrase like the items of the line shown,
what those sentences show about the patient for this criterion — the one observation the criterion asks about, not
everything the sentences contain. Keep tests, findings, drugs and values in the record's own words and language, as
the sentences write them, and join them with Korean where the line shown does; give a laboratory test by its short
name and value rather than copying the whole row. When the criterion asks about a ratio or a combination of values,
give each value it needs. When the sentences name several drugs, exposures or events, write them as separate entries
divided by commas, not joined by · in one entry: each entry is that one drug, exposure or event with its own start
time or date and its dose or value as the record lists them. After the criterion's sentences you may be given other
sentences of the same record (notes and medication lists): use them only to find, for a drug, exposure or event that
the criterion's sentences name, its own name, start time and dose as the record lists it, and take nothing else from
them. Do not translate: what the record writes in English stays in English.
Do not calculate or combine values into a new one, state nothing
the sentences do not state, and use no judging word, no diagnosis name and no label such as 근거: at the start.
Output the JSON only."""


ROLE_RULES = """A clinical note lists one finding as support for a diagnosis. You are given the diagnosis, the line of the note, the
finding and the record sentences it rests on. A finding may join several observations in one clause (·, /, +, 와/과).
Name only the observations that are not support, each with `part` — its words copied exactly from the finding, or the
whole finding when all of it is meant — and its role:
"against": taken by itself the observation makes this diagnosis less likely, for example because it states that a
cause, trigger, exposure or feature the diagnosis depends on is absent.
"plan": the record sentences only state that a test, an investigation or a review was ordered, planned or begun,
with no result yet; it is not yet a finding about the patient. A treatment that was given, added or changed is not
a plan: it is part of the patient's course.
An observation that speaks for the diagnosis, however weakly or unspecifically, is support and is left out. Most
findings are support throughout: then the list is empty. Do not judge whether the diagnosis is right. Output the
JSON only."""

DIRECTION_RULES = """You are given the diagnostic criteria collected for one diagnosis, numbered, each with its category. Some come
from scoring tables or graded definitions, so the list can hold rows that add nothing to the diagnosis or that count
against it. No patient is given. For each row named at the end, say what it means for the diagnosis when that row is
true of a patient:
"for": the row being true speaks for the diagnosis — a feature of the disease is present, a condition the diagnosis
requires holds, a risk factor the criteria count is present, or another cause of the same picture is ruled out.
"against": the row being true speaks against the diagnosis — it states that a feature of the disease is absent, or
it is a row that lowers the score.
"neither": the row being true adds nothing either way — the band of a graded item that gives no points (the normal
or least abnormal range, below the first cut-off that counts), or a row that names a measurement without a cut-off.
Read each row together with the other rows of the same item: the bands of one measurement belong together, and only
the bands in the range the disease is known for speak for it. Output the JSON only."""


class Hit(BaseModel):
    n: int = Field(description="number of the criterion")
    relation: Literal["meets", "partly", "contradicts"]
    part: str = Field(description="the words of the finding this criterion asks about, copied exactly from the finding")


class Link(BaseModel):
    criteria: list[Hit] = Field(description="every criterion that speaks to the finding; empty when none")


class Phrase(BaseModel):
    phrase: str


class Role(BaseModel):
    part: str = Field(description="the words of the finding, copied exactly from it")
    role: Literal["against", "plan"]


class Roles(BaseModel):
    not_support: list[Role] = Field(description="the observations of the finding that are not support; empty when all are")


class Direction(BaseModel):
    n: int = Field(description="number of the criterion")
    speaks: Literal["for", "against", "neither"]


class Directions(BaseModel):
    rows: list[Direction] = Field(description="one entry for each row asked about")


def squeeze(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def locate(quote: str, doc: str | None, by_doc: dict[str, list[dict]]) -> list[dict]:
    """The record sentences a quoted piece of evidence lies in: each line of the quote, looked for in its document
    first and in the whole record when it is not there."""
    found = []
    for piece in (squeeze(p) for p in quote.splitlines()):
        if len(piece) < 4:
            continue
        pools = ([by_doc[doc]] if doc in by_doc else []) + [[s for d in by_doc.values() for s in d]]
        for pool in pools:
            hit = [s for s in pool if piece in squeeze(s["raw"]) or piece in squeeze(s["text"])]
            if hit:
                found.append(hit[0])
                break
    return list({s["key"]: s for s in found}.values())


def one_line_sides(findings: list[str]) -> list[str]:
    """In a 4~10위 line the reasons a diagnosis is kept come first and the reasons it stands low follow: the findings
    up to the first that ends in 유지 (the first finding when none does) are support, the rest are points against."""
    first = next((i for i, f in enumerate(findings) if _FOR_TAIL.search(f)), 0)
    return ["근거" if i <= first else "반대" for i in range(len(findings))]


def note_diagnoses(inp: dict, lines: list[dict], ranking: list[dict]) -> list[dict]:
    """The diagnoses a note ranks, each with the candidates behind it (a ranked item may group several) and where
    it stands in the note: a block of its own for the top three, one line under 4~10위 for the rest. A 4~10위 line is
    paired with the reasoning's entry of the same name, else of the same position when both have as many, else — the
    write pass sometimes lists a diagnosis the reasoning did not rank — with the input candidate of that name."""
    cand = {c["id"]: c for c in inp["candidates"] + inp["declined"]}
    grouped = lambda e: [cand[i] for i in [e["candidate_id"], *(e.get("grouped_ids") or [])] if i in cand]  # noqa: E731
    out = []
    for entry in ranking[:3]:
        head = next(l["block"] for l in lines if l["block"].startswith(f'{entry["rank"]}순위'))
        out.append({"rank": entry["rank"], "head": head, "name": head.split(" ", 1)[1], "one_line": False, "cands": grouped(entry),
                    "lines": [i for i, l in enumerate(lines) if l["block"] == head and l["raw"].startswith("- ")]})
    lower = [i for i, l in enumerate(lines) if l["block"].startswith("4~10") and l["cited"]]
    rest = ranking[3:]
    for k, li in enumerate(lower):
        label = lines[li]["label"] or ""
        name = re.sub(r"^\d+\s+", "", label)
        entry = next((e for e in rest if e["name"].lower() == name.lower()), None) or (rest[k] if len(rest) == len(lower) else None)
        if entry:
            cands = grouped(entry)
        else:
            same = [c for c in cand.values() if c["name"].lower() == name.lower()] or [c for c in cand.values() if name.lower() in c["name"].lower()]
            cands = same[:1]
        out.append({"rank": entry["rank"] if entry else 4 + k, "head": label, "name": name, "one_line": True, "cands": cands, "lines": [li]})
    return out


def judged_rows(pid: str) -> dict[str, list[dict]]:
    """Candidate name (lower case) -> its judged criteria, from output/judgement/<PID>.json (judge.py: the rows of the
    Module 3 evidence package's record_judge)."""
    out = defaultdict(list)
    for c in json.loads((recite.OUT / "judgement" / f"{pid}.json").read_text(encoding="utf-8")):
        for r in c["rows"]:
            out[c["name"].lower()].append({"candidate": c["name"], "category": r["category"], "criterion": r["criterion"],
                                           "judged": r["detail"], "evidence": r["evidence"], "test": r["missing_test"]})
    return out


def load(pid: str) -> dict:
    inp = json.loads((recite.INPUTS / f"{pid}_input.json").read_text(encoding="utf-8"))
    by_doc, doc_label = recite.record_sentences(inp)
    lines, _ = recite.read_note(recite.V2 / recite.RUNS[pid] / "08_narrative_run1.md")
    cited = json.loads((recite.OUT / BACKEND / pid / "recited.json").read_text(encoding="utf-8"))["findings"]
    ranking = json.loads((recite.V2 / recite.RUNS[pid] / "02_reason_run1.json").read_text(encoding="utf-8"))["reasoning"]["ranking"]
    judged = judged_rows(pid)
    blocks = []
    for d in note_diagnoses(inp, lines, ranking):
        rows = []
        for row in (r for c in d["cands"] for r in judged.get(c["name"].lower(), [])):
            sentences = [s for e in row["evidence"] for s in locate(e["quote"], e.get("doc_id"), by_doc)]
            rows.append({"n": len(rows) + 1, "of": row["candidate"], "category": row["category"], "criterion": row["criterion"],
                         "judged": row["judged"], "test": row["test"],
                         "sentences": list({s["key"]: s for s in sentences}.values()), "quotes": len(row["evidence"])})
        blocks.append({**{k: d[k] for k in ("rank", "head", "name", "one_line", "lines")}, "names": [c["name"] for c in d["cands"]], "rows": rows})
    return {"pid": pid, "lines": lines, "cited": {(f["line"], f["index"]): f for f in cited}, "blocks": blocks,
            "by_doc": by_doc, "doc_label": doc_label}


def link_prompt(block: dict, line: dict, finding: dict) -> str:
    sentences = "\n".join(f'- {s["label"]}, "{s["text"]}"' for s in finding["sentences"]) or "- (none attached)"
    criteria = "\n".join(f'[{r["n"]}] ({r["category"]}) {r["criterion"]}' for r in block["rows"])
    role = "as support for the diagnosis" if finding["side"] == "근거" else "as a point against the diagnosis"
    return (f'{LINK_RULES}\n\nDiagnosis: {block["name"]}\nLine of the note: {line["plain"]}\nFinding (given {role}): {finding["finding"]}\n'
            f'Record sentences the finding rests on:\n{sentences}\n\nCriteria of the diagnosis:\n{criteria}')


def vote_link(calls: recite.Calls, prompt: str, tag: str, rows: int, finding: str) -> dict:
    """Two answers, asked together, and a third when their criteria differ: a criterion stands when two answers
    named it. Its part is the wording most answers gave, kept only when it is a piece of the finding ("" = the whole)."""
    with ThreadPoolExecutor(max_workers=2) as pair:
        answers = list(pair.map(lambda run: calls.get(prompt, run, tag), (1, 2)))
    read = lambda a: [(h["n"], h["relation"], (h.get("part") or "").strip().rstrip(".")) for h in a["answer"]["criteria"] if 1 <= h["n"] <= rows]  # noqa: E731
    picks = [read(a) for a in answers if "answer" in a]
    same = len(picks) == 2 and {n for n, _, _ in picks[0]} == {n for n, _, _ in picks[1]}
    if not same:
        third = calls.get(prompt, 3, tag)
        if "answer" in third:
            picks.append(read(third))
    chosen = Counter(n for p in picks for n in {n for n, _, _ in p})
    hits = []
    for n in (n for n, c in chosen.items() if c >= 2):
        relation = Counter("contradicts" if r == "contradicts" else "meets" for p in picks for m, r, _ in p if m == n).most_common(1)[0][0]
        parts = Counter(part for p in picks for m, _, part in p if m == n and part and part != finding and part in finding)
        hits.append({"n": n, "relation": relation, "part": parts.most_common(1)[0][0] if parts else ""})
    return {"hits": sorted(hits, key=lambda h: h["n"]), "first_two_same": same, "answers": len(picks)}


def direction_prompt(name: str, rows: list[dict], wanted: list[int]) -> str:
    criteria = "\n".join(f'[{r["n"]}] ({r["category"]}) {r["criterion"]}' for r in rows)
    return f'{DIRECTION_RULES}\n\nDiagnosis: {name}\nCriteria:\n{criteria}\n\nRows to answer: {", ".join(map(str, wanted))}'


def vote_direction(calls: recite.Calls, prompt: str, tag: str, wanted: list[int]) -> dict[int, str]:
    """Two answers, asked together, and a third when they differ on a row: a row's direction stands when two answers
    gave it, and is "" (not used as evidence) otherwise."""
    with ThreadPoolExecutor(max_workers=2) as pair:
        answers = list(pair.map(lambda run: calls.get(prompt, run, tag), (1, 2)))
    said = [{d["n"]: d["speaks"] for d in a["answer"]["rows"]} for a in answers if "answer" in a]
    if len(said) < 2 or any(said[0].get(n) != said[1].get(n) for n in wanted):
        third = calls.get(prompt, 3, tag)
        if "answer" in third:
            said.append({d["n"]: d["speaks"] for d in third["answer"]["rows"]})
    out = {}
    for n in wanted:
        top = Counter(s[n] for s in said if n in s).most_common(1)
        out[n] = top[0][0] if top and top[0][1] >= 2 else ""
    return out


def role_prompt(block: dict, line: dict, finding: dict) -> str:
    sentences = "\n".join(f'- {s["label"]}, "{s["text"]}"' for s in finding["sentences"]) or "- (none attached)"
    return (f'{ROLE_RULES}\n\nDiagnosis: {block["name"]}\nLine of the note: {line["plain"]}\nFinding (given as support): {finding["finding"]}\n'
            f'Record sentences the finding rests on:\n{sentences}')


def vote_role(calls: recite.Calls, prompt: str, tag: str, finding: str) -> list[dict]:
    """Two answers, asked together, and a third when they differ: a part and its role stand when two answers gave
    them in the same words. A part of "" is the whole finding."""
    def read(answer: dict) -> set[tuple[str, str]]:
        parts = ((r["part"].strip().rstrip("."), r["role"]) for r in answer["not_support"])
        return {("" if part == finding else part, role) for part, role in parts if part and part in finding}

    with ThreadPoolExecutor(max_workers=2) as pair:
        answers = list(pair.map(lambda run: calls.get(prompt, run, tag), (1, 2)))
    said = [read(a["answer"]) for a in answers if "answer" in a]
    if len(said) < 2 or said[0] != said[1]:
        third = calls.get(prompt, 3, tag)
        if "answer" in third:
            said.append(read(third["answer"]))
    count = Counter(x for s in said for x in s)
    return [{"part": part, "role": role} for (part, role), c in count.items() if c >= 2]


def place(block: dict, f: dict) -> None:
    """Where a matched finding stands, and which of its words carry which tag. On the support side only a criterion
    that speaks for the diagnosis when met counts: words that meet one judged met are criterion evidence ("agree"),
    words that meet one not judged met are at odds with the judgement, words that contradict one judged refuted are
    opposed to it. On the other side words that contradict a criterion judged refuted agree with the judgement, and
    words that contradict one judged otherwise are at odds. A part of "" is the whole finding."""
    row = lambda n: block["rows"][n - 1]  # noqa: E731
    found = defaultdict(lambda: defaultdict(list))  # part -> kind -> criteria
    for h in f["hits"]:
        r = row(h["n"])
        if f["side"] == "근거":
            if r.get("speaks") != "for":
                continue
            if h["relation"] == "meets":
                kind = "agree" if r["judged"] == "supported" else "at_odds"
            elif r["judged"] == "refuted":
                kind = "opposed"
            else:
                continue
        elif h["relation"] == "contradicts":  # matches in the direction the finding is given
            kind = "agree" if r["judged"] == "refuted" else "at_odds"
        else:
            continue
        found[h.get("part") or ""][kind].append(h["n"])
    f["parts"] = []
    for part, kinds in found.items():  # one tag per part: agreement before opposition before an open judgement
        kind = next(k for k in ("agree", "opposed", "at_odds") if kinds[k])
        f["parts"].append({"part": part, "kind": kind, "rows": kinds[kind]})
    of = lambda kind: [n for p in f["parts"] if p["kind"] == kind for n in p["rows"]]  # noqa: E731
    f["opposed"] = of("opposed")
    f["group"] = "criterion" if of("agree") else ("at_odds" if of("at_odds") else "outside")
    f["rows"] = of("agree") or of("at_odds")
    f["row"] = f["rows"][0] if f["rows"] else None


def misfit(phrase: str, sentences: list[dict], doc_label: dict[str, str]) -> str:
    """Why a written phrase cannot stand on its sentences — a value or a Latin term they do not hold — or ""."""
    held = set().union(*(s["nums"] for s in sentences))
    text = " ".join(s["low"] + " " + doc_label[s["doc"]].lower() for s in sentences)
    values = [n for n in recite.numbers(phrase) if n not in held]
    words = [t for t in recite.terms(phrase) if len(t) >= 4 and t not in text]
    return "; ".join(x for x in (f"values {values}" if values else "", f"terms {sorted(words)}" if words else "") if x)


def run(pid: str) -> dict:
    data = load(pid)
    out_dir = OUT / pid
    out_dir.mkdir(parents=True, exist_ok=True)
    links = recite.Calls(out_dir / "calls_link.jsonl", BACKEND, Link)
    phrases = recite.Calls(out_dir / "calls_phrase.jsonl", BACKEND, Phrase)
    checks = recite.Calls(out_dir / "calls_check.jsonl", BACKEND, recite.Pick)
    directions = recite.Calls(out_dir / "calls_direction.jsonl", BACKEND, Directions)
    roles = recite.Calls(out_dir / "calls_role.jsonl", BACKEND, Roles)

    jobs = []  # (block, line, finding) for each fact finding given for or against a diagnosis that has criteria
    for block in data["blocks"]:
        block["findings"] = []
        for li in block["lines"]:
            line = data["lines"][li]
            if not line["cited"] or not (block["one_line"] or line["label"] in ("근거", "반대")):
                continue
            sides = one_line_sides(line["findings"]) if block["one_line"] else [line["label"]] * len(line["findings"])
            for fi, side in enumerate(sides):
                f = dict(data["cited"][(li, fi)], side=side, hits=[], group="outside", rows=[], row=None, opposed=[], parts=[], not_support=[])
                block["findings"].append(f)
                if f["kind"] == "fact" and block["rows"]:
                    jobs.append((block, line, f))

    def ask(job: tuple) -> None:
        block, line, f = job
        v = vote_link(links, link_prompt(block, line, f), f'{pid} r{block["rank"]} L{f["line"]}.{f["index"]}', len(block["rows"]),
                      f["finding"].rstrip("."))
        f.update(hits=v["hits"], first_two_same=v["first_two_same"])

    print(f'{pid}: {len(jobs)} findings to match in {sum(bool(b["rows"]) for b in data["blocks"])} diagnoses with criteria', flush=True)
    with ThreadPoolExecutor(max_workers=recite.WORKERS[BACKEND]) as pool:
        list(pool.map(ask, jobs))

    # what a criterion means for its diagnosis when met, for the rows that can carry support: those a supporting
    # finding matched and, in a top-three block, those judged met; asked per candidate with all its criteria in view
    asks = []
    for block in data["blocks"]:
        wanted = {h["n"] for f in block["findings"] if f["side"] == "근거" for h in f["hits"]}
        if not block["one_line"]:
            wanted |= {r["n"] for r in block["rows"] if r["judged"] == "supported"}
        for name in dict.fromkeys(r["of"] for r in block["rows"]):
            mine = [r for r in block["rows"] if r["of"] == name]
            ns = sorted(wanted & {r["n"] for r in mine})
            asks += [(block, name, mine, ns[i:i + DIRECTION_PART]) for i in range(0, len(ns), DIRECTION_PART)]

    def direct(job: tuple) -> None:
        block, name, mine, ns = job
        got = vote_direction(directions, direction_prompt(name, mine, ns), f'{pid} r{block["rank"]} {name[:40]}', ns)
        for r in mine:
            if r["n"] in got:
                r["speaks"] = got[r["n"]]
        print(f'  {pid} r{block["rank"]} {name[:40]}: {dict(Counter(v or "no agreement" for v in got.values()))}', flush=True)

    with ThreadPoolExecutor(max_workers=recite.WORKERS[BACKEND]) as pool:
        list(pool.map(direct, asks))
    for block, _, f in jobs:
        place(block, f)
        print(f'  {pid} r{block["rank"]} {f["side"]} {f["group"]} {[(h["n"], h["relation"]) for h in f["hits"]]}: {f["finding"][:50]}', flush=True)

    # supporting findings that are not criterion evidence: is some of it a point against, or a plan without a result
    claims = [(block, f) for block in data["blocks"] for f in block["findings"]
              if f["side"] == "근거" and f["kind"] == "fact" and f["group"] != "criterion"]

    def weigh(job: tuple) -> None:
        block, f = job
        f["not_support"] = vote_role(roles, role_prompt(block, data["lines"][f["line"]], f),
                                     f'{pid} r{block["rank"]} L{f["line"]}.{f["index"]}', f["finding"].rstrip("."))
        if f["not_support"]:
            print(f'  {pid} r{block["rank"]} not support {f["not_support"]}: {f["finding"][:50]}', flush=True)

    with ThreadPoolExecutor(max_workers=recite.WORKERS[BACKEND]) as pool:
        list(pool.map(weigh, claims))

    # top three: criteria judged met that no finding speaks to get a phrase from the sentences the line does not show yet
    todo = []
    for block in (b for b in data["blocks"] if not b["one_line"]):
        spoken = {h["n"] for f in block["findings"] for h in f["hits"]}  # a criterion any finding speaks to, either way
        style = next((data["lines"][li]["plain"] for li in block["lines"] if data["lines"][li].get("label") == "근거"), "")
        shown = {s["key"] for f in block["findings"] if f["side"] == "근거" and f["group"] == "criterion" for s in f["sentences"]}
        for row in sorted(block["rows"], key=lambda r: ORDER.index(r["category"])):
            fresh = [s for s in row["sentences"] if s["key"] not in shown]
            if row["judged"] == "supported" and row.get("speaks") == "for" and row["n"] not in spoken and fresh:
                todo.append((block, row, style, fresh))
                shown |= {s["key"] for s in fresh}

    def write(job: tuple) -> None:
        block, row, style, _ = job
        quoted = row["sentences"]  # all the criterion's sentences, shown before or not: a ratio needs each of its values
        has, docs = {s["key"] for s in quoted}, {s["doc"] for s in quoted}
        # the rest of the notes those sentences stand in, and the medication lists: where a drug's own entry is
        other = [s for doc, sentences in data["by_doc"].items() for s in sentences
                 if s["key"] not in has and ((doc in docs and not s["csv"]) or "medication" in data["doc_label"][doc])]
        given = quoted + other
        listing = "\n".join(f'- {s["text"]}' for s in quoted)
        more = "\n".join(f'- {s["text"]}' for s in other)
        prompt = (PHRASE_RULES.format(verb="meet")
                  + f'\n\nLine that shows the style: {style}\nCriterion ({row["category"]}): {row["criterion"]}\nRecord sentences:\n{listing}'
                  + (f'\nOther sentences of the same record:\n{more}' if other else ""))
        line = {"block": block["head"], "label": "근거", "hypothesis": block["name"]}
        row.update(phrase="", phrase_ok=False, phrase_sentences=quoted, phrase_tries=[])
        for attempt in range(1, PHRASE_TRIES + 1):
            reply = phrases.get(prompt, attempt, f'{pid} r{block["rank"]} c{row["n"]}')
            if "answer" not in reply:
                continue
            phrase = re.sub(r"^\s*(근거|반대)\s*:\s*", "", reply["answer"]["phrase"]).strip()
            why = misfit(phrase, given, data["doc_label"])
            ok, chosen = False, quoted
            if phrase and not why:
                v = recite.vote(checks, recite.build_prompt({**line, "plain": phrase}, phrase, given, data["doc_label"]), given,
                                f'{pid} r{block["rank"]} c{row["n"]} check {attempt}')
                ok = v["kind"] == "fact" and bool(v["sentences"]) and not v["missing"]
                chosen = v["sentences"] or quoted
                why = "" if ok else "sentence check"
            row["phrase_tries"].append({"phrase": phrase, "rejected": why})
            row.update(phrase=phrase, phrase_ok=ok, phrase_sentences=chosen)
            if ok:
                break
        print(f'  {pid} r{block["rank"]} criterion {row["n"]} ({row["judged"]}) phrase {"ok" if row["phrase_ok"] else "CHECK"} '
              f'after {len(row["phrase_tries"])}: {row["phrase"][:60]}', flush=True)

    with ThreadPoolExecutor(max_workers=recite.WORKERS[BACKEND]) as pool:
        list(pool.map(write, todo))

    render(data, out_dir)
    stats = []
    for block in data["blocks"]:
        facts = [f for f in block["findings"] if f["kind"] == "fact"]
        g = Counter(f["group"] for f in facts)
        state = Counter(r["judged"] for r in block["rows"])
        stats.append({"pid": pid, "rank": block["rank"], "diagnosis": block["name"], "one_line": block["one_line"],
                      "criteria": len(block["rows"]), "met": state["supported"], "refuted": state["refuted"], "note_facts": len(facts),
                      "criterion": g["criterion"], "at_odds": g["at_odds"], "outside": g["outside"],
                      "phrases": sum(bool(r.get("phrase")) for r in block["rows"]),
                      "phrases_unchecked": sum(bool(r.get("phrase")) and not r.get("phrase_ok") for r in block["rows"])})
    detail = [{"rank": b["rank"], "head": b["head"], "name": b["name"], "names": b["names"], "one_line": b["one_line"],
               "rows": [{**{k: v for k, v in r.items() if k not in ("sentences", "phrase_sentences")},
                         "sentences": [s["key"] for s in r["sentences"]]} for r in b["rows"]],
               "findings": [{k: f.get(k) for k in ("line", "index", "side", "finding", "kind", "group", "row", "rows", "opposed", "parts", "not_support", "hits",
                                                 "first_two_same")}
                            for f in b["findings"]]} for b in data["blocks"]]
    (out_dir / "link.json").write_text(json.dumps({"stats": stats, "blocks": detail}, ensure_ascii=False, indent=1), encoding="utf-8")
    for s in stats:
        print(json.dumps(s, ensure_ascii=False), flush=True)
    return {"stats": stats}


def render(data: dict, out_dir: Path) -> None:
    """note_A.md and note_B.md, footnotes numbered per note. A top-three block: 근거(기준), 근거(기준 밖), 반대, 검사,
    판단. A 4~10위 diagnosis: its one line, a finding that is criterion evidence followed by the criterion's category.
    tags.json holds, for each written line of note_B.md, its bracketed criterion tags in order, each with the criteria
    behind it (text, category, judgement, grouped candidate), so a page can show which criterion a tag means."""
    for version in ("A", "B"):
        numbers, notes, text = {}, [], []
        tags, side, head = [], [], ""  # the tags of the line being built; every written line with its tags; its block

        def marks(sentences: list[dict]) -> str:
            out = ""
            for s in sentences:
                if s["key"] not in numbers:
                    numbers[s["key"]] = len(numbers) + 1
                    notes.append(f'- [{numbers[s["key"]]}] {data["doc_label"][s["doc"]]}, "{s["text"]}"')
                out += f'[{numbers[s["key"]]}]'
            return out

        def plain(f: dict) -> str:
            open_fact = f["kind"] == "fact" and not f["sentences"]
            return f["finding"].rstrip(".") + marks(f["sentences"]) + (" (확인 필요)" if open_fact else "")

        def put(line: str) -> None:
            text.append(line)
            side.append({"head": head, "line": line, "tags": tags.copy()})
            tags.clear()

        lower_head = False
        for block in data["blocks"]:
            rows = {r["n"]: r for r in block["rows"]}
            own = block["names"][0].lower() if block["names"] else ""

            def other_name(ns: list[int]) -> str:
                """The grouped candidate whose criteria these are, when none of them belongs to the diagnosis's own candidate."""
                return "" if any(rows[n]["of"].lower() == own for n in ns) else ", ".join(dict.fromkeys(rows[n]["of"] for n in ns))

            def cats(ns: list[int]) -> str:
                """The categories of the criteria behind an item; when all of them belong to a grouped candidate of
                another name, that name comes first."""
                name = other_name(ns)
                return (f"{name} 기준: " if name else "") + ", ".join(CATEGORY[c] for c in ORDER if any(rows[n]["category"] == c for n in ns))

            def criteria_of(ns: list[int]) -> list[dict]:
                return [{"criterion": rows[n]["criterion"], "category": CATEGORY[rows[n]["category"]],
                         "judged": STATE.get(rows[n]["judged"], rows[n]["judged"]), "of": "" if rows[n]["of"].lower() == own else rows[n]["of"]}
                        for n in ns]

            def tagged(shown: str, tag: str, ns: list[int]) -> str:
                tags.append({"tag": f"({tag})", "criteria": criteria_of(ns)})
                return f"{shown} ({tag})"

            def label(f: dict, part: dict) -> str:
                """The tag of some words of a finding: the criterion's category when they agree with its judgement
                (with 미충족 on the side against, and when they contradict a refuted criterion), else how the
                criterion was judged."""
                if part["kind"] == "at_odds":
                    tag = AT_ODDS_SETTLED.get(rows[part["rows"][0]]["judged"], AT_ODDS_TAG)
                    return tag.replace("해당 기준", f"{name} 기준") if (name := other_name(part["rows"][:1])) else tag
                return cats(part["rows"]) + ("" if part["kind"] == "agree" and f["side"] == "근거" else " " + NOT_MET)

            def shown(f: dict, moved: bool = False) -> str:
                """A finding with its tags: a tag of some of its words right after them, a tag of the whole finding
                after its citation marks. Words that end at the same place under the same kind of tag share one tag.
                Method A shows only the tags of criterion evidence. A finding moved to the 반대 line does not repeat
                that it is a point against."""
                body = f["finding"].rstrip(".")
                keep = [p for p in f["parts"] if p["kind"] == "agree" or (version == "B" and (p["kind"] != "at_odds" or AT_ODDS == "tag"))]
                roles = [r for r in f["not_support"] if version == "B" and not (moved and r["role"] == "against" and not r["part"])]
                spans = defaultdict(list)  # (where the words end in the finding, None for the whole finding; kind of tag) -> criteria
                for p in keep:
                    spans[(body.find(p["part"]) + len(p["part"]) if p["part"] else None, p["kind"])] += p["rows"]
                tag_of = lambda kind, ns: label(f, {"kind": kind, "rows": list(dict.fromkeys(ns))})  # noqa: E731
                whole = {tag_of(kind, ns): ns for (at, kind), ns in spans.items() if at is None}  # tag of the whole finding -> criteria
                inside = []
                for (at, kind), ns in spans.items():
                    if at is None:
                        continue
                    if at == len(body) and tag_of(kind, ns) in whole:  # the clause's last words under the clause's own tag: one tag
                        whole[tag_of(kind, ns)] = whole[tag_of(kind, ns)] + ns
                    else:
                        inside.append((at, tag_of(kind, ns), criteria_of(list(dict.fromkeys(ns)))))
                inside += [(body.find(r["part"]) + len(r["part"]), ROLE_TAG[r["role"]], None) for r in roles if r["part"]]
                offset = 0
                for at, tag, criteria in sorted(inside, key=lambda x: x[0]):  # left to right, the order tags.json keeps
                    if criteria is not None:
                        tags.append({"tag": f"({tag})", "criteria": criteria})
                    body, offset = f"{body[:at + offset]} ({tag}){body[at + offset:]}", offset + len(tag) + 3
                body += marks(f["sentences"]) + (" (확인 필요)" if f["kind"] == "fact" and not f["sentences"] else "")
                for tag, ns in whole.items():
                    body = tagged(body, tag, list(dict.fromkeys(ns)))
                return body + "".join(f' ({ROLE_TAG[r["role"]]})' for r in roles if not r["part"])

            turned = lambda f: version == "B" and any(r["role"] == "against" and not r["part"] for r in f["not_support"])  # noqa: E731
            listed = lambda f: version == "B" or f["group"] == "criterion"  # noqa: E731
            if block["one_line"]:
                if not lower_head:
                    text += ["", "4~10위"]
                    lower_head, head = True, "4~10위"
                items = [shown(f) for f in block["findings"] if listed(f) and not (f["group"] == "at_odds" and AT_ODDS == "drop")]
                name = block["head"] + ("" if block["rows"] else " (기준 판정 없음)")
                put(f"- {name}: " + (", ".join(items) if items else "근거(기준) 없음"))
                continue
            text += ["", block["head"]]
            head = block["head"]
            if not block["rows"]:
                put("- (이 진단은 문헌 기준을 찾지 못해 기준 판정이 없음)")
            # 근거(기준): findings that meet a criterion judged met, then judged criteria the note had not mentioned
            met = []
            for cat in ORDER:
                met += [shown(f) for f in block["findings"]
                        if f["side"] == "근거" and f["group"] == "criterion" and rows[f["row"]]["category"] == cat]
                met += [tagged(r["phrase"].rstrip(".") + marks(r["phrase_sentences"]), cats([r["n"]]) + ("" if r["phrase_ok"] else ", 확인 필요"), [r["n"]])
                        for r in block["rows"] if r["judged"] == "supported" and r["category"] == cat and r.get("phrase")]
            if block["rows"]:
                put("- 근거(기준): " + (", ".join(met) if met else "없음"))
            rest = [shown(f) for f in block["findings"] if version == "B" and f["side"] == "근거" and f["group"] != "criterion"
                    and not turned(f) and not (f["group"] == "at_odds" and AT_ODDS == "drop")]
            if rest:
                put("- 근거(기준 밖): " + ", ".join(rest))
            # 반대: one line, in the note's order; a point that contradicts a refuted criterion says the criterion is not met
            against = [shown(f) for f in block["findings"] if f["side"] == "반대" and listed(f) and not (f["group"] == "at_odds" and AT_ODDS == "drop")]
            against += [shown(f, moved=True) for f in block["findings"] if f["side"] == "근거" and f["group"] != "criterion" and turned(f)]
            if against:
                put("- 반대: " + ", ".join(against))
            for li in (li for li in block["lines"] if data["lines"][li]["raw"].startswith(("- 검사:", "- 판단:"))):
                line = data["lines"][li]
                if not line["cited"]:
                    put(line["raw"])
                    continue
                parts = []
                for fi in range(len(line["findings"])):
                    f = data["cited"][(li, fi)]
                    parts.append(plain(f) + (f' (확인 필요: {f["missing"]})' if f["missing"] else ""))
                put(f'- {line["label"]}: ' + ", ".join(parts))
        title = {"A": "방법 A: 기준에 연결된 근거만", "B": "방법 B: 기준 근거와 기준 밖 소견을 구분해 함께"}[version]
        body = [f'# {data["pid"]} 순위별 근거 ({title})', "",
                "소견 뒤 괄호의 범주(필수 조건 등)는 그 소견이 기준에 연결된 근거라는 표시다. 4~10위 줄에서 괄호가 없는 소견은 기준 밖이다.",
                "괄호에 미충족이 있으면 그 소견 때문에 해당 기준이 충족되지 않는다는 뜻이다. 범주 앞에 다른 진단명이 있으면 함께 묶인 그 후보의 기준이다.",
                "여러 소견이 한 구절에 묶여 있으면 괄호는 바로 앞의 말에만 해당하고, 인용 번호 뒤의 괄호는 구절 전체에 해당한다.",
                "(계획)은 기록에 계획이나 시작만 있고 결과가 없다는 표시다. 서술이 근거로 적었으나 반대 근거로 확인된 소견은 반대 줄로 옮겼고, 옮길 수 없는 자리에서는 (반대 근거)로 표시했다.",
                "검사, 판단 줄의 글은 v2.9 서술 그대로이고 기전 줄은 뺐다.", *text, "",
                '각주 (기록 일자, 서식명, "소견이 적힌 문장")', *notes, ""]
        (out_dir / f"note_{version}.md").write_text("\n".join(body), encoding="utf-8")
        if version == "B":
            (out_dir / "tags.json").write_text(json.dumps(side, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Match the note's findings to judged criteria and write the two versions")
    parser.add_argument("patients", nargs="+")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=len(args.patients)) as pool:  # side by side: llm.py bounds the requests in flight
        list(pool.map(run, args.patients))


if __name__ == "__main__":
    main()
