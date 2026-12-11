from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from modules.narrative_link import recite

from .chunks import CHUNK_CHARS

# Input: what narrative_link.recite.vote takes — the question for one finding and the numbered candidate sentences of
# the record it was built from. Output: the same answer (kind of finding, the record sentences that state it, the
# count of runs and their errors). Algorithm: narrative_link asks a finding against every sentence of the record when
# the documents its line cited hold no sentence for it; on a long record that question does not fit one request.
# install() wraps recite.build_prompt so that a question remembers what it was built from, and recite.vote so that a
# question longer than one part is asked once per part of at most CHUNK_CHARS characters of sentences, each part
# voted exactly as the original does. The kind is the one most parts gave ("fact" when a part found a sentence), and
# the sentences are those of the parts that gave that kind. When several parts chose sentences, those sentences are
# asked once more together, so that "the part not stated" is judged against all of them and not against one part.
# Shorter questions go to the original untouched.

_build, _vote = recite.build_prompt, recite.vote


class _Question(str):
    built_from: tuple


def build_prompt(line: dict, finding: str, cands: list[dict], docs: dict[str, str]) -> str:
    question = _Question(_build(line, finding, cands, docs))
    question.built_from = (line, finding, docs)
    return question


def _groups(cands: list[dict]) -> list[list[dict]]:
    groups, current, size = [], [], 0
    for s in cands:
        if current and size + len(s["text"]) + 8 > CHUNK_CHARS:
            groups.append(current)
            current, size = [], 0
        current.append(s)
        size += len(s["text"]) + 8
    return groups + ([current] if current else [])


def vote(calls, prompt: str, cands: list[dict], tag: str) -> dict:
    groups = _groups(cands) if isinstance(prompt, _Question) else []
    if len(groups) <= 1:
        return _vote(calls, str(prompt), cands, tag)
    line, finding, docs = prompt.built_from
    with ThreadPoolExecutor(len(groups)) as pool:
        votes = list(pool.map(lambda kg: _vote(calls, _build(line, finding, kg[1], docs), kg[1], f"{tag} part {kg[0]}"),
                              enumerate(groups, 1)))
    kinds = Counter(v["kind"] for v in votes if v["kind"])
    kind = "fact" if any(v["kind"] == "fact" and v["sentences"] for v in votes) else (kinds.most_common(1)[0][0] if kinds else None)
    found = [v for v in votes if v["kind"] == kind and v["sentences"]]
    sentences, missing = [s for v in found for s in v["sentences"]], found[0]["missing"] if found else ""
    if len(found) > 1:  # what one part lacks another may state: the chosen sentences are asked once more together
        together = _vote(calls, _build(line, finding, sentences, docs), sentences, f"{tag} parts together")
        votes.append(together)
        if together["kind"] == kind and together["sentences"]:
            sentences, missing = together["sentences"], together["missing"]
    return {"runs": sum(v["runs"] for v in votes), "errors": [e for v in votes for e in v["errors"]],
            "first_two_same": all(v["first_two_same"] for v in votes), "answers": [a for v in votes for a in v["answers"]],
            "kind": kind, "sentences": sentences, "missing": missing, "parts": len(groups)}


def install() -> None:
    recite.build_prompt, recite.vote = build_prompt, vote
