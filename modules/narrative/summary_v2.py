import argparse
import json
import re
from pathlib import Path

from .review_v2 import ARMS, REVIEW_DIR, _RUN_DIR, narrative, newest, parse
from .run_v2 import OUTPUT_DIR

# Input: the newest run directory per patient and arm (review_v2.newest) under modules/narrative/output/v2/ with its
# 04_checks.json and, where the check ran, the 06 citation check and 07 repair files. Output:
# modules/narrative/output/review/summary.md (also printed): per patient and arm the top three names, the text length
# and lines ("- " note lines; the free arm's non-empty lines),
# the generation attempts and their reported problems, the generation / verification / repair seconds, the footnote
# count and the citation check and repair counts; then per arm means; then every arm's full ranking next to the
# patient's reference standard, so the reference rank is judged post hoc by a reader, not by string matching.
# Algorithm: the pipeline's ranking comes from 04_checks.json, the format arm's from its N순위 headings and 4~10위
# lines, the free arm's from its numbered headings (else its unindented numbered items); counts are read, never
# recomputed.

_RANK_HEAD = re.compile(r"^(\d+)순위\s+(.+)$")
_LIST_NAME = re.compile(r"^- ([^:]+):")
_NUMBERED_HEAD = re.compile(r"^#+\s*(\d+)[.)]\s+(.+)$")
_NUMBERED_ITEM = re.compile(r"^(?:\*\*)?(\d+)[.)]\s+(.+)$")
COLUMNS = ("환자", "arm", "상위 3", "글자", "줄", "시도", "생성 s", "검증 s", "수리 s", "각주", "검증 줄 (지지/부분/불지지)", "수정 / 확인 필요")


def _name(s: str) -> str:
    """A ranking entry's name: the text before its first dash or colon clause, without bold marks or a N순위 prefix."""
    s = re.sub(r"^\d+\s*(?:순위|위)\s+", "", s.replace("**", "").strip())
    return re.split(r"\s+[—–-]\s+|:\s", s, 1)[0].strip(" .")[:60]


def _body_lines(run_dir: Path) -> int:
    """Non-empty lines of the narrative body (the free arm has no "- " note lines to count)."""
    body, _ = parse(narrative(run_dir).read_text(encoding="utf-8"))
    return sum(1 for l in body.splitlines() if l.strip())


def ranking(arm: str, run_dir: Path) -> list[str]:
    """The arm's differential in rank order, by name."""
    if arm == "P":
        return [name for _, name in json.loads((run_dir / "04_checks.json").read_text(encoding="utf-8"))["runs"][0]["ranking"]]
    body, _ = parse(narrative(run_dir).read_text(encoding="utf-8"))
    lines = [l.rstrip() for l in body.splitlines()]
    if arm.startswith("format"):
        names, in_rest = [], False
        for line in (l.strip() for l in lines):
            if m := _RANK_HEAD.match(line):
                names.append(_name(m.group(2)))
            elif line.startswith("4~10위"):
                in_rest = True
            elif in_rest and (m := _LIST_NAME.match(line)):
                names.append(_name(m.group(1)))
            elif in_rest and line and not line.startswith("- "):
                in_rest = False
        return names
    if heads := [_name(m.group(2)) for l in lines if (m := _NUMBERED_HEAD.match(l.strip()))]:
        return heads
    names, seen = [], set()
    for line in lines:  # unindented items only: a sub-list under an entry restarts its numbers
        if (m := _NUMBERED_ITEM.match(line)) and m.group(1) not in seen:
            seen.add(m.group(1))
            names.append(_name(m.group(2)))
    return names


def metrics(run_dir: Path) -> dict:
    c = json.loads((run_dir / "04_checks.json").read_text(encoding="utf-8"))
    r = c["runs"][0]
    free = (_RUN_DIR.match(run_dir.name).group(3) or "").startswith("free")
    out = {"ref": (c.get("reference_standard") or {}).get("final", ""), "attempts": len(r["write_attempts"]),
           "problems": [p for a in r["write_attempts"] for p in a["problems"]], "chars": r["text_stats"]["chars"],
           "lines": _body_lines(run_dir) if free else r["text_stats"]["content_lines"],
           "notes": (r.get("citations") or {}).get("notes", 0),
           "gen_s": (r.get("reason_seconds") or 0) + sum(a["seconds"] for a in r["write_attempts"]),
           "verify_s": 0, "repair_s": 0, "checked": "", "repairs": ""}
    if (run_dir / "06_citation_check_run1.json").exists():
        s = json.loads((run_dir / "06_citation_check_run1.json").read_text(encoding="utf-8"))["summary"]
        out["verify_s"] = s["model_seconds"]
        out["checked"] = f'{s["lines"]} ({s["supported"]}/{s["partial"]}/{s["unsupported"]})'
    if (run_dir / "07_repair_run1.json").exists():
        j = json.loads((run_dir / "07_repair_run1.json").read_text(encoding="utf-8"))
        o = j["outcomes"]
        out["repair_s"] = j["seconds"]
        out["repairs"] = f'{o["rule_fixed"] + o["repaired"] + o["repaired_marked"]} / {o["flagged"] + o["repaired_marked"]}'
    return out


def _row(cells) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def summarize(pids: list[str], runs_dir: Path) -> str:
    rows, rankings, per_arm = [], [], {arm: [] for arm in ARMS}
    for pid in pids:
        ref = ""
        for arm in ARMS:
            d = newest(pid, arm, runs_dir)
            if d is None:
                rows.append(_row([pid, arm, "(없음)"] + [""] * (len(COLUMNS) - 3)))
                continue
            m, names = metrics(d), ranking(arm, d)
            ref = ref or m["ref"]
            per_arm[arm].append(m)
            attempts = str(m["attempts"]) + (" (" + "; ".join(m["problems"]) + ")" if m["problems"] else "")
            rows.append(_row([pid, arm, "; ".join(names[:3]), m["chars"], m["lines"], attempts, m["gen_s"], m["verify_s"] or "",
                              m["repair_s"] or "", m["notes"] or "", m["checked"], m["repairs"]]))
            rankings.append((pid, arm, names))
        rankings.append((pid, "참조표준", [ref]))
    means = [_row(["arm", "n", "평균 글자", "평균 생성 s", "평균 검증+수리 s", "재시도 합", "평균 각주"]), _row(["---"] * 7)]
    for arm, ms in per_arm.items():
        if ms:
            n = len(ms)
            means.append(_row([arm, n, round(sum(m["chars"] for m in ms) / n), round(sum(m["gen_s"] for m in ms) / n),
                               round(sum(m["verify_s"] + m["repair_s"] for m in ms) / n), sum(m["attempts"] - 1 for m in ms),
                               round(sum(m["notes"] for m in ms) / n, 1)]))
    ranks = []
    for pid, arm, names in rankings:
        if arm == "참조표준":
            ranks.append(f"- {pid} 참조표준: {names[0]}\n")
        else:
            ranks.append(f"- {pid} {arm}: " + "; ".join(f"{i}. {n}" for i, n in enumerate(names[:10], 1)))
    return ("# 비교 실험 결과표\n\n## 환자별 arm 지표\n\n" + _row(COLUMNS) + "\n" + _row(["---"] * len(COLUMNS)) + "\n"
            + "\n".join(rows) + "\n\n## arm별 평균\n\n" + "\n".join(means)
            + "\n\n## 순위 전체 (참조표준 순위는 읽고 판정)\n\n" + "\n".join(ranks) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Metrics of the pipeline and control arms per patient")
    parser.add_argument("patients", nargs="*", help="Patient ids (default: every patient with a pipeline run at the current version)")
    parser.add_argument("--runs-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--out", type=Path, default=REVIEW_DIR / "summary.md")
    args = parser.parse_args()
    pids = args.patients or sorted({m.group(1) for d in args.runs_dir.iterdir()
                                    if (m := _RUN_DIR.match(d.name)) and not m.group(3) and newest(m.group(1), "P", args.runs_dir)})
    text = summarize(pids, args.runs_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
