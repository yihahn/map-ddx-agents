import argparse
import html
import json
import os
import re
from pathlib import Path
from urllib.parse import quote

from . import recite

# Input: output/qwen/<PID>/recited.md (the frozen v2.9 note with one record sentence per finding, recite.py),
# output/criteria/<PID>/note_B.md (its ranked blocks with the evidence tied to the diagnosis criteria, criteria_link.py)
# and the patient's pipeline input (the record documents). Output: output/final/<PID>/note.md, one complete note —
# 핵심 소견 and 관리 주의 from the first file, the ranked blocks from the second, one footnote numbering; note.html, the
# same note with each footnote linked to its record sentence and each criterion tag showing the criterion it means
# (output/criteria/<PID>/tags.json: on hover, and listed under the diagnosis); record.html, the patient's documents
# line by line with an anchor per line; output/final/index.html lists the patients. Algorithm: text assembly only, no
# model call. Lines are taken as they are, a mark is renumbered by the first appearance of its footnote (date, form,
# sentence), and a footnote is located in the record by its form and its sentence text.

OUT = recite.OUT / "final"
RECORDS = recite.ROOT / "pending_diag" / "data"
FOOT_HEAD = '각주 (기록 일자, 서식명, "소견이 적힌 문장")'
_HEAD = re.compile(r"^(핵심 소견|\d순위 .+|4~10위|관리 주의)$")
_FOOT = re.compile(r'^- \[(\d+)\] ([^"]*), "(.*)"$')
_MARK = re.compile(r"\[(\d+)\]")
_LABEL = re.compile(r"^([^:\[\]]{1,80}?): ")
CSS = """
body { font-family: "Noto Sans KR", "Malgun Gothic", sans-serif; max-width: 62rem; margin: 2rem auto; padding: 0 1rem;
       line-height: 1.65; color: #222; background: #fff; }
h1 { font-size: 1.35rem; } h2 { font-size: 1.08rem; margin-top: 1.7rem; padding-bottom: .2rem; border-bottom: 1px solid #ccc; }
p.intro, nav { color: #555; font-size: .9rem; margin: .2rem 0; }
li { margin: .35rem 0; } a { color: #0a58ca; }
a.mark { font-size: .72em; vertical-align: super; text-decoration: none; }
ul.notes { list-style: none; padding-left: 0; font-size: .9rem; } ul.notes li { padding: .1rem .3rem; }
:target { background: #fff3a0; }
.ln { display: flex; gap: .9rem; font-family: "D2Coding", "Noto Sans Mono CJK KR", monospace; font-size: .88rem;
      scroll-margin-top: 35vh; }  /* a linked line is shown with the lines above it */
.no { color: #999; min-width: 2.6rem; text-align: right; user-select: none; } .tx { white-space: pre-wrap; }
.tag { border-bottom: 1px dotted #777; cursor: help; }
details.crit { font-size: .86rem; color: #444; margin: .25rem 0 .5rem 1.3rem; } details.crit summary { cursor: pointer; color: #0a58ca; }
details.crit li { margin: .15rem 0; } li > details.crit { margin-left: 0; }
"""


def read(path: Path) -> dict:
    """A note file as the lines before its first block, its blocks (head -> the "- " lines), its footnotes
    (number -> (date and form, sentence)) and the block of merged candidates after the footnotes, if any."""
    body, rest = path.read_text(encoding="utf-8").split("\n각주", 1)
    head, blocks, cur = [], {}, None
    for line in body.splitlines():
        if _HEAD.match(line):
            cur = line
            blocks[cur] = []
        elif cur is None:
            head.append(line)
        elif line.startswith("- "):
            blocks[cur].append(line)
    notes = {m.group(1): (m.group(2), m.group(3)) for m in map(_FOOT.match, rest.splitlines()) if m}
    merged = ("함께 묶은 후보" + rest.split("\n함께 묶은 후보", 1)[1]).strip().splitlines() if "\n함께 묶은 후보" in rest else []
    return {"head": head, "blocks": blocks, "notes": notes, "merged": merged}


def assemble(pid: str, by_doc: dict, label: dict) -> dict:
    """The complete note: the blocks in the order of the v2.9 note, a ranked block taken from note_B.md and the others
    from recited.md, and the footnotes numbered by first appearance, each with the record line its sentence is on."""
    first = read(recite.OUT / "qwen" / pid / "recited.md")
    ranked = read(recite.OUT / "criteria" / pid / "note_B.md")
    doc_of = {text: doc for doc, text in label.items()}
    tags = {(s["head"], s["line"]): s["tags"]
            for s in json.loads((recite.OUT / "criteria" / pid / "tags.json").read_text(encoding="utf-8"))}
    numbers, notes = {}, []

    def renumbered(line: str, source: dict) -> str:
        def mark(m: re.Match) -> str:
            note = source["notes"][m.group(1)]
            if note not in numbers:
                numbers[note] = len(numbers) + 1
                where = next(s for s in by_doc[doc_of[note[0]]] if s["text"] == note[1])
                notes.append({"n": numbers[note], "label": note[0], "sentence": note[1], "doc": where["doc"], "line": where["line"]})
            return f"[{numbers[note]}]"
        return _MARK.sub(mark, line)

    blocks = []
    for head in first["blocks"]:
        source = ranked if head in ranked["blocks"] else first
        blocks.append((head, [{"text": renumbered(line, source), "tags": tags.get((head, line), []) if source is ranked else []}
                              for line in source["blocks"][head]]))
    intro = [f"원본: {recite.RUNS[pid]}/08_narrative_run1.md (DDx Narrative v2.9). 글은 원본 그대로이고 인용은 소견마다 기록 문장으로 다시 붙였다.",
             *(line for line in ranked["head"] if line.strip() and not line.startswith("#"))]
    return {"pid": pid, "title": f"{pid} 감별진단 서술 (DDx Narrative v2.9, 인용 재부착과 기준 연결)", "intro": intro,
            "blocks": blocks, "notes": notes, "merged": first["merged"]}


def to_md(note: dict) -> str:
    lines = [f'# {note["title"]}', "", *note["intro"]]
    for head, items in note["blocks"]:
        lines += ["", head, *(item["text"] for item in items)]
    lines += ["", FOOT_HEAD, *(f'- [{x["n"]}] {x["label"]}, "{x["sentence"]}"' for x in note["notes"])]
    if note["merged"]:
        lines += ["", *note["merged"]]
    return "\n".join(lines) + "\n"


def raw_link(pid: str, doc: dict) -> str:
    """The record file of a document, as a link relative to the patient's output folder."""
    return quote(os.path.relpath(RECORDS / pid / doc["date"].replace("-", "") / doc["name"], OUT / pid))


def page(title: str, body: list[str]) -> str:
    return "\n".join(['<!doctype html>', '<html lang="ko">', "<head>", '<meta charset="utf-8">', f"<title>{html.escape(title)}</title>",
                      f"<style>{CSS}</style>", "</head>", "<body>", *body, "</body>", "</html>"]) + "\n"


def to_html(note: dict, docs: dict) -> str:
    """The note as a page: a mark jumps to its footnote and shows it on hover; in a footnote the form name opens the
    record file and the sentence opens record.html at its line, both in a new tab."""
    pid = note["pid"]
    tip = {str(x["n"]): html.escape(f'{x["label"]}, "{x["sentence"]}"') for x in note["notes"]}

    def one(c: dict) -> str:
        return f'{c["criterion"]} [{c["category"]}, 판정: {c["judged"]}' + (f', {c["of"]}의 기준]' if c["of"] else "]")

    def criteria(lines: list[dict]) -> str:
        """The criteria behind the tags of a diagnosis, listed once each, folded under its lines."""
        found = list(dict.fromkeys(one(c) for line in lines for t in line["tags"] for c in t["criteria"]))
        return ("" if not found else f'<details class="crit"><summary>연결된 기준 {len(found)}개</summary><ul>'
                + "".join(f"<li>{html.escape(x)}</li>" for x in found) + "</ul></details>")

    def item(line: dict, labelled: bool, own_list: bool) -> str:
        text = html.escape(line["text"][2:])
        if labelled:
            text = _LABEL.sub(r"<b>\1</b>: ", text, count=1)
        text = _MARK.sub(lambda m: f'<a class="mark" href="#fn{m.group(1)}" title="{tip[m.group(1)]}">[{m.group(1)}]</a>', text)
        at = 0
        for t in line["tags"]:  # in the order they stand in the line
            shown = html.escape(t["tag"])
            span = f'<span class="tag" title="{html.escape(chr(10).join(one(c) for c in t["criteria"]))}">{shown}</span>'
            i = text.index(shown, at)
            text, at = text[:i] + span + text[i + len(shown):], i + len(span)
        return f"<li>{text}{criteria([line]) if own_list else ''}</li>"

    body = [f'<h1>{html.escape(note["title"])}</h1>', '<nav><a href="../index.html">환자 목록</a>, <a href="record.html" target="_blank">기록 전체</a></nav>',
            *(f'<p class="intro">{html.escape(line)}</p>' for line in note["intro"]),
            '<p class="intro">점선 밑줄이 있는 괄호에 마우스를 올리면 그 기준의 원문과 판정이 보인다. 진단마다 "연결된 기준"을 펼쳐 볼 수 있다.</p>']
    for head, items in note["blocks"]:
        lower = head == "4~10위"  # there each line is a diagnosis and carries its own list
        body += [f"<h2>{html.escape(head)}</h2>", "<ul>", *(item(line, head != "핵심 소견", lower) for line in items), "</ul>",
                 "" if lower else criteria(items)]
    body += [f"<h2>{html.escape(FOOT_HEAD)}</h2>", '<ul class="notes">']
    for x in note["notes"]:
        date, form = x["label"].split(", ", 1)
        body.append(f'<li id="fn{x["n"]}">[{x["n"]}] {html.escape(date)}, '
                    f'<a href="{raw_link(pid, docs[x["doc"]])}" target="_blank">{html.escape(form)}</a>, '
                    f'<a href="record.html#{x["doc"]}-{x["line"]}" target="_blank">"{html.escape(x["sentence"])}"</a></li>')
    body.append("</ul>")
    if note["merged"]:
        body += [f'<h2>{html.escape(note["merged"][0])}</h2>', "<ul>", *(f"<li>{html.escape(line[2:])}</li>" for line in note["merged"][1:]), "</ul>"]
    return page(note["title"], body)


def record_page(pid: str, documents: list[dict], label: dict) -> str:
    """The patient's documents in the order of the pipeline input, each line with the anchor <document>-<line>."""
    body = [f"<h1>{pid} 기록</h1>", '<nav><a href="note.html">서술</a></nav>']
    for d in documents:
        body.append(f'<h2 id="{d["id"]}">{html.escape(label[d["id"]])} <a href="{raw_link(pid, d)}" target="_blank">(원본 파일)</a></h2>')
        for i, raw in enumerate(d["text"].lstrip("﻿").splitlines(), 1):  # the line numbers of recite.record_sentences
            body.append(f'<div class="ln" id="{d["id"]}-{i}"><span class="no">{i}</span><span class="tx">{html.escape(raw)}</span></div>')
    return page(f"{pid} 기록", body)


def build(patients: list[str]) -> None:
    for pid in patients:
        inp = json.loads((recite.INPUTS / f"{pid}_input.json").read_text(encoding="utf-8"))
        by_doc, label = recite.record_sentences(inp)
        note = assemble(pid, by_doc, label)
        out_dir = OUT / pid
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "note.md").write_text(to_md(note), encoding="utf-8")
        (out_dir / "note.html").write_text(to_html(note, {d["id"]: d for d in inp["documents"]}), encoding="utf-8")
        (out_dir / "record.html").write_text(record_page(pid, inp["documents"], label), encoding="utf-8")
        print(f'{pid}: {sum(len(items) for _, items in note["blocks"])} lines, {len(note["notes"])} footnotes, '
              f'{sum(len(line["tags"]) for _, items in note["blocks"] for line in items)} criterion tags -> {out_dir}', flush=True)
    done = sorted(p.name for p in OUT.iterdir() if (p / "note.html").exists())
    rows = [f'<li>{pid}: <a href="{pid}/note.html">서술</a>, <a href="{pid}/record.html">기록</a></li>' for pid in done]
    (OUT / "index.html").write_text(page("DDx Narrative 완성본", ["<h1>DDx Narrative 완성본 (인용 재부착과 기준 연결)</h1>", "<ul>", *rows, "</ul>"]), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble one complete note per patient, as Markdown and as linked HTML")
    parser.add_argument("patients", nargs="+")
    build(parser.parse_args().patients)


if __name__ == "__main__":
    main()
