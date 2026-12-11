import argparse
import html
import json
import random
import re
from datetime import datetime
from pathlib import Path

from . import render_v2 as render
from .input_v2 import OUT_DIR as INPUTS_DIR
from .prompts_v2 import CONTROL_VERSION, PROMPT_VERSION
from .run_v2 import OUTPUT_DIR

# Input: for each patient, the newest run directory of every arm under modules/narrative/output/v2/ — the pipeline
# (P: <PID>_<ts>, 04_checks.json at the frozen PROMPT_VERSION) and the four control arms of control_v2
# (<PID>_<ts>_<tag> at CONTROL_VERSION) — and the patient's input for the record page. Output:
# modules/narrative/output/review/<PID>_review.html, one page per patient with the arms' final texts (08 when a
# repair ran, else 03) in a random order labelled 가/나/다/라/마, their title and meta lines removed and their
# footnotes shown alike (date and file linked into <PID>_record.html, no quote), and a rating form per text whose
# answers download as one CSV; review/key/<PID>_key.json maps each label to its arm and run directory and stays
# with the engineer; review/index.html lists the pages. Algorithm: note-form texts are rendered by
# render_v2.body_html, the free arms' markdown by a small converter (headings, bold, lists, paragraphs); the order
# is shuffled per patient with the stdlib RNG and written only to the key.

ARMS = ("P", "free", "free_novig", "format", "format_novig")
LABELS = "가나다라마"
ITEMS = [("ranking", "감별진단의 순위와 그 근거가 타당하다"),
         ("facts", "환자에 관한 사실이 기록과 일치한다"),
         ("actions", "제안한 검사와 관리 주의가 이 환자에게 유용하다"),
         ("readability", "동료가 바로 읽고 쓸 수 있다")]
REVIEW_DIR = OUTPUT_DIR.parent / "review"
INSTRUCTIONS = ("기록 열람 페이지를 먼저 읽은 뒤 텍스트를 차례로 읽고, 항목마다 1(전혀 아니다)~5(매우 그렇다)를 고르고 텍스트 전체의 "
                "순위와 의견을 적어 주십시오. 어느 텍스트가 어떤 방법으로 만들어졌는지는 평가가 끝난 뒤에 공개됩니다. 마지막에 "
                "CSV 내려받기로 저장한 파일을 엔지니어에게 보내 주십시오.")
_RUN_DIR = re.compile(r"^(PT\d+)_(\d{8}_\d{6})(?:_(free|free_novig|format|format_novig))?$")
_NOTE = re.compile(r"^- \[(\d+)\] (.*) → \[(V|[DE]\d+)\]\(.*\)$")
_HEADING = re.compile(r"^(#{1,6})\s+(.*)")
_ITEM = re.compile(r"^(?:[-*•]|\d+[.)])\s+(.*)")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_STYLE = """h1{font-size:1.5em} section{border-top:2px solid #ccc;margin-top:2em;padding-top:.5em}
.score{background:#f4f6f8;padding:.6em 1em;margin-top:1em} .score table{border-collapse:collapse}
.score td,.score th{border:1px solid #ccd;padding:.2em .6em;text-align:center} .score td:first-child{text-align:left}
textarea{width:100%;box-sizing:border-box} h4{margin:1em 0 .2em}"""
_SCRIPT = r"""
const KEY = "review:__PID__";
const fields = () => document.querySelectorAll("input[type=radio], select, textarea, input[name=reviewer]");
function state() {
  const s = {};
  fields().forEach(f => { if (f.type === "radio") { if (f.checked) s[f.name] = f.value; } else if (f.value) s[f.name] = f.value; });
  return s;
}
function restore() {
  let s = {};
  try { s = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
  fields().forEach(f => { if (f.type === "radio") f.checked = s[f.name] === f.value; else if (s[f.name] !== undefined) f.value = s[f.name]; });
}
function save() { try { localStorage.setItem(KEY, JSON.stringify(state())); } catch (e) {} }
function download() {
  const s = state(), now = new Date().toISOString(), rows = [["pid", "reviewer", "label", "item", "value", "time"]];
  for (const [k, v] of Object.entries(s)) {
    if (k === "reviewer") continue;
    const [label, item] = k.split(":");
    rows.push(["__PID__", s.reviewer || "", label, item, v, now]);
  }
  const csv = rows.map(r => r.map(c => '"' + String(c).replace(/"/g, '""') + '"').join(",")).join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["﻿" + csv], {type: "text/csv"}));
  a.download = "__PID___review_" + (s.reviewer || "reviewer").replace(/\W+/g, "_") + ".csv";
  a.click();
}
document.addEventListener("change", save);
document.addEventListener("input", save);
restore();
"""


def narrative(run_dir: Path) -> Path | None:
    """The arm's final text: the repaired 08 when the check ran, else 03."""
    return next((run_dir / n for n in ("08_narrative_run1.md", "03_narrative_run1.md") if (run_dir / n).exists()), None)


def newest(pid: str, arm: str, runs_dir: Path) -> Path | None:
    """The newest run directory of the arm at the current prompt version that holds a narrative."""
    version = PROMPT_VERSION if arm == "P" else CONTROL_VERSION
    found = []
    for d in runs_dir.iterdir():
        m = _RUN_DIR.match(d.name)
        if m and m.group(1) == pid and (m.group(3) or "P") == arm and narrative(d) and (d / "04_checks.json").exists():
            if json.loads((d / "04_checks.json").read_text(encoding="utf-8")).get("prompt_version") == version:
                found.append(d)
    return max(found, key=lambda d: d.name, default=None)


def parse(md: str) -> tuple[str, list[dict]]:
    """The text after the title and meta paragraphs up to the footnote list, and the notes (n, label, id)."""
    body, notes = [], []
    for p in re.split(r"\n\s*\n", md.strip())[2:]:
        if p.startswith("각주"):
            for line in p.splitlines()[1:]:
                if m := _NOTE.match(line):
                    notes.append({"n": int(m.group(1)), "label": m.group(2).split(' — "', 1)[0], "id": m.group(3)})
            break
        body.append(p)
    return "\n\n".join(body), notes


def _inline(s: str) -> str:
    return _BOLD.sub(r"<b>\1</b>", html.escape(s))


def markdown_html(text: str) -> str:
    """A free-form answer as HTML: headings, bold, bullet and numbered lists, one paragraph per line; a table stays
    preformatted."""
    out, open_list = [], ""
    for block in re.split(r"\n\s*\n", text.strip()):
        if block.lstrip().startswith("|"):
            out.append(f"<pre>{html.escape(block)}</pre>")
            continue
        for line in (l.strip() for l in block.splitlines() if l.strip()):
            item = _ITEM.match(line)
            kind = "h" if _HEADING.match(line) else "ol" if item and line[0].isdigit() else "ul" if item else "p"
            if open_list and kind != open_list:
                out.append(f"</{open_list}>")
                open_list = ""
            if item and kind != "h":
                if not open_list:
                    out.append(f"<{kind}>")
                    open_list = kind
                out.append(f"<li>{_inline(item.group(1))}</li>")
            elif kind == "h":
                out.append(f"<h3>{_inline(_HEADING.match(line).group(2))}</h3>")
            else:
                out.append(f"<p>{_inline(line)}</p>")
        if open_list:
            out.append(f"</{open_list}>")
            open_list = ""
    return "".join(out)


def section(label: str, arm: str, md: str, record_name: str, docs: dict[str, str], count: int) -> str:
    """One text with its footnotes (document level only) and its rating form."""
    body, notes = parse(md)
    if arm.startswith("free"):
        text_html, notes_html = markdown_html(body), ""
    else:
        text_html = render.body_html(body, {n["n"]: n["id"] for n in notes}, record_name, docs)
        notes_html = ('<h4>각주</h4><ol class="notes">' + "".join(
            f'<li><a href="{record_name}#{n["id"]}">{html.escape(n["label"])}</a></li>' for n in notes) + "</ol>") if notes else ""
    rows = "".join(f"<tr><td>{html.escape(q)}</td>" + "".join(
        f'<td><input type="radio" name="{label}:{k}" value="{v}"></td>' for v in range(1, 6)) + "</tr>" for k, q in ITEMS)
    form = ('<div class="score"><table><tr><th></th>' + "".join(f"<th>{v}</th>" for v in range(1, 6)) + "</tr>" + rows
            + f'</table><p>텍스트 {count}개 중 순위 <select name="{label}:rank"><option value=""></option>'
            + "".join(f"<option>{v}</option>" for v in range(1, count + 1))
            + f'</select></p><p>의견<br><textarea name="{label}:comment" rows="3"></textarea></p></div>')
    return f'<section id="t{label}"><h2>텍스트 {label}</h2>{text_html}{notes_html}{form}</section>'


def page(pid: str, sections: list[str], record_name: str) -> str:
    title = f"{pid} 감별진단 서술 평가"
    return (f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>{title}</title>'
            f"<style>{render._STYLE}{_STYLE}</style></head><body><h1>{title}</h1>"
            f'<p class="meta"><a href="{record_name}" target="_blank">기록 열람 페이지</a> (새 창) · 텍스트 {len(sections)}개, 순서는 무작위</p>'
            f"<p>{INSTRUCTIONS}</p>{''.join(sections)}"
            f'<div class="score"><p>평가자 <input name="reviewer"> <button type="button" onclick="download()">CSV 내려받기</button> '
            f'<span class="meta">입력은 이 브라우저에 자동 저장됩니다</span></p></div>'
            f"<script>{_SCRIPT.replace('__PID__', pid)}</script></body></html>\n")


def build(pid: str, runs_dir: Path = OUTPUT_DIR, out_dir: Path = REVIEW_DIR) -> dict:
    """The patient's review page, record page and key; returns the key."""
    inp = json.loads((INPUTS_DIR / f"{pid}_input.json").read_text(encoding="utf-8"))
    docs = {d["id"]: d["text"] for d in inp["documents"]} | {"V": inp["vignette"]}
    present = [(arm, d) for arm in ARMS if (d := newest(pid, arm, runs_dir))]
    missing = [arm for arm in ARMS if arm not in dict(present)]
    random.shuffle(present)
    record_name = f"{pid}_record.html"
    (out_dir / "key").mkdir(parents=True, exist_ok=True)
    (out_dir / record_name).write_text(render.record_html(inp), encoding="utf-8")
    sections, key = [], {}
    for label, (arm, d) in zip(LABELS, present):
        sections.append(section(label, arm, narrative(d).read_text(encoding="utf-8"), record_name, docs, len(present)))
        key[label] = {"arm": arm, "run_dir": str(d), "file": narrative(d).name}
    (out_dir / f"{pid}_review.html").write_text(page(pid, sections, record_name), encoding="utf-8")
    (out_dir / "key" / f"{pid}_key.json").write_text(json.dumps(
        {"pid": pid, "generated": f"{datetime.now():%Y-%m-%d %H:%M}", "labels": key, "missing": missing},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{pid}: {len(present)} texts{' (missing ' + ', '.join(missing) + ')' if missing else ''} -> {out_dir / f'{pid}_review.html'}",
          flush=True)
    return key


def index(pids: list[str], out_dir: Path) -> None:
    items = "".join(f'<li><a href="{p}_review.html">{p}</a></li>' for p in pids)
    (out_dir / "index.html").write_text(
        f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>감별진단 서술 평가</title>'
        f"<style>{render._STYLE}{_STYLE}</style></head><body><h1>감별진단 서술 평가</h1><p>{INSTRUCTIONS}</p>"
        f"<ul>{items}</ul></body></html>\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind review pages: every arm's text per patient in random order")
    parser.add_argument("patients", nargs="*", help="Patient ids (default: every patient with a pipeline run at the current version)")
    parser.add_argument("--runs-dir", type=Path, default=OUTPUT_DIR, help="Where the run directories are")
    parser.add_argument("--out-dir", type=Path, default=REVIEW_DIR, help="Where the pages and the key go")
    args = parser.parse_args()
    pids = args.patients or sorted({m.group(1) for d in args.runs_dir.iterdir()
                                    if (m := _RUN_DIR.match(d.name)) and not m.group(3) and newest(m.group(1), "P", args.runs_dir)})
    for pid in pids:
        build(pid, args.runs_dir, args.out_dir)
    index(pids, args.out_dir)


if __name__ == "__main__":
    main()
