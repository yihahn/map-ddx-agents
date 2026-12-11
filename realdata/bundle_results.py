"""Bundle the finished real-patient runs of several models into one folder of pages: <out>/<model>/<AF|HA>/note.html,
record.html, vignette.html, plus <out>/index.html.
"""
import argparse
import html
import json
import re
import shutil
import sys
from pathlib import Path

import markdown

# Input: one or more run work folders (run_real_case.py --work), each named on the command line as <model>=<folder>.
# A folder's cases.tsv says which case id (RP001, RP002, ...) was run on which vignette, and the vignette's path says
# whether it came from the AF or the HA agent (…/AF/<CASE>/… or …/HA/<CASE>/…); the case id is never trusted for that.
# Output: per model and source, note.html (the narrative_link note: the form-name link in each footnote removed, the
# links that pointed outside the folder replaced), record.html (the same documents and line anchors, grouped by date
# and document under folds, with a search box under the title that highlights matching lines and the words in them and
# jumps between them) and vignette.html (the vignette Markdown as a page). Pages are rewritten from the HTML that
# narrative_link/assemble.py writes, by its fixed markup; the screen gets counts and paths only, never record text.

CSS = """
body { font-family: "Noto Sans KR", "Malgun Gothic", sans-serif; max-width: 62rem; margin: 2rem auto; padding: 0 1rem;
       line-height: 1.65; color: #222; background: #fff; }
h1 { font-size: 1.35rem; margin-bottom: .3rem; } h2 { font-size: 1.08rem; margin-top: 1.7rem; padding-bottom: .2rem; border-bottom: 1px solid #ccc; }
nav, p.meta { color: #555; font-size: .9rem; margin: .2rem 0; } a { color: #0a58ca; }
table { border-collapse: collapse; margin: .6rem 0; font-size: .9rem; } th, td { border: 1px solid #ccc; padding: .25rem .5rem; vertical-align: top; }
th { background: #f3f3f3; } li { margin: .3rem 0; }
"""

RECORD_CSS = """
#search { position: sticky; top: 0; z-index: 10; background: #fff; padding: .5rem 0 .6rem; border-bottom: 1px solid #ddd;
          display: flex; flex-wrap: wrap; gap: .4rem; align-items: center; }
#search input { flex: 1 1 22rem; font-size: .95rem; padding: .35rem .5rem; border: 1px solid #aaa; border-radius: 4px; }
#search button { font-size: .85rem; padding: .3rem .6rem; cursor: pointer; }
#count { font-size: .85rem; color: #555; min-width: 7rem; }
details.day { margin: .35rem 0; border: 1px solid #ddd; border-radius: 4px; }
details.day > summary { cursor: pointer; padding: .35rem .6rem; background: #f6f8fa; font-weight: 600; }
details.day > summary .n { font-weight: 400; color: #666; font-size: .85rem; margin-left: .5rem; }
details.doc { margin: .3rem .6rem .5rem 1rem; }
details.doc > summary { cursor: pointer; color: #0a58ca; font-size: .92rem; }
.ln { scroll-margin-top: 35vh; }
.ln.hit { background: #fff6c8; } .ln.cur { background: #ffd54f; outline: 2px solid #f0a000; }
mark { background: #ffb300; color: inherit; padding: 0 .05em; } .ln.flash { background: #fff3a0; }
:target { background: #fff3a0; }
"""

RECORD_JS = r"""
(function () {
  const lines = Array.from(document.querySelectorAll('.ln'));
  const txs = lines.map(l => l.querySelector('.tx'));
  const raw = txs.map(t => t.textContent);
  const box = document.getElementById('q'), count = document.getElementById('count');
  let hits = [], cur = -1, marked = [];

  function reveal(el) {
    for (let p = el.parentElement; p; p = p.parentElement) if (p.tagName === 'DETAILS') p.open = true;
  }
  function esc(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }
  function pattern(q) {
    // the words of the query in order, letters in any case; between words any run of spaces, commas and quotes, so a
    // footnote's lab sentence ("CRP, 12.3": the csv fields joined by ", ") still finds its csv line ("...,CRP,12.3")
    const words = q.trim().split(/[\s,"]+/).filter(Boolean).map(w => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
    return words.length ? new RegExp(words.join('[\\s,"]+'), 'gi') : null;
  }
  function clear() {
    for (const i of marked) { txs[i].textContent = raw[i]; lines[i].classList.remove('hit', 'cur'); }
    marked = []; hits = []; cur = -1;
  }
  function show(k) {
    if (!hits.length) return;
    if (cur >= 0) lines[hits[cur]].classList.remove('cur');
    cur = (k + hits.length) % hits.length;
    const el = lines[hits[cur]];
    el.classList.add('cur');
    reveal(el);
    el.scrollIntoView({block: 'center'});
    count.textContent = (cur + 1) + ' / ' + hits.length + '줄';
  }
  function search() {
    clear();
    const re = pattern(box.value);
    if (!re) { count.textContent = ''; return; }
    for (let i = 0; i < raw.length; i++) {
      re.lastIndex = 0;
      if (!re.test(raw[i])) continue;
      hits.push(i);
      let out = '', at = 0, m;
      re.lastIndex = 0;
      while ((m = re.exec(raw[i])) !== null) {
        if (!m[0].length) { re.lastIndex++; continue; }
        out += esc(raw[i].slice(at, m.index)) + '<mark>' + esc(m[0]) + '</mark>';
        at = m.index + m[0].length;
      }
      txs[i].innerHTML = out + esc(raw[i].slice(at));
      lines[i].classList.add('hit');
      marked.push(i);
    }
    if (!hits.length) { count.textContent = '0줄'; return; }
    show(0);
  }
  let last = null;
  box.addEventListener('keydown', e => {
    if (e.key === 'Enter') {
      e.preventDefault();
      if (box.value !== last) { last = box.value; search(); } else show(cur + (e.shiftKey ? -1 : 1));
    } else if (e.key === 'Escape') { box.value = ''; last = null; clear(); count.textContent = ''; }
  });
  document.getElementById('go').onclick = () => { last = box.value; search(); };
  document.getElementById('prev').onclick = () => show(cur - 1);
  document.getElementById('next').onclick = () => show(cur + 1);
  document.getElementById('reset').onclick = () => { box.value = ''; last = null; clear(); count.textContent = ''; };
  document.getElementById('openall').onclick = () => document.querySelectorAll('details').forEach(d => d.open = true);
  document.getElementById('closeall').onclick = () => document.querySelectorAll('details.day').forEach(d => d.open = false);

  let flashed = null;
  function toHash() {  // a footnote link (record.html#D12-34, or #D12-34~<click time>) opens the folds around its line
    if (!location.hash) return;
    const el = document.getElementById(decodeURIComponent(location.hash.slice(1)).split('~')[0]);
    if (!el) return;
    reveal(el);
    el.scrollIntoView({block: 'center'});
    if (flashed) flashed.classList.remove('flash');
    el.classList.add('flash');
    flashed = el;
  }
  window.addEventListener('hashchange', toHash);
  toHash();
})();
"""

# On the note and vignette pages: every link into record.html goes to one window named "record", opened once and
# reused. A link with a line gets the click time after "~" so the record page sees a new hash (hashchange) even when
# the same line is clicked twice; the page without a line is only brought forward if it is already open.
OPEN_RECORD_JS = r"""
let clicks = 0;
document.addEventListener('click', function (e) {
  const a = e.target.closest('a[href^="record.html"]');
  if (!a || e.button !== 0 || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
  e.preventDefault();
  const [page, hash] = a.getAttribute('href').split('#');
  let w;
  if (hash) {
    w = window.open(page + '#' + hash + '~' + Date.now() + '.' + (++clicks), 'record');
  } else {
    w = window.open('', 'record');
    try { if (w && w.location.href === 'about:blank') w.location.href = page; } catch (err) { /* already showing the record */ }
  }
  if (w) w.focus();
});
"""


def to_record_window(text: str) -> str:
    """Links into record.html open the shared "record" window instead of a new tab (also without the script)."""
    text = re.sub(r'(<a href="record\.html[^"]*") target="_blank"', r'\1 target="record"', text)
    return re.sub(r'(<a href="record\.html[^"]*")(?! target=)>', r'\1 target="record">', text)


_DOC_H2 = re.compile(r'^<h2 id="([^"]+)">(.*?) <a href="[^"]*" target="_blank">\(원본 파일\)</a></h2>$')
_LINE = re.compile(r'^<div class="ln" id="[^"]+">')
_DATE = re.compile(r"^(\d{4})-?(\d{2})-?(\d{2})\b")
_TX = re.compile(r'^<div class="ln" id="[^"]+-(\d+)"><span class="no">\d+</span><span class="tx">(.*)</span></div>$')
_FOOT_FORM = re.compile(r'(<li id="fn\d+">\[\d+\] [^<]*?, )<a href="[^"]*" target="_blank">(.*?)</a>(, <a href="record\.html#)')


def page(title: str, body: list[str], css: str = CSS, script: str = "") -> str:
    return "\n".join(["<!doctype html>", '<html lang="ko">', "<head>", '<meta charset="utf-8">',
                      f"<title>{html.escape(title)}</title>", f"<style>{css}</style>", "</head>", "<body>", *body,
                      *([f"<script>{script}</script>"] if script else []), "</body>", "</html>"]) + "\n"


def cases(work: Path) -> dict[str, tuple[str, Path]]:
    """AF/HA -> (case id, vignette path), from cases.tsv. Stops on a source seen twice or a vignette outside AF/HA."""
    found = {}
    for ln in (work / "cases.tsv").read_text(encoding="utf-8").splitlines():
        if not ln.strip() or ln.startswith("#"):
            continue
        cid, _, vignette = ln.split("\t")[:3]
        parts = Path(vignette).parts
        src = [p for p in parts if p in ("AF", "HA")]
        if len(set(src)) != 1:
            sys.exit(f"{work / 'cases.tsv'}: {cid} 의 vignette 경로에서 AF/HA 를 정할 수 없습니다")
        if src[0] in found:
            sys.exit(f"{work / 'cases.tsv'}: {src[0]} vignette 로 돈 케이스가 둘 이상입니다 ({found[src[0]][0]}, {cid}) — 어느 쪽을 쓸지 정해 주세요")
        found[src[0]] = (cid, Path(vignette))
    return found


def note_page(text: str, cid: str, label: str) -> tuple[str, int, int]:
    """The note with the footnote form links removed. Returns (html, footnotes, form links removed)."""
    footnotes = len(re.findall(r'<li id="fn\d+">', text))
    text, removed = _FOOT_FORM.subn(r"\1\2\3", text)
    text = text.replace('<nav><a href="../index.html">환자 목록</a>, ', '<nav><a href="vignette.html">vignette</a>, ', 1)
    text = re.sub(r"<title>(.*?)</title>", lambda m: f"<title>{m.group(1).replace(cid, label)}</title>", text, count=1)
    text = re.sub(r"<h1>(.*?)</h1>", lambda m: f"<h1>{m.group(1).replace(cid, label)}</h1>", text, count=1)
    text = to_record_window(text).replace("</body>", f"<script>{OPEN_RECORD_JS}</script>\n</body>", 1)
    return text, footnotes, removed


def record_page(text: str, label: str) -> tuple[str, dict, list]:
    """The record regrouped: date -> document -> lines, same line ids and markup, with the search bar on top.
    Also returns the documents as (date, file name, doc id, [(line number, text)]) for linking the vignette."""
    style = re.search(r"<style>(.*?)</style>", text, re.S).group(1)
    body = text.split("<body>", 1)[1].rsplit("</body>", 1)[0].strip("\n").split("\n")
    docs, unknown = [], 0   # [(date, h2 inner text, doc id, [line divs])]
    for row in body:
        m = _DOC_H2.match(row)
        if m:
            d = _DATE.match(html.unescape(m.group(2)))
            date = f"{d.group(1)}-{d.group(2)}-{d.group(3)}" if d else "날짜 없음"
            docs.append([date, m.group(2), m.group(1), []])
        elif _LINE.match(row):
            if not docs:
                sys.exit("record.html: 문서 제목보다 먼저 나온 줄이 있습니다 (형식이 assemble.py 와 다름)")
            docs[-1][3].append(row)
        elif row.startswith(("<h1>", "<nav>")) or not row.strip():
            continue
        else:
            unknown += 1
    if not docs:
        sys.exit("record.html: 문서를 하나도 찾지 못했습니다 (형식이 assemble.py 와 다름)")
    days: dict[str, list] = {}
    for doc in docs:
        days.setdefault(doc[0], []).append(doc)
    out = [f"<h1>{html.escape(label)} 기록</h1>",
           '<div id="search"><input id="q" type="search" placeholder="문장이나 키워드 (Enter: 다음, Shift+Enter: 이전, Esc: 지우기)">'
           '<button id="go">검색</button><button id="prev">▲</button><button id="next">▼</button><button id="reset">지우기</button>'
           '<span id="count"></span><button id="openall">모두 펼치기</button><button id="closeall">모두 접기</button></div>',
           '<nav><a href="note.html">서술</a>, <a href="vignette.html">vignette</a></nav>']
    for date in sorted(days, key=lambda x: (x == "날짜 없음", x)):
        group = days[date]
        out.append(f'<details class="day"><summary>{date}<span class="n">문서 {len(group)}개, '
                   f'{sum(len(d[3]) for d in group):,}줄</span></summary>')
        for _, head, did, rows in group:
            out += [f'<details class="doc" open><summary id="{did}">{head}</summary>', *rows, "</details>"]
        out.append("</details>")
    stats = {"dates": len(days), "documents": len(docs), "lines": sum(len(d[3]) for d in docs), "unknown_rows": unknown}
    plain = []
    for date, head, did, rows in docs:
        name = html.unescape(head).split(", ", 1)[-1].split(" (")[0]
        lines = []
        for row in rows:
            m = _TX.match(row)
            if m:
                lines.append((int(m.group(1)), html.unescape(m.group(2))))
        plain.append((date, name, did, lines))
    return page(f"{label} 기록", out, style + RECORD_CSS, RECORD_JS), stats, plain


def _norm(s: str) -> str:
    """For matching a quote to the record: case, quotes, runs of whitespace and spaces around commas do not count."""
    s = re.sub(r'["\u201c\u201d]', "", s.lower())
    return re.sub(r"\s*,\s*", ",", re.sub(r"\s+", " ", s)).strip()


def _stem(name: str) -> str:
    """A file name without extension and without the _p<k> of a file the AF/HA staging split in parts."""
    return re.sub(r"_p\d+$", "", Path(name.strip().lower()).stem)


def find_line(text: str, source: str, date: str, docs: list) -> tuple[str | None, bool]:
    """The record anchor (<doc>-<line>) of a quote: the first place its text stands, looking first in documents of
    the quoted date and file, then of that date, then anywhere; a quote across lines goes to its first line. A quote
    not found whole is looked for by its first 60 characters. Returns (anchor or None, whole match)."""
    want = _norm(text)
    if not want:
        return None, False
    digits = re.sub(r"\D", "", date or "")
    day = f"{digits[:4]}-{digits[4:6]}-{digits[6:8]}" if len(digits) == 8 else None
    same_day = [d for d in docs if d[0] == day]
    named = [d for d in same_day if source and (_stem(d[1]) == _stem(source) or _stem(d[1]).startswith(_stem(source))
                                                 or _stem(source).startswith(_stem(d[1])))]
    for probe, whole in ((want, True), (want[:60], False)):
        if not whole and len(want) <= 60:
            break
        for pool in (named, same_day, docs):
            for _, _, did, lines in pool:
                joined, starts = "", []
                for n, line in lines:
                    starts.append((len(joined), n))
                    joined += _norm(line) + " "
                at = joined.find(probe)
                if at >= 0:
                    return f"{did}-{max(n for s, n in starts if s <= at)}", whole
    return None, False


_CIT_ROW = re.compile(r"^\|\s*(\d+)\s*\|(.*)\|\s*$")


def vignette_page(md: str, label: str, docs: list) -> tuple[str, dict]:
    """The vignette as a page: in the 근거 인용 table each quote opens its record line, and each [N] in the text
    jumps to row N of the table."""
    cites = {}
    for row in md.splitlines():
        m = _CIT_ROW.match(row)
        if m:
            cells = [c.replace("\\|", "|").strip() for c in re.split(r"(?<!\\)\|", m.group(2))]
            if len(cells) >= 3:
                cites[m.group(1)] = (cells[0], cells[1], cells[2])
    found = {i: find_line(*c, docs) for i, c in cites.items()}
    body = markdown.markdown(md, extensions=["tables", "sane_lists"])
    head, sep, table = body.partition("근거 인용")   # the heading render_md writes above the citation table

    def row(m: re.Match) -> str:
        i, cell = m.group(1), m.group(2)
        anchor = found.get(i, (None, False))[0]
        linked = f'<a href="record.html#{anchor}" target="_blank">{cell}</a>' if anchor else cell
        return f'<tr id="cit{i}">{m.group(0)[4:m.start(2) - m.start(0)]}{linked}</td>'

    table = re.sub(r"<tr>\s*<td>(\d+)</td>\s*<td>(.*?)</td>", row, table, flags=re.S)
    markers = 0

    def mark(m: re.Match) -> str:
        nonlocal markers
        if m.group(1) not in cites:
            return m.group(0)
        markers += 1
        return f'<a class="mark" href="#cit{m.group(1)}" title="{html.escape(cites[m.group(1)][0])}">[{m.group(1)}]</a>'

    head = re.sub(r"(?<![\w\]])\[(\d+)\](?!\()", mark, head) if sep else head
    stats = {"citations": len(cites), "whole": sum(1 for a, w in found.values() if a and w),
             "partial": sum(1 for a, w in found.values() if a and not w), "markers": markers, "table": bool(sep)}
    css = CSS + "a.mark { font-size: .72em; vertical-align: super; text-decoration: none; } tr:target { background: #fff3a0; }"
    return to_record_window(page(f"{label} vignette", [f'<p class="meta">{html.escape(label)} vignette · '
                                                       '<a href="note.html">서술</a>, <a href="record.html">기록</a></p>', head + sep + table],
                                 css, OPEN_RECORD_JS)), stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("runs", nargs="+", help="<model 폴더 이름>=<run_real_case.py --work 폴더>")
    a = ap.parse_args()
    rows = []
    for spec in a.runs:
        model, work = spec.split("=", 1)
        work = Path(work)
        for src, (cid, vignette) in sorted(cases(work).items()):
            final = work / "pipeline" / "modules" / "narrative_link" / "output" / "final" / cid
            if not (final / "note.html").exists() or not (final / "record.html").exists():
                print(f"{model} {src} ({cid}): note.html/record.html 없음 → 건너뜀")
                continue
            if not vignette.exists():   # the copy the pipeline read
                vignette = work / "pipeline" / "pending_diag" / "ddx_vignette" / f"{cid}_ddx_vignette_v1.md"
            label = f"{model} · {src}"
            dst = a.out / model / src
            dst.mkdir(parents=True, exist_ok=True)
            note, nfoot, removed = note_page((final / "note.html").read_text(encoding="utf-8"), cid, label)
            (dst / "note.html").write_text(note, encoding="utf-8")
            rec, stats, docs = record_page((final / "record.html").read_text(encoding="utf-8"), label)
            (dst / "record.html").write_text(rec, encoding="utf-8")
            vig, vs = vignette_page(vignette.read_text(encoding="utf-8"), label, docs)
            (dst / "vignette.html").write_text(vig, encoding="utf-8")
            print(f"{model} {src} ({cid}): 각주 {nfoot}개 중 서식명 링크 제거 {removed}개, 기록 날짜 {stats['dates']}개·"
                  f"문서 {stats['documents']}개·줄 {stats['lines']:,}개" + (f", 형식 밖 줄 {stats['unknown_rows']}개" if stats["unknown_rows"] else "")
                  + f"\n    vignette 근거 인용 {vs['citations']}개 중 기록 줄 연결 {vs['whole'] + vs['partial']}개"
                  + f" (앞 60자로만 찾음 {vs['partial']}개), 못 찾음 {vs['citations'] - vs['whole'] - vs['partial']}개; 본문 [N] 표시 {vs['markers']}개를 표로 연결"
                  + ("" if vs["table"] else " — '근거 인용' 제목을 못 찾음, 본문 표시는 연결 안 함")
                  + f" → {dst}")
            rows.append((model, src))
    links = "".join(f'<li>{html.escape(m)} · {s}: <a href="{m}/{s}/note.html">서술</a>, <a href="{m}/{s}/record.html">기록</a>, '
                    f'<a href="{m}/{s}/vignette.html">vignette</a></li>' for m, s in rows)
    (a.out / "index.html").write_text(page("실환자 결과 모음", ["<h1>실환자 결과 모음</h1>", f"<ul>{links}</ul>"]), encoding="utf-8")
    print(f"완료: {len(rows)}개 → {a.out / 'index.html'}")


if __name__ == "__main__":
    main()
