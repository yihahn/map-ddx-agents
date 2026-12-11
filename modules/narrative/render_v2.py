import html
import re
from urllib.parse import quote

# Input: a narrative whose "- " lines end with a source bracket ([E12, D3]: the evidence lines and documents of
# the patient's input, as the write pass cites them) and the input dict of input_v2. Output: the text with the
# brackets turned into footnote numbers, the footnote list (date, file, quoted line, anchor), an HTML page of the
# narrative whose footnotes link into a record page, and that record page — the vignette and every document with an
# anchor per document and a highlighted anchor per cited evidence line. Algorithm: footnote numbers follow first
# appearance; a quote is anchored where it occurs verbatim in its document, otherwise listed at the document's head
# under its id so the link still lands; everything stays local (the pages carry patient text).

_CITE = re.compile(r"[ \t]*\[((?:V|[DE]\d+)(?:[ \t]*,[ \t]*(?:V|[DE]\d+))*)\][ \t]*$", re.M)
_ID = re.compile(r"V|[DE]\d+")
_MARK = re.compile(r"\[(\d+)\]")
_NUMBER = re.compile(r"\d[\d,.]*\d|\d")

_STYLE = """body{font-family:sans-serif;max-width:960px;margin:2em auto;line-height:1.55;color:#222}
h2{margin-bottom:.2em} h3{margin:1.3em 0 .3em} ul{margin:0;padding-left:1.2em} li{margin:.15em 0}
a.fn{text-decoration:none;color:#1a5fb4;font-size:.85em;vertical-align:super;margin-left:2px}
ol.notes li{margin:.3em 0} .meta{color:#555;font-size:.95em} pre{white-space:pre-wrap;font-family:inherit;
background:#fafafa;border:1px solid #e5e5e5;padding:.8em} mark{background:#fff3a3} mark:target{background:#ffb74d}
section:target>h3{background:#fff3a3} ul.missing{color:#8a6d00;font-size:.9em} nav{font-size:.9em;color:#555}
li.flag{background:#fff3cd;border-left:3px solid #e0a800;padding-left:.4em}"""


def split_citations(text: str) -> tuple[str, list[list[str]]]:
    """The text without its trailing source brackets, and the ids each line carried ([] where it had none)."""
    cites = [(_ID.findall(m.group(1)) if (m := _CITE.search(line)) else []) for line in text.splitlines()]
    return _CITE.sub("", text), cites


def _sources(inp: dict) -> dict[str, tuple[str, str | None]]:
    """id -> (what its footnote says, the document it belongs to)."""
    src: dict[str, tuple[str, str | None]] = {"V": ("임상 요약(vignette)", "V")}
    docs = {d["id"]: d for d in inp["documents"]}
    for d in inp["documents"]:
        src[d["id"]] = (f'{d["date"]} {d["name"]}', d["id"])
    for c in inp["candidates"] + inp["declined"]:
        for cr in c["criteria"]:
            for e in cr["evidence"]:
                doc = docs.get(e["doc"])
                where = f'{doc["date"]} {doc["name"]}' if doc else (e.get("date") or "기록")
                src[e["id"]] = (f'{where} — "{e["quote"]}"', e["doc"] if doc else None)
    return src


def footnoted(text: str, inp: dict) -> tuple[str, list[dict]]:
    """The text with footnote numbers in place of its brackets, and the notes in order of first appearance."""
    src = _sources(inp)
    numbers: dict[str, int] = {}
    notes: list[dict] = []

    def number(i: str) -> int:
        if i not in numbers:
            numbers[i] = len(numbers) + 1
            label, doc = src.get(i, (i, None))
            notes.append({"n": numbers[i], "id": i, "label": label, "doc": doc, "known": i in src})
        return numbers[i]

    body = _CITE.sub(lambda m: " " + "".join(f"[{number(i)}]" for i in _ID.findall(m.group(1))), text)
    return body, notes


def footnotes_md(notes: list[dict], record_name: str) -> str:
    lines = ["각주 (기록 열람 페이지의 해당 위치로 연결)"]
    for n in notes:
        lines.append(f"- [{n['n']}] {n['label']} → [{n['id']}]({record_name}#{n['id']})")
    return "\n".join(lines)


def _target(line: str, source: str, docs: dict[str, str]) -> str:
    """The record-page anchor for one footnote of a line: the source's anchor, plus a text fragment (#D5:~:text=14800)
    naming the first number of the line that occurs in that document, so a browser that supports text fragments
    lands on the value itself; others stop at the document."""
    text = docs.get(source, "")
    numbers = _NUMBER.findall(re.sub(r"\d{4}-\d{2}-\d{2}", " ", line))  # dates locate nothing useful
    tokens = sorted((t for t in numbers if not re.fullmatch(r"20\d\d", t)), key=len, reverse=True)
    for tok in tokens:  # the most specific number first; years are dates, not values
        for form in (tok, tok.replace(",", "")):
            if len(form) >= 2 and form in text:
                return f"{source}:~:text={quote(form)}"
    return source


def _linked(line: str, num2id: dict[int, str], record_name: str, docs: dict[str, str]) -> str:
    """HTML of one escaped line with its [n] markers turned into links into the record page."""
    plain = _MARK.sub("", html.unescape(line))
    return _MARK.sub(lambda m: f'<a class="fn" href="{record_name}#{_target(plain, num2id.get(int(m.group(1)), ""), docs)}">'
                               f'[{m.group(1)}]</a>', line)


def body_html(body: str, num2id: dict[int, str], record_name: str, docs: dict[str, str]) -> str:
    """The footnoted note's body: label lines as headings, "- " lines as list items, [n] markers as links."""
    parts = []
    for block in re.split(r"\n\s*\n", body.strip()):
        lines = [l for l in block.splitlines() if l.strip()]
        if not lines:
            continue
        head, items = ("", lines) if lines[0].startswith("- ") else (lines[0], lines[1:])
        if head:
            parts.append(f"<h3>{_linked(html.escape(head), num2id, record_name, docs)}</h3>")
        if items:
            parts.append("<ul>" + "".join(  # a line repair_v2 marked (확인 필요: …) is highlighted for the reader
                f"<li{' class=\"flag\"' if '(확인 필요' in l else ''}>"
                f"{_linked(html.escape(l[2:].strip() if l.startswith('- ') else l), num2id, record_name, docs)}</li>"
                for l in items) + "</ul>")
    return "".join(parts)


def narrative_html(title: str, meta: str, body: str, notes: list[dict], record_name: str, report_link: str,
                   inp: dict | None = None) -> str:
    """The footnoted note as a page: its body (body_html) with the footnotes as links."""
    num2id = {n["n"]: n["id"] for n in notes}
    docs = {d["id"]: d["text"] for d in inp["documents"]} | {"V": inp["vignette"]} if inp else {}
    notes_html = "".join(
        f'<li id="fn{n["n"]}">{html.escape(n["label"])} <a href="{record_name}#{n["id"]}">{n["id"]}</a></li>' for n in notes)
    return (f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
            f'<style>{_STYLE}</style></head><body><h2>{html.escape(title)}</h2>'
            f'<p class="meta">{html.escape(meta)} · <a href="{record_name}">기록 열람 페이지</a> · '
            f'<a href="{report_link}">원본 보고서 EMR 섹션</a></p>{body_html(body, num2id, record_name, docs)}'
            f'<h3>각주</h3><ol class="notes">{notes_html}</ol></body></html>\n')


_SEP = re.compile(r"\s*(?:\.\.\.|…|\s/\s)\s*")


def _spans(text: str, quote: str) -> list[tuple[int, int]]:
    """Where the quote's fragments occur in the text: a quote joins record fragments with "..." or " / ", and
    whitespace may differ, so each fragment is searched with its whitespace runs made flexible."""
    found = []
    for frag in (f for f in _SEP.split(quote) if len(f.strip()) >= 6):
        m = re.search(r"\s+".join(re.escape(w) for w in frag.split()), text)
        if m:
            found.append((m.start(), m.end()))
    return found


def _document(d: dict, quotes: list[tuple[str, str]]) -> str:
    """One document section: its text with each evidence quote's fragments marked, the first carrying the id."""
    text = d["text"]
    spans: dict[tuple[int, int], list[str]] = {}
    missing: list[tuple[str, str]] = []
    for eid, q in quotes:
        found = _spans(text, q)
        if not found:
            missing.append((eid, q))
            continue
        for k, span in enumerate(sorted(found)):
            spans.setdefault(span, []).append(eid if k == 0 else "")
    out, cur, last_end = [], 0, 0
    for (start, end), ids in sorted(spans.items()):
        ids = [i for i in ids if i]
        if start < last_end:  # overlaps a span already marked: keep its ids reachable at the overlap's start
            out.append("".join(f'<span id="{i}"></span>' for i in ids))
            continue
        out.append(html.escape(text[cur:start]))
        inner = "".join(f'<span id="{i}"></span>' for i in ids[1:]) + html.escape(text[start:end])
        out.append(f'<mark id="{ids[0]}">{inner}</mark>' if ids else f"<mark>{inner}</mark>")
        cur = last_end = end
    out.append(html.escape(text[cur:]))
    head_notes = "".join(f'<li id="{eid}">{eid}: "{html.escape(q)}" — 본문에서 같은 글자열을 찾지 못해 여기에 둠</li>'
                         for eid, q in missing)
    return (f'<section id="{d["id"]}"><h3>{d["id"]} · {html.escape(d["date"])} · {html.escape(d["name"])}</h3>'
            + (f'<ul class="missing">{head_notes}</ul>' if head_notes else "") + f'<pre>{"".join(out)}</pre></section>')


def record_html(inp: dict) -> str:
    """The patient's vignette and documents with an anchor per document and per cited evidence line."""
    quotes: dict[str, list[tuple[str, str]]] = {}
    for c in inp["candidates"] + inp["declined"]:
        for cr in c["criteria"]:
            for e in cr["evidence"]:
                quotes.setdefault(e["doc"], []).append((e["id"], e["quote"]))
    nav = " · ".join(f'<a href="#{d["id"]}">{d["id"]} {html.escape(d["date"])} {html.escape(d["name"])}</a>'
                     for d in inp["documents"])
    sections = [f'<section id="V"><h3>V · 임상 요약(vignette)</h3><pre>{html.escape(inp["vignette"])}</pre></section>']
    sections += [_document(d, quotes.get(d["id"], [])) for d in inp["documents"]]
    return (f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>{inp["pid"]} 기록 열람</title>'
            f'<style>{_STYLE}</style></head><body><h2>{inp["pid"]} 기록 열람</h2>'
            f'<p class="meta">서술의 각주가 가리키는 문서와 증거 줄. 형광 표시가 인용된 줄이고, 링크로 들어오면 해당 줄이 진하게 표시됨.</p>'
            f'<nav><a href="#V">V 임상 요약</a> · {nav}</nav>{"".join(sections)}</body></html>\n')
