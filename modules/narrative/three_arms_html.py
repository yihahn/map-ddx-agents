import html, re, sys
from pathlib import Path
from modules.narrative.review_v2 import newest, narrative, parse
from modules.narrative.run_v2 import OUTPUT_DIR

# One HTML per patient: one row, three columns (pipeline P / EMR + vignette format / EMR-only format_novig), the final
# narrative body only — title, meta line, footnote numbers, footnote list and the P appendices are dropped.
ARMS = [("P", "파이프라인 보고서 (P)"), ("format", "EMR + vignette (format)"), ("format_novig", "EMR (format_novig)")]
_CITE = re.compile(r"(\s*\[\d+\])+\s*$")
_HEAD = re.compile(r"^(핵심 소견|\d순위 .+|4~10위|관리 주의)$")

def body_text(run_dir: Path) -> str:
    body, _ = parse(narrative(run_dir).read_text(encoding="utf-8"))
    return "\n".join(_CITE.sub("", l.rstrip()) for l in body.splitlines())

def cell(text: str) -> str:
    out = []
    for line in text.splitlines():
        if _HEAD.match(line.strip()):
            out.append(f"<h3>{html.escape(line.strip())}</h3>")
        elif line.strip():
            out.append(f"<p>{html.escape(line)}</p>")
    return "\n".join(out)

def page(pid: str) -> str:
    cols = []
    for arm, label in ARMS:
        d = newest(pid, arm, OUTPUT_DIR)
        cols.append(f"<td><div class='arm'>{label}</div><div class='run'>{html.escape(d.name)}</div>{cell(body_text(d))}</td>")
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>{pid} DDx Narrative 3 arms</title>
<style>
body{{font-family:"Noto Sans KR","Malgun Gothic",sans-serif;margin:16px;color:#222}}
table{{border-collapse:collapse;width:100%;table-layout:fixed}}
td{{vertical-align:top;border:1px solid #bbb;padding:12px;width:33.3%;font-size:13px;line-height:1.5}}
.arm{{font-weight:700;font-size:15px;margin-bottom:2px}} .run{{color:#777;font-size:11px;margin-bottom:10px}}
h3{{font-size:13px;margin:12px 0 4px;padding-bottom:2px;border-bottom:1px solid #ddd}}
p{{margin:0 0 4px;white-space:pre-wrap}}
</style></head><body><h2>{pid} — DDx Narrative (본문만, 인용 제외)</h2><table><tr>{''.join(cols)}</tr></table></body></html>"""

for pid in sys.argv[1:]:
    out = Path("experiments/261109") / f"{pid}_ddx_narrative_3arms.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page(pid), encoding="utf-8")
    print("wrote", out, out.stat().st_size, "bytes")
