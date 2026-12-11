import argparse
import os
import json
import re
import time
from datetime import datetime
from pathlib import Path

from .llm_call import get_llm

from . import passes_v2 as passes
from . import render_v2 as render
from . import repair_v2 as repair
from . import verify_v2 as verify
from .input_v2 import OUT_DIR as INPUTS_DIR
from .input_v2 import count_tokens, report_path, write_input
from .preprocess import load_report
from .prompts_v2 import CONTROL_FORMAT_RULES, CONTROL_FREE_PROMPT, CONTROL_VERSION, style_example
from .run_v2 import OUTPUT_DIR, _dump

# Input: a PT## patient id whose Narrative input lies in modules/narrative/output/inputs_v2/ (built when missing); only
# its vignette and record documents are used — never the candidates, criteria or evidence lines. Output:
# modules/narrative/output/v2/<PID>_<ts>_<arm>/ with the material given (01_input.txt), the narrative
# (03_narrative_run1.md; for the format arm also .html with footnotes into <PID>_record.html) and 04_checks.json in
# the layout of run_v2, so the same summary and review code reads every arm. Algorithm: one call of the same model,
# thinking on — the "free" arm asks a neutral clinical question with no format instruction (the professors' direct
# prompt), the "format" arm asks for the pipeline's note form with [D#]/[V] citations so content can be compared at
# equal format; --no-vignette gives the documents alone (writing a vignette on-prem is work in itself, the user's
# point, 2026-11-13). The format arm is retried on the write pass's format failures and, with --check, verified and
# repaired like the pipeline's text but with evidence lines off, so its footnotes never carry pipeline products.

ARMS = ("free", "format")


def material(inp: dict, vignette: bool, ids: bool) -> str:
    """The vignette (when given) and every document in date order; ids only where the note form needs them."""
    parts = []
    if vignette:
        parts += ["## [V] Clinical vignette" if ids else "## Clinical vignette", inp["vignette"].strip(), ""]
    parts.append("## Medical record documents (date order)")
    for d in inp["documents"]:
        head = f'### [{d["id"]}] {d["date"]} {d["name"]}' if ids else f'### {d["date"]} {d["name"]}'
        parts += [head, d["text"].strip(), ""]
    return "\n".join(parts)


def prompt_for(arm: str, inp: dict, vignette: bool) -> str:
    if arm == "free":
        return f"{CONTROL_FREE_PROMPT}\n\n# 의무기록\n\n{material(inp, vignette, ids=False)}"
    return (CONTROL_FORMAT_RULES
            + "\n\n# Example of voice and structure (a DIFFERENT patient; nothing in it applies here)\n\n" + style_example()
            + "\n\n# This patient's record\n\n" + material(inp, vignette, ids=True))


def checks(arm: str, text: str, inp: dict) -> list[str]:
    """The free arm is only required to exist and to be free of stray CJK; the format arm takes the write pass's checks."""
    if arm == "free":
        return (["empty"] if not text else []) + (["cjk"] if re.search(r"[一-鿿]", text) else [])
    clean, cites = render.split_citations(text)
    problems = passes.check_text(clean, inp)
    known = {"V"} | {d["id"] for d in inp["documents"]}
    if unknown := sorted({i for line in cites for i in line} - known):
        problems.append("citations:" + ",".join(unknown))  # reported only: ids the material never offered
    return problems


def generate(arm: str, inp: dict, vignette: bool) -> dict:
    prompt = prompt_for(arm, inp, vignette)
    budget = passes.output_budget(prompt, passes.WRITE_MAX_TOKENS)
    llm = get_llm(max_tokens=budget, timeout=passes.NARRATIVE_TIMEOUT)
    print(f"{arm}: output budget {budget} tokens", flush=True)
    attempts, text = [], ""
    for attempt in range(passes.WRITE_ATTEMPTS):
        t0 = time.time()
        message = llm.invoke(prompt)
        text = (message.content or "").strip()
        problems = checks(arm, text, inp)
        if message.response_metadata.get("finish_reason") == "length":
            problems.append("truncated")
        attempts.append({"seconds": round(time.time() - t0), "chars": len(text),
                         "finish_reason": message.response_metadata.get("finish_reason"), "problems": problems,
                         "usage": getattr(message, "usage_metadata", None)})
        print(f"{arm} attempt {attempt + 1}: {attempts[-1]['seconds']}s, {len(text)} chars, "
              f"finish = {attempts[-1]['finish_reason']}, problems = {problems}", flush=True)
        if not set(problems) & passes.RETRY_ON:
            break
    return {"text": text, "attempts": attempts}


def run(patient_id: str, arm: str, vignette: bool, check: bool, out_dir: Path = OUTPUT_DIR) -> Path:
    if not (INPUTS_DIR / f"{patient_id}_input.json").exists():
        write_input(patient_id, INPUTS_DIR)
    inp = json.loads((INPUTS_DIR / f"{patient_id}_input.json").read_text(encoding="utf-8"))
    tag = arm + ("" if vignette else "_novig")
    run_dir = out_dir / f"{patient_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{tag}"
    run_dir.mkdir(parents=True)
    print(f"Run directory: {run_dir}", flush=True)
    given = material(inp, vignette, ids=arm == "format")
    (run_dir / "01_input.txt").write_text(given, encoding="utf-8")
    from modules.backends import ACTIVE, BACKENDS
    tokens = count_tokens(given)
    print(f"input: {len(inp['documents'])} documents{' + vignette' if vignette else ''}, {len(given)} chars, {tokens} tokens; "
          f"backend {ACTIVE} ({BACKENDS[ACTIVE].model}), arm {tag}", flush=True)
    gen = generate(arm, inp, vignette)
    out = {"run": 1, "write_attempts": gen["attempts"], "text_stats": passes.text_stats(gen["text"])}
    title = f"{patient_id} 감별진단 서술 (대조군 {tag} {CONTROL_VERSION}, run 1)"
    report = report_path(patient_id)
    meta = (f"입력: {report.name}의 기록 문서{'와 vignette' if vignette else ' (vignette 없음)'}, "
            f"후보·기준·증거 없음 · 모델: {BACKENDS[ACTIVE].model} ({ACTIVE}) · 생성: {datetime.now():%Y-%m-%d %H:%M}")
    if arm == "format":
        body, notes = render.footnoted(gen["text"], inp)
        out["citations"] = {"notes": len(notes), "unknown": [x["id"] for x in notes if not x["known"]]}
        record_name = f"{patient_id}_record.html"
        (run_dir / record_name).write_text(render.record_html(inp), encoding="utf-8")
        (run_dir / "03_narrative_run1.md").write_text(
            f"# {title}\n\n{meta}\n\n{body}\n\n{render.footnotes_md(notes, record_name)}\n", encoding="utf-8")
        report_link = f"{os.path.relpath(report, run_dir)}#p1-emr"
        (run_dir / "03_narrative_run1.html").write_text(
            render.narrative_html(title, meta, body, notes, record_name, report_link, inp), encoding="utf-8")
        print(f"narrative: {len(gen['text'])} chars, {len(notes)} footnotes -> {run_dir / '03_narrative_run1.md'}", flush=True)
    else:
        (run_dir / "03_narrative_run1.md").write_text(f"# {title}\n\n{meta}\n\n{gen['text']}\n", encoding="utf-8")
        print(f"narrative: {len(gen['text'])} chars -> {run_dir / '03_narrative_run1.md'}", flush=True)
    checks_out = {"pid": patient_id, "arm": tag, "vignette": vignette, "prompt_version": CONTROL_VERSION, "backend": ACTIVE,
                  "model": BACKENDS[ACTIVE].model, "input_tokens": tokens, "documents": len(inp["documents"]), "runs": [out],
                  "reference_standard": load_report(report).get("truth")}
    _dump(run_dir / "04_checks.json", checks_out)
    if check and arm == "format" and gen["text"]:
        verify.verify(run_dir, 1, model=True, recheck=True, workers=verify.WORKERS, evidence=False)
        repair.repair(run_dir, 1, evidence=False)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Comparison arms: the same model on the record alone, one call")
    parser.add_argument("patient", help="Patient id, e.g. PT09")
    parser.add_argument("--arm", choices=ARMS, required=True, help="free = neutral question, no format; format = the note form with citations")
    parser.add_argument("--no-vignette", action="store_true", help="Documents only, without the clinical vignette")
    parser.add_argument("--check", action="store_true", help="Format arm: citation check and repair (evidence lines off)")
    args = parser.parse_args()
    run(args.patient, args.arm, not args.no_vignette, args.check)


if __name__ == "__main__":
    main()
