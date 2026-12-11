#!/usr/bin/env python3
import argparse
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

# Input: one real patient's compressed record — a folder written by map_code/build_episodes.py (either the patient
# folder holding E###_{ADM|OPD|ER}_start-end/ episode folders, or one such episode folder) — and the path of that
# patient's clinical vignette (.md), plus a work root outside this repository. Output, all under the work root and
# nothing in this repository: <work>/pipeline/ (a private copy of the pipeline code with the staged record, every
# module's output and the final note at pipeline/modules/narrative_link/output/final/<ID>/note.html), <work>/logs/<ID>/
# (one log per step) and <work>/cases.tsv (case id <-> the two input paths). Algorithm: (1) the compressed files are
# spread back into the pending_diag/data/<ID>/<YYYYMMDD>/<file> layout the modules read — each "## <day> ..." entry of
# a note or report .md becomes that day's <kind>.txt, lab_timeline.csv becomes one lab.csv per day and
# medication_courses.csv one medication.csv per course start; index/summary/diagnoses files are left out because they
# name the final diagnosis; (2) the record's size is checked against what the whole-record steps can take, before any
# request; (3) Module 1 -> 2 -> 3 -> report -> DDx Narrative v2.9 (rewrite threshold lifted, as in the 2026-11-25
# runs) -> narrative_link (twice: the second pass asks only what failed) run one after another inside the copy, each
# step skipped when it already finished. The screen shows counts, step states and durations only; record text goes
# to files under the work root. This script never prints file contents.

REPO = Path(__file__).resolve().parents[1]
PYTHON = REPO / ".venv" / "bin" / "python"
EP_RE = re.compile(r"^E\d+_(ADM|OPD|ER)_(\d{8})-(\d{8})$")
ENTRY_RE = re.compile(r"^## (?:D-?\d+(?:~D-?\d+)? )?(\d{4})-(\d{2})-(\d{2})\b")
PATH_TAIL = re.compile(r" → .*$")                      # build_episodes.py ends each entry title with the source paths
DIFF_RULE_MARK = "두 번째 항목부터는 직전 항목과 다른 줄만"   # the rule line build_episodes.py puts on diff-compressed kinds
DIFF_NOTE = "※ 압축 표기: 직전의 같은 종류 기록과 달라진 줄만 적혀 있다. 적히지 않은 줄·섹션은 직전 기록과 같다."
SKIP_FILES = {"index.md", "summary.md", "sources.csv", "lab_changes.md", "medication_changes.md"}
DX_FILE = "diagnoses.csv"
_UNSAFE = re.compile(r"[^0-9A-Za-z가-힣_.\-]+")

# What the whole-record steps can take: module3_evidence.record_judge refuses a prompt of more than
# (context - JUDGE_MAX_TOKENS) * 2.5 characters, with context 98,304 for the gpu200 backend entry and
# JUDGE_MAX_TOKENS 32,768 -> 163,840 characters of rules, record and criteria. The margin is for the rules and criteria.
RECORD_CHAR_LIMIT = 145_000

CODE_SKIP_DIRS = {"output", "exp_output", "output_keyword_matching", "__pycache__"}
PATIENT_TEXT_CACHE = "emr_normalized"                  # embeddings/emr_normalized holds translated record text
STEPS = ["m1", "m2", "m3", "report", "narrative", "link"]
# --m3-thinking-off 때 M3 단계 환경에서 빼는 변수: 빠지면 M3 는 원래 Qwen 런과 같이 thinking 끔(LLM_THINKING 기본 off)
M3_THINKING_VARS = ("LLM_THINKING", "LLM_FORCE_THINKING", "LLM_REASONING_EFFORT", "LLM_FORCE_EFFORT",
                    "LLM_THINKING_FALLBACK_OFF", "LLM_FALLBACK_EFFORT", "LLM_THINKING_MIN_TOKENS")
REPORT_TAG = "real"
NARRATIVE_CODE = (
    "import sys\n"
    "from modules.narrative import repair_v2, run_v2\n"
    "repair_v2.REWRITE_SHARE = 1.0\n"
    "print('Run directory done:', run_v2.run(sys.argv[1], 1, None, False, None, True), flush=True)\n"
)


def die(message: str, code: int = 1):
    print(f"중단: {message}", flush=True)
    sys.exit(code)


# ---------------------------------------------------------------------------------------------------
# 1. staging: compressed episode folders -> <YYYYMMDD>/<file>
# ---------------------------------------------------------------------------------------------------
def episode_dirs(source: Path, select: str) -> tuple[list[Path], list[Path]]:
    """(episodes to use, all episodes found). A folder without E###_ subfolders is itself the one episode."""
    found = sorted((p for p in source.iterdir() if p.is_dir() and EP_RE.match(p.name)),
                   key=lambda p: (EP_RE.match(p.name).group(2), p.name))
    if not found:
        return [source], [source]
    if select == "all":
        return found, found
    if select == "last":
        return found[-1:], found
    if select == "last_adm":
        adm = [p for p in found if EP_RE.match(p.name).group(1) == "ADM"]
        if not adm:
            die("입원(ADM) 에피소드가 없어 --episodes last_adm 을 쓸 수 없습니다")
        return adm[-1:], found
    m = re.fullmatch(r"last:(\d+)", select)
    if m:
        return found[-int(m.group(1)):], found
    wanted = {w.strip() for w in select.split(",") if w.strip()}
    chosen = [p for p in found if p.name in wanted or p.name.split("_")[0] in wanted]
    if len(chosen) != len(wanted):
        die("--episodes 에 적은 에피소드 가운데 폴더에 없는 것이 있습니다 (E003 처럼 번호만 적어도 됩니다)")
    return chosen, found


def staged_name(rel: str) -> str:
    """reports/ct_report.md -> ct_report.txt, outpatient_note/<과>.md -> outpatient_note_<과>.txt, progressnote.md -> progressnote.txt"""
    rel = rel.replace("\\", "/")
    if rel.startswith("reports/"):
        rel = rel[len("reports/"):]
    stem = os.path.splitext(rel)[0].replace("/", "_")
    return (_UNSAFE.sub("_", stem).strip("_") or "file") + ".txt"


def parse_md(text: str) -> tuple[str, list[tuple[str, str]]]:
    """(the lines before the first entry, [(YYYYMMDD of the entry's first day, the entry with its title line)])."""
    head, entries, current, day = [], [], None, None
    for line in text.splitlines():
        m = ENTRY_RE.match(line)
        if m:
            if current is not None:
                entries.append((day, "\n".join(current).rstrip()))
            day, current = "".join(m.groups()), [PATH_TAIL.sub("", line)]
        elif current is None:
            head.append(line)
        else:
            current.append(line)
    if current is not None:
        entries.append((day, "\n".join(current).rstrip()))
    return "\n".join(head), entries


def episode_start(episode: Path) -> str | None:
    m = EP_RE.match(episode.name)
    if m:
        return m.group(2)
    days = []
    for f in episode.rglob("*.md"):
        days += [d for d, _ in parse_md(f.read_text(encoding="utf-8", errors="replace"))[1]]
    table = episode / "lab_timeline.csv"
    if table.exists():
        with table.open(encoding="utf-8", errors="replace", newline="") as handle:
            header = next(csv.reader(handle), [])
        days += [h.replace("-", "") for h in header[2:] if re.fullmatch(r"\d{4}-\d{2}-\d{2}", h)]
    return min(days) if days else None


def csv_text(header: list, rows: list) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()


def stage(episodes: list[Path], dest: Path, include_dx: bool, exclude: set[str]) -> dict:
    """Write the episodes under dest/<YYYYMMDD>/ and return counts (no text)."""
    texts = defaultdict(list)       # (day, file name) -> pieces
    tables = {}                     # (day, file name) -> (header, rows)
    kind_of = {"lab.csv": "lab", "medication.csv": "medication", "diagnosis.csv": "diagnoses"}   # staged name -> kind
    per_episode, skipped = [], 0
    for episode in episodes:
        start = episode_start(episode)
        if start is None:
            die("에피소드의 날짜를 정할 수 없습니다 (md 항목 제목과 lab_timeline.csv 에 날짜가 없음)")
        before = sum(len(p) for v in texts.values() for p in v) + sum(len(csv_text(h, r)) for h, r in tables.values())
        for f in sorted(p for p in episode.rglob("*") if p.is_file()):
            rel = f.relative_to(episode).as_posix()
            if f.name in SKIP_FILES or f.name.startswith(".") or (f.name == DX_FILE and not include_dx):
                skipped += 1
                continue
            if f.suffix == ".md":
                name = staged_name(rel)
                parts = rel.split("/")                       # outpatient_note/<과>.md is the kind outpatient_note
                kind = parts[0] if len(parts) > 1 and parts[0] != "reports" else name[:-4]
                if kind in exclude or name[:-4] in exclude:
                    skipped += 1
                    continue
                kind_of[name] = kind
                head, entries = parse_md(f.read_text(encoding="utf-8", errors="replace"))
                diffed = DIFF_RULE_MARK in head
                if not entries:                              # no dated entries: keep the file whole on the episode's first day
                    texts[(start, name)].append(f.read_text(encoding="utf-8", errors="replace").strip())
                    continue
                for i, (day, body) in enumerate(entries):
                    texts[(day, name)].append(f"{DIFF_NOTE}\n{body}" if diffed and i > 0 else body)
            elif f.suffix == ".csv":
                with f.open(encoding="utf-8", errors="replace", newline="") as handle:
                    rows = list(csv.reader(handle))
                if len(rows) < 2:
                    continue
                header, body = rows[0], rows[1:]
                if f.name == "lab_timeline.csv":
                    if "lab" in exclude:
                        skipped += 1
                        continue
                    columns = [(j, h) for j, h in enumerate(header) if j >= 2 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", h)]
                    for row in body:
                        for j, h in columns:
                            value = row[j] if j < len(row) else ""
                            if value.strip():
                                key = (h.replace("-", ""), "lab.csv")
                                tables.setdefault(key, (["date", "lab_name", "lab_value", "lab_unit"], []))[1].append(
                                    [h, row[0], value, row[1] if len(row) > 1 else ""])
                elif f.name == "medication_courses.csv" and {"medication", "start", "end", "instructions"} <= set(header):
                    if "medication" in exclude:
                        skipped += 1
                        continue
                    col = {h: j for j, h in enumerate(header)}
                    for row in body:
                        cell = lambda h: row[col[h]].strip() if h in col and col[h] < len(row) else ""
                        day = cell("start").replace("-", "")
                        day = day if re.fullmatch(r"\d{8}", day) else start
                        span = f"{cell('start')}~{cell('end')}" if cell("end") and cell("end") != cell("start") else cell("start")
                        instruction = " | ".join(x for x in [cell("instructions"), f"투약 기간 {span}"] if x)
                        tables.setdefault((day, "medication.csv"), (["date", "medication", "instruction"], []))[1].append(
                            [cell("start"), cell("medication"), instruction])
                elif f.name == DX_FILE and "first_date" in header:
                    j = header.index("first_date")
                    for row in body:
                        day = (row[j] if j < len(row) else "").replace("-", "")
                        day = day if re.fullmatch(r"\d{8}", day) else start
                        tables.setdefault((day, "diagnosis.csv"), (header, []))[1].append(row)
                else:
                    name = (_UNSAFE.sub("_", f.stem).strip("_") or "table") + ".csv"
                    tables.setdefault((start, name), (header, []))[1].extend(body)
            else:
                skipped += 1
        after = sum(len(p) for v in texts.values() for p in v) + sum(len(csv_text(h, r)) for h, r in tables.values())
        m = EP_RE.match(episode.name)
        per_episode.append({"no": episode.name.split("_")[0] if m else "-", "kind": m.group(1) if m else "-",
                            "chars": after - before})

    dest.mkdir(parents=True, exist_ok=False)
    n_files = total = 0
    by_kind = defaultdict(lambda: [0, 0])                    # kind -> [files, chars]
    for (day, name), pieces in sorted(texts.items()):
        (dest / day).mkdir(exist_ok=True)
        text = "\n\n".join(pieces).rstrip() + "\n"
        (dest / day / name).write_text(text, encoding="utf-8")
        n_files, total = n_files + 1, total + len(text)
        by_kind[kind_of.get(name, name[:-4])][0] += 1
        by_kind[kind_of.get(name, name[:-4])][1] += len(text)
    for (day, name), (header, rows) in sorted(tables.items()):
        (dest / day).mkdir(exist_ok=True)
        text = csv_text(header, rows)
        (dest / day / name).write_text(text, encoding="utf-8")
        n_files, total = n_files + 1, total + len(text)
        by_kind[kind_of.get(name, name[:-4])][0] += 1
        by_kind[kind_of.get(name, name[:-4])][1] += len(text)
    return {"episodes": per_episode, "days": len({d for d, _ in list(texts) + list(tables)}), "files": n_files,
            "chars": total, "skipped": skipped,
            "kinds": sorted(((k, n, c) for k, (n, c) in by_kind.items()), key=lambda x: -x[2])}


def size_table(episodes: list[dict]) -> str:
    """Per-episode sizes with the running total of the most recent episodes (what --episodes last:N would give)."""
    tail, total = [], 0
    for e in reversed(episodes):
        total += e["chars"]
        tail.append(total)
    tail.reverse()
    n = len(episodes)
    rows = [f"  {e['no']:<5} {e['kind']:<4} {e['chars']:>9,}자   last:{n - i:<3} {tail[i]:>9,}자" for i, e in enumerate(episodes)]
    return "\n".join(["  번호  종류   글자 수       이 에피소드부터 끝까지 (오래된 것부터)"] + rows)


def kind_table(kinds: list[tuple[str, int, int]]) -> str:
    rows = [f"  {k:<28} {n:>5}개 {c:>9,}자" for k, n, c in kinds]
    return "\n".join(["  기록 종류 (--exclude 에 쓰는 이름)   파일   글자 수 (큰 것부터)"] + rows)


# ---------------------------------------------------------------------------------------------------
# 2. the private copy of the pipeline
# ---------------------------------------------------------------------------------------------------
def copy_code(mirror: Path) -> None:
    """Copy the code that resolves its data and output folders from its own location; link what is only read."""
    def ignore(_, names):
        return [n for n in names if n in CODE_SKIP_DIRS]

    if (mirror / "modules").exists():
        for path in sorted((mirror / "modules").rglob("*"), reverse=True):   # code only; outputs stay
            if path.is_file() and "output" not in path.relative_to(mirror).parts:
                path.unlink()
    shutil.copytree(REPO / "modules", mirror / "modules", ignore=ignore, dirs_exist_ok=True)
    # Prompt assets kept as loose files right inside an output folder (the narrative style example): the run folders
    # next to them are other cases' outputs and stay behind.
    for out in (REPO / "modules").glob("*/output"):
        for asset in out.iterdir():
            if asset.is_file():
                target = mirror / asset.relative_to(REPO)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(asset, target)
    (mirror / "reports").mkdir(exist_ok=True)
    for name in ("build_report.py", "render_report.py"):
        shutil.copy2(REPO / "reports" / name, mirror / "reports" / name)
    shutil.copy2(REPO / "schema.py", mirror / "schema.py")
    for name in ("data_prep", "normalization"):                               # read-only reference data and helpers
        if not (mirror / name).exists() and (REPO / name).exists():
            (mirror / name).symlink_to(REPO / name)
    # embeddings/: the caches keyed by diagnosis name or holding public documents are shared with the repository;
    # the cache of translated record text is this copy's own.
    (mirror / "embeddings").mkdir(exist_ok=True)
    (mirror / "embeddings" / PATIENT_TEXT_CACHE).mkdir(exist_ok=True)
    if (REPO / "embeddings").exists():
        for child in (REPO / "embeddings").iterdir():
            link = mirror / "embeddings" / child.name
            if child.name != PATIENT_TEXT_CACHE and not link.exists():
                link.symlink_to(child)
    for sub in ("pending_diag/data", "pending_diag/ddx_vignette", "reports/narrative_in", "reports/data"):
        (mirror / sub).mkdir(parents=True, exist_ok=True)
    (mirror / "CODE_COPIED_AT.txt").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + f" from {REPO}\n", encoding="utf-8")


# ---------------------------------------------------------------------------------------------------
# 3. cases and steps
# ---------------------------------------------------------------------------------------------------
def read_cases(work: Path) -> list[list[str]]:
    path = work / "cases.tsv"
    if not path.exists():
        return []
    return [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]


def case_id(work: Path, source: Path, vignette: Path, select: str, forced: str | None) -> tuple[str, bool]:
    """(id, already registered). The same folder + vignette + episode choice gets its earlier id back."""
    cases = read_cases(work)
    key = [str(source), str(vignette), select]
    for row in cases:
        if row[1:4] == key and (forced is None or row[0] == forced):
            return row[0], True
    used = {row[0] for row in cases}
    if forced:
        if forced in used:
            die(f"--id {forced} 는 다른 입력에 이미 쓰였습니다 (cases.tsv)")
        new = forced
    else:
        n = 1
        while f"RP{n:03d}" in used:
            n += 1
        new = f"RP{n:03d}"
    with (work / "cases.tsv").open("a", encoding="utf-8") as handle:
        if not cases:
            handle.write("# case_id\tpatient_folder\tvignette\tepisodes   (경로가 들어 있음 — 공유 금지)\n")
        handle.write("\t".join([new, *key]) + "\n")
    return new, False


def step_env(args, mirror: Path) -> dict:
    env = {k: v for k, v in os.environ.items()
           if k.lower() not in ("http_proxy", "https_proxy", "all_proxy") and not k.startswith("LANGFUSE_")}
    env.update({
        "LLM_BACKEND": "gpu200", "QWEN38_GPU200_URL": args.llm_url, "QWEN38_GPU200_MODEL": args.llm_model,
        "QWEN38_GPU200_API_KEY": args.llm_key, "QWEN38_GPU200_CONCURRENCY": str(args.concurrency),
        "QWEN38_GPU200_CONTEXT": str(args.context), "LLM_THINKING_KWARG": args.thinking_kwarg,
        "QWEN38_GPU200_MIN_INTERVAL": str(args.min_interval),
        "LLM_FORCE_TEMPERATURE": "" if args.force_temperature is None else str(args.force_temperature),
        "LLM_JSON_IN_PROMPT": "1" if args.json_in_prompt else "",
        **({"LLM_THINKING": "on", "LLM_FORCE_THINKING": "1"} if args.thinking_all or args.medium_then_off else {}),
        # medium everywhere; an empty or cut answer goes once more with thinking off (throttle), not ThinkingFallback's
        # thinking-on retry, which LLM_FALLBACK_EFFORT="" turns off
        **({"LLM_REASONING_EFFORT": "medium", "LLM_FORCE_EFFORT": "medium", "LLM_THINKING_FALLBACK_OFF": "1",
            "LLM_FALLBACK_EFFORT": ""} if args.medium_then_off else {}),
        # 12-08 DeepSeek: thinking 이 32768 을 추론에 다 써서 M1 이 LengthFinishReasonError → 하한 65536,
        # --off-on-length 면 그래도 비거나 잘린 답만 thinking 끔으로 1회 재요청 (effort 는 서버 기본 그대로)
        **({"LLM_THINKING_MIN_TOKENS": "65536"} if args.thinking_all and not args.medium_then_off else {}),
        **({"LLM_THINKING_FALLBACK_OFF": "1", "LLM_FALLBACK_EFFORT": ""} if args.off_on_length else {}),
        "MODULE3_VERIFIER": "whole_record", "MODULE3_STANDARD_NAME": "on", "MODULE3_CASE_PROFILES": "off",
        "NARRATIVE_REPORTS_DIR": str(mirror / "reports" / "narrative_in"),
        "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": "",
        # Tracing off: prompts carry the record, and a trace would leave this machine.
        "LANGFUSE_TRACING_ENABLED": "false", "LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": "",
    })
    if args.chunked:
        env["LONG_RECORD_CHUNK_CHARS"] = str(args.chunk_chars)
    if args.min_interval:
        # 12-08: 속도 한도가 있는 서버(DeepSeek)에선 --concurrency 를 전송 계층에서 강제 (조각 스레드·반복 판정이 상한을 넘던 것)
        env["LLM_MAX_INFLIGHT"] = str(args.concurrency)
    return env


def llm_models(url: str, key: str) -> dict | None:
    """The host's model list, None when it does not answer: a step started against a dead host fails request by
    request instead. vLLM puts each model's max_model_len in it."""
    request = urllib.request.Request(url.rstrip("/") + "/models", headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=15) as reply:
            return json.loads(reply.read()) if reply.status == 200 else None
    except (OSError, ValueError):
        return None


def resolve_llm(args) -> None:
    """--llm-env: the URL, model and key come from that file's <prefix>_API_BASE, _MODEL, _API_KEY (a URL or model
    given on the command line wins). The key is only handed to the steps through their environment, never printed."""
    if args.llm_env:
        from dotenv import dotenv_values
        if not args.llm_env.is_file():
            die(f"--llm-env 파일이 없습니다: {args.llm_env}")
        values, prefix = dotenv_values(args.llm_env), args.llm_prefix
        var = args.llm_key_var or f"{prefix}_API_KEY"
        if not values.get(var):
            die(f"{args.llm_env} 에 {var} 값이 없습니다. 키가 든 변수 이름을 --llm-key-var 로 지정하세요")
        args.llm_key = values[var]
        args.llm_url = args.llm_url or values.get(f"{prefix}_API_BASE")
        args.llm_model = args.llm_model or values.get(f"{prefix}_MODEL")
        if not args.llm_url or not args.llm_model:
            die(f"{args.llm_env} 에 {prefix}_API_BASE / {prefix}_MODEL 이 없습니다. --llm-url / --llm-model 로 지정하세요")
    args.llm_url = args.llm_url or "http://gpu201.mi2rl.co:8005/v1"
    args.llm_model = args.llm_model or "Qwen/Qwen3.8-27B"
    args.llm_key = args.llm_key or "infer"


def run_logged(command: list[str], log: Path, mirror: Path, env: dict, append: bool = False) -> int:
    with log.open("a" if append else "w", encoding="utf-8") as handle:
        return subprocess.run(command, cwd=mirror, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode


def error_kinds(log: Path) -> str:
    """The exception class names in a log — names only, never the messages (they may quote the record)."""
    if not log.exists():
        return ""
    names = re.findall(r"^(?:[\w.]+\.)?(\w*(?:Error|Exception|Timeout|Interrupt))\b", log.read_text(encoding="utf-8", errors="replace"), re.M)
    counts = defaultdict(int)
    for name in names:
        counts[name] += 1
    return ", ".join(f"{k}×{v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:6])


def newest(folder: Path, pattern: str) -> Path | None:
    found = sorted(folder.glob(pattern))
    return found[-1] if found else None


def do_step(step: str, cid: str, mirror: Path, logs: Path, env: dict, chunked: bool = False) -> tuple[bool, str]:
    """Run one step. Returns (ok, a note of counts for the screen). chunked: Module 3, the narrative and the link
    step go through modules/longrecord, which reads a record longer than one part part by part."""
    py = str(PYTHON)
    log = logs / f"{step}.log"
    if step in ("m1", "m2", "m3"):
        n = step[1]
        command = [py, "-m", "modules.longrecord.run", "m3", cid] if chunked and n == "3" else \
            [py, "-m", f"modules.module{n}_deterministic.run", cid]
        rc = run_logged(command, log, mirror, env)
        out = newest(mirror / "modules" / f"module{n}_deterministic" / "output", f"{cid}_*")
        final = {"1": "05_final_ddx_list.json", "2": None, "3": "03_final_ddx_list.json"}[n]
        ok = rc == 0 and out is not None and (final is None or (out / final).exists())
        if n == "3":
            ok = ok and "Run directory:" in log.read_text(encoding="utf-8", errors="replace")
        if n == "3" and ok and (out / "06_verification_log.json").exists():
            # A host that goes away mid-step leaves criteria unjudged while the step itself ends normally.
            rows = [r for c in json.loads((out / "06_verification_log.json").read_text(encoding="utf-8")) for r in c.get("rows") or []]
            failed = sum(bool(r.get("run_errors")) for r in rows)
            lost = sum(any("connection" in e.lower() for e in r.get("run_errors") or []) for r in rows)
            note = f"기준 {len(rows)}개, 요청 오류가 있었던 기준 {failed}개 (서버 연결 실패 {lost}개)"
            if rows and lost * 10 >= len(rows):
                return False, note + " — 서버 연결 실패가 기준의 10% 이상이라 실패로 처리합니다. 서버를 확인한 뒤 다시 실행하세요"
            return ok, note
        return ok, ""
    if step == "report":
        rc = run_logged([py, "reports/build_report.py", cid, REPORT_TAG], log, mirror, env)
        if rc == 0:
            rc = run_logged([py, "reports/render_report.py", cid, REPORT_TAG], log, mirror, env, append=True)
        html = mirror / "reports" / f"{cid}_pipeline_report_{REPORT_TAG}.html"
        if rc != 0 or not html.exists():
            return False, ""
        for old in (mirror / "reports" / "narrative_in").glob(f"{cid}_pipeline_report*.html"):
            old.unlink()
        shutil.copy2(html, mirror / "reports" / "narrative_in" / html.name)
        for old in (mirror / "modules" / "narrative" / "output" / "inputs_v2").glob(f"{cid}_input.*"):
            old.unlink()
        return True, ""
    if step == "narrative":
        command = [py, "-m", "modules.longrecord.run", "narrative", cid, "--keep-flagged"] if chunked else [py, "-c", NARRATIVE_CODE, cid]
        rc = run_logged(command, log, mirror, env)
        run = newest(mirror / "modules" / "narrative" / "output" / "v2", f"{cid}_*")
        return rc == 0 and run is not None and (run / "08_narrative_run1.md").exists(), ""
    if step == "link":
        command = [py, "-m", "modules.longrecord.run", "link", cid] if chunked else [py, "-m", "modules.narrative_link.run", cid]
        rc = run_logged(command, log, mirror, env)
        rc2 = run_logged(command, logs / "link_pass2.log", mirror, env)
        note = mirror / "modules" / "narrative_link" / "output" / "final" / cid / "note.html"
        text = (logs / "link_pass2.log").read_text(encoding="utf-8", errors="replace") if (logs / "link_pass2.log").exists() else ""
        counts = []
        m = re.search(r'"facts": (\d+), "facts_with_sentence": (\d+).*?"model_errors": (\d+)', text)
        if m:
            counts.append(f"사실 소견 {m.group(1)}개 중 기록 문장 붙음 {m.group(2)}개, 모델 오류 {m.group(3)}")
        m = re.search(r": (\d+) lines, (\d+) footnotes, (\d+) criterion tags", text)
        if m:
            counts.append(f"노트 {m.group(1)}줄, 각주 {m.group(2)}개, 기준 표시 {m.group(3)}개")
        return rc == 0 and rc2 == 0 and note.exists(), "; ".join(counts)
    raise ValueError(step)


def main() -> None:
    ap = argparse.ArgumentParser(description="실환자 압축 에피소드 + vignette → Module 1~3 → 리포트 → DDx Narrative v2.9 → narrative_link")
    ap.add_argument("--patient-dir", required=True, type=Path, help="build_episodes.py 출력의 환자 폴더(E###_… 들이 든 폴더) 또는 에피소드 폴더 하나")
    ap.add_argument("--vignette", required=True, type=Path, help="그 환자의 clinical vignette .md 경로")
    ap.add_argument("--work", required=True, type=Path, help="작업 루트 (이 저장소 밖). 스테이징·모든 출력·로그가 여기에만 쌓임")
    ap.add_argument("--episodes", default="all", help="환자 폴더일 때 쓸 에피소드: all(기본) | last | last_adm | last:N | E003,E005")
    ap.add_argument("--id", help="케이스 ID (기본: RP001 부터 자동)")
    ap.add_argument("--include-diagnoses", action="store_true", help="diagnoses.csv 도 기록에 넣음 (기본 제외: 주진단·퇴원 진단이 들어 있음)")
    ap.add_argument("--exclude", nargs="*", default=[], help="빼고 싶은 종류 (예: discharge_summary er_discharge_summary lab medication)")
    ap.add_argument("--stage-only", action="store_true", help="스테이징과 크기 점검까지만 하고 멈춤")
    ap.add_argument("--force", action="store_true", help="기록이 한도보다 커도 원래 코드로 진행")
    ap.add_argument("--chunked", action="store_true",
                    help="긴 기록용: 기록 전체를 읽는 단계(Module 3 기준 판정, 서술, 연결)가 기록을 10만 자 단위로 나눠 읽음 (modules/longrecord)")
    ap.add_argument("--chunk-chars", type=int, default=100_000, help="--chunked 에서 한 번에 읽는 글자 수 (기본 100000)")
    ap.add_argument("--check", action="store_true",
                    help="단계를 돌리지 않고 점검만: LLM 서버 응답, 조각별 토큰 수, Module 3·줄 선별의 요청 오류 개수 (개수만 출력)")
    ap.add_argument("--from", dest="from_step", choices=STEPS, help="이 단계부터 다시 실행 (그 앞 단계의 결과는 그대로 씀)")
    ap.add_argument("--refresh-code", action="store_true", help="작업 루트의 파이프라인 코드 사본을 저장소 최신 코드로 다시 복사")
    ap.add_argument("--llm-url", help="기본 http://gpu201.mi2rl.co:8005/v1 (--llm-env 를 주면 그 파일의 <prefix>_API_BASE)")
    ap.add_argument("--llm-model", help="기본 Qwen/Qwen3.8-27B (--llm-env 를 주면 그 파일의 <prefix>_MODEL)")
    ap.add_argument("--llm-key", help="기본 infer. 비밀 키는 이 옵션 대신 --llm-env 로 (명령줄에 남지 않게)")
    ap.add_argument("--llm-env", type=Path, help="URL·모델·키를 읽을 .env 파일 (예: DeepSeek 키가 든 파일). 키는 화면·로그에 찍지 않음")
    ap.add_argument("--llm-prefix", default="DeepSeek", help="--llm-env 에서 읽을 변수 앞부분: <prefix>_API_BASE, _MODEL, _API_KEY (기본 DeepSeek)")
    ap.add_argument("--llm-key-var", help="키 변수 이름이 <prefix>_API_KEY 가 아닐 때 그 이름")
    ap.add_argument("--context", type=int, help="서버 입력 한도(토큰). 기본: 서버 /models 의 max_model_len, 없으면 98304")
    ap.add_argument("--thinking-all", action="store_true",
                    help="모든 호출 thinking 켬: 원래 끄고 부르는 단계(Module 1~3, 기준 판정, 근거 1차 확인, 줄 선별, 연결)까지. "
                         "출력 한도를 65536 토큰 이상으로 올림 (12-08, DeepSeek 이 32768 을 추론에 다 씀)")
    ap.add_argument("--off-on-length", action="store_true",
                    help="--thinking-all 과 함께: thinking 답이 비거나 출력 한도에서 잘리면 그 호출만 thinking 끔으로 1회 재요청")
    ap.add_argument("--m3-thinking-off", action="store_true",
                    help="Module 3 단계만 원래 Qwen 런 설정(thinking 끔)으로. 다른 단계는 --medium-then-off·--thinking-all 그대로")
    ap.add_argument("--link-thinking-off", action="store_true",
                    help="narrative_link 단계만 원래 Qwen 런 설정(thinking 끔)으로 (12-10 DeepSeek: 동시 1개에 thinking 켬이면 link 가 14시간+)")
    ap.add_argument("--medium-then-off", action="store_true",
                    help="모든 호출 thinking 켬·reasoning_effort medium, 답이 비거나 출력 한도에서 잘리면 thinking 끔으로 1회 재요청")
    ap.add_argument("--thinking-kwarg", default="", help="모델이 thinking 켜고 끄기를 enable_thinking 이 아닌 이름으로 읽을 때 그 이름 (DeepSeek: thinking)")
    ap.add_argument("--force-temperature", type=float,
                    help="모든 요청의 temperature 를 이 값으로 (DeepSeek 서버는 0 만 받음). 같은 요청이 다시 가면 프롬프트 끝에 (attempt n) 을 붙임")
    ap.add_argument("--json-in-prompt", action="store_true",
                    help="JSON 형식 지정(response_format)을 못 받는 서버용: 스키마를 프롬프트에 넣고 답에서 JSON 만 꺼냄")
    ap.add_argument("--min-interval", type=float, default=0.0, help="요청 사이 최소 간격(초). 요청 속도 한도가 있는 서버용 (probe_llm.py 가 권하는 값)")
    ap.add_argument("--concurrency", type=int, default=8, help="LLM 서버에 동시에 보내는 요청 수 상한 (기본 8)")
    args = ap.parse_args()
    resolve_llm(args)

    source, vignette, work = args.patient_dir.resolve(), args.vignette.resolve(), args.work.resolve()
    if not source.is_dir():
        die("--patient-dir 가 폴더가 아닙니다")
    if not vignette.is_file():
        die("--vignette 파일이 없습니다")
    if work == REPO or REPO in work.parents:
        die("--work 는 이 저장소 밖이어야 합니다 (환자 자료가 저장소에 남지 않게)")
    if work == source or source in work.parents or work in source.parents:
        die("--work 는 환자 폴더 안이거나 그 상위 폴더일 수 없습니다")
    if not os.access(PYTHON, os.X_OK):
        die(f"{PYTHON} 를 실행할 수 없습니다. 저장소에서 'pip install uv && uv python install 3.14' 후 다시 실행하세요")

    work.mkdir(parents=True, exist_ok=True)
    mirror = work / "pipeline"
    if args.refresh_code or not (mirror / "CODE_COPIED_AT.txt").exists() \
            or (args.chunked and not (mirror / "modules" / "longrecord" / "run.py").exists()) \
            or (args.check and not (mirror / "modules" / "longrecord" / "check.py").exists()):
        copy_code(mirror)
        print(f"파이프라인 코드 사본: {mirror}", flush=True)

    choice = args.episodes + (" exclude=" + ",".join(sorted(set(args.exclude))) if args.exclude else "") \
        + (" +diagnoses" if args.include_diagnoses else "")
    cid, known = case_id(work, source, vignette, choice, args.id)
    logs = work / "logs" / cid
    logs.mkdir(parents=True, exist_ok=True)
    data = mirror / "pending_diag" / "data" / cid
    stats_path = logs / "stage_counts.txt"

    if not data.exists():
        chosen, found = episode_dirs(source, args.episodes)
        stats = stage(chosen, data, args.include_diagnoses, set(args.exclude))
        if stats["files"] == 0:
            shutil.rmtree(data)
            die("스테이징된 파일이 없습니다. 폴더가 build_episodes.py 출력(md·csv)인지 확인하세요")
        lines = [f"케이스 {cid}: 에피소드 {len(chosen)}개 사용 (폴더에 {len(found)}개), 날짜 폴더 {stats['days']}개, "
                 f"파일 {stats['files']}개, {stats['chars']:,}자 (제외한 파일 {stats['skipped']}개)",
                 size_table(stats["episodes"]),
                 kind_table(stats["kinds"])]
        stats_path.write_text("\n".join(lines) + f"\nchars={stats['chars']}\n", encoding="utf-8")
        print("\n".join(lines), flush=True)
    else:
        print(f"케이스 {cid}: 이미 스테이징됨 — 이어서 실행 (새로 스테이징하려면 다른 --id 나 다른 --work)", flush=True)
        if stats_path.exists():
            print("\n".join(l for l in stats_path.read_text(encoding="utf-8").splitlines() if not l.startswith("chars=")), flush=True)
    target = mirror / "pending_diag" / "ddx_vignette" / f"{cid}_ddx_vignette_v1.md"
    if not target.exists():
        shutil.copy2(vignette, target)

    chars = int(re.search(r"chars=(\d+)", stats_path.read_text(encoding="utf-8")).group(1)) if stats_path.exists() else 0
    vignette_chars = len(target.read_text(encoding="utf-8", errors="replace"))
    print(f"기록 {chars:,}자 (한도 {RECORD_CHAR_LIMIT:,}자), vignette {vignette_chars:,}자", flush=True)
    if chars > RECORD_CHAR_LIMIT and not args.force and not args.chunked:
        print("기록이 기준 판정·서술 단계가 한 번에 읽을 수 있는 한도를 넘습니다. LLM 요청은 아직 하나도 보내지 않았습니다.\n"
              "  - 에피소드를 줄이려면: --episodes last_adm (마지막 입원만) | last:N (최근 N개, 위 표의 last:N 열이 그때의 글자 수) | E003,E005 (번호 지정)\n"
              "  - 일부 종류를 빼려면: --exclude <종류…> (위 종류 표의 이름)\n"
              "  - 기록을 줄이지 않고 나눠 읽게 하려면: --chunked (기록 전체를 읽는 단계가 10만 자 단위로 나눠 읽음. 같은 케이스 ID 로 이어짐)\n"
              "  - 원래 코드 그대로 진행하려면: --force (Module 3 은 문서 단위 방식으로 바뀌고, 서술·연결 단계는 실패할 수 있음)\n"
              "다른 선택으로 다시 실행하면 새 케이스 ID 가 붙습니다.", flush=True)
        sys.exit(2)
    if args.stage_only:
        return

    models = llm_models(args.llm_url, args.llm_key)
    if args.context is None:
        lengths = [m.get("max_model_len") for m in (models or {}).get("data", []) if m.get("id") == args.llm_model]
        args.context = lengths[0] if lengths and lengths[0] else 98304
    env = step_env(args, mirror)
    if args.check:
        sys.exit(subprocess.run([str(PYTHON), "-m", "modules.longrecord.check", cid], cwd=mirror, env=env).returncode)
    if models is None:
        die(f"LLM 서버 {args.llm_url} 가 응답하지 않습니다. 단계는 시작하지 않았습니다. 서버를 확인하거나 --llm-url 로 다른 서버를 지정하세요")
    steps = STEPS
    if args.from_step:
        for step in STEPS[STEPS.index(args.from_step):]:
            (logs / f"{step}.done").unlink(missing_ok=True)
    print(f"LLM {args.llm_url} ({args.llm_model}), 입력 한도 {args.context:,} 토큰, 동시 요청 상한 {args.concurrency}"
          + (f", thinking 스위치 {args.thinking_kwarg}" if args.thinking_kwarg else "")
          + (f", 요청 간격 {args.min_interval}초" if args.min_interval else "")
          + (f", temperature {args.force_temperature} 고정" if args.force_temperature is not None else "")
          + (", JSON 은 프롬프트로" if args.json_in_prompt else "") + (", thinking 전부 켬 (출력 하한 65536)" if args.thinking_all and not args.medium_then_off else "")
          + (", 빈 답·잘림만 thinking 끔으로 1회" if args.off_on_length else "")
          + (", thinking 전부 medium, 빈 답·잘림은 끔으로 재요청" if args.medium_then_off else "")
          + (" (thinking 끄는 단계: " + ", ".join(s for s, on in (("M3", args.m3_thinking_off), ("link", args.link_thinking_off)) if on) + ")"
             if args.m3_thinking_off or args.link_thinking_off else "")
          + f". 단계별 로그: {logs}/ (환자 내용 포함 — 공유 금지)", flush=True)
    for step in steps:
        done = logs / f"{step}.done"
        if done.exists():
            print(f"[{cid}] {step:<9} 이미 끝남 — 건너뜀", flush=True)
            continue
        started = time.time()
        print(f"[{cid}] {step:<9} 시작 {time.strftime('%m-%d %H:%M:%S')}", flush=True)
        # --m3-thinking-off (12-08): M3 는 호출 수가 가장 많아 medium 이면 몇 배로 늘어난다 → 원래 Qwen 런처럼 thinking 변수를 빼고 돌린다
        off = (step == "m3" and args.m3_thinking_off) or (step == "link" and args.link_thinking_off)
        env_this_step = {k: v for k, v in env.items() if k not in M3_THINKING_VARS} if off else env
        ok, note = do_step(step, cid, mirror, logs, env_this_step, args.chunked)
        minutes = (time.time() - started) / 60
        if not ok:
            kinds = error_kinds(logs / f"{step}.log")
            print(f"[{cid}] {step:<9} 실패 ({minutes:.1f}분)" + (f" — {note}" if note else "")
                  + (f" — 로그의 오류 종류: {kinds}" if kinds else ""), flush=True)
            print(f"  로그: {logs / (step + '.log')}  (환자 내용이 들어 있을 수 있음)\n"
                  f"  고친 뒤 같은 명령을 다시 실행하면 이 단계부터 이어집니다.", flush=True)
            sys.exit(1)
        done.write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n", encoding="utf-8")
        print(f"[{cid}] {step:<9} 끝 ({minutes:.1f}분)" + (f" — {note}" if note else ""), flush=True)

    final = mirror / "modules" / "narrative_link" / "output" / "final" / cid
    print(f"\n완료: {cid}\n"
          f"  연결된 노트   {final / 'note.html'}\n"
          f"  기록 보기     {final / 'record.html'}\n"
          f"  파이프라인 리포트 {mirror / 'reports' / f'{cid}_pipeline_report_{REPORT_TAG}.html'}", flush=True)


if __name__ == "__main__":
    main()
