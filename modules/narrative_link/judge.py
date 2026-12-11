import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

from modules.module3_evidence import llm_call as package_call
from modules.module3_evidence import record_judge as rj

from . import criteria_link as cl
from . import llm, recite

# Input: the diagnoses a patient's v2.9 note ranks (criteria_link.note_diagnoses) and the criteria of the candidates
# behind them as the Narrative input holds them (modules/narrative/output/inputs_v2/<PID>_input.json). Output:
# output/judgement/<PID>.json — per candidate the rows of modules/module3_evidence/record_judge.judge_candidate (each
# criterion judged against the whole record in two runs, verbatim quote check, counter-evidence check of a
# decline-deciding refutation) — with one file per candidate under output/judgement/<PID>/ as it finishes, so a
# second run judges only what is missing. Algorithm: nothing of its own beyond two arrangements. The requests are
# admitted by this folder's gate (llm.Slots) in place of the evidence package's, so that every request of a run
# shares one count. And a candidate with more than SPLIT_OVER criteria is judged in parts of at most PART criteria:
# one request for all of them outruns the answer budget (74 criteria in one request had not returned after two hours).
# When Module 3 itself writes these rows (the evidence package connected to its graph), this file is the one place to
# read them from instead of judging again: criteria_link needs nothing but output/judgement/<PID>.json.

OUT = recite.OUT / "judgement"
WORKERS = 8  # candidates side by side; each sends its two runs together
SPLIT_OVER, PART = 40, 30


def candidates(pid: str) -> list[dict]:
    """The candidates behind the note's ranked diagnoses that have criteria, each once."""
    inp = json.loads((recite.INPUTS / f"{pid}_input.json").read_text(encoding="utf-8"))
    lines, _ = recite.read_note(recite.V2 / recite.RUNS[pid] / "08_narrative_run1.md")
    ranking = json.loads((recite.V2 / recite.RUNS[pid] / "02_reason_run1.json").read_text(encoding="utf-8"))["reasoning"]["ranking"]
    seen = {}
    for d in cl.note_diagnoses(inp, lines, ranking):
        for c in d["cands"]:
            if c["criteria"]:
                seen.setdefault(c["id"], c)
    return list(seen.values())


def judge(pid: str) -> None:
    folder = OUT / pid
    folder.mkdir(parents=True, exist_ok=True)
    documents = rj.documents_of(pid)
    todo = candidates(pid)
    print(f"{pid}: {len(todo)} candidates, {sum(len(c['criteria']) for c in todo)} criteria", flush=True)

    def one(c: dict) -> dict:
        path = folder / f'{c["id"]}.json'
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        started = time.time()
        criteria = [{"text": x["text"], "category": x["category"], "scope": x["scope"] or "whole"} for x in c["criteria"]]
        parts = [criteria[i:i + PART] for i in range(0, len(criteria), PART)] if len(criteria) > SPLIT_OVER else [criteria]
        try:
            with ThreadPoolExecutor(len(parts)) as pool:
                rows = [r for part in pool.map(lambda part: rj.judge_candidate(c["name"], part, documents), parts) for r in part]
        except Exception as exc:  # noqa: BLE001 — one failed candidate must not sink the patient; it is judged on the next run
            print(f'  {pid} {c["id"]} {c["name"][:40]} — ERROR {str(exc)[:160]}', flush=True)
            return {"id": c["id"], "name": c["name"], "error": str(exc)[:300], "rows": []}
        result = {"id": c["id"], "name": c["name"], "seconds": round(time.time() - started), "rows": rows}
        path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        states = {}
        for r in rows:
            states[r["detail"]] = states.get(r["detail"], 0) + 1
        print(f'  {pid} {c["id"]} {c["name"][:40]} — {len(rows)} criteria in {result["seconds"]}s {states}', flush=True)
        return result

    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(one, todo))
    done = [r for r in results if "error" not in r]
    (OUT / f"{pid}.json").write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{pid}: judged {len(done)} of {len(todo)} candidates", flush=True)


def use_own_gate() -> None:
    """Let llm.Slots admit the evidence package's requests: its own gate is switched off and every structured call
    is wrapped so that it takes one of our slots for as long as it runs."""
    package_call.wait_turn = lambda: None
    build = rj.structured

    def gated(model_cls, max_tokens):
        invoke = build(model_cls, max_tokens)

        def call(prompt):
            llm.slots.acquire()
            try:
                return invoke(prompt)
            finally:
                llm.slots.release()

        return call

    rj.structured = gated


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge the criteria of the notes' ranked diagnoses against the whole record")
    parser.add_argument("patients", nargs="+")
    args = parser.parse_args()
    use_own_gate()
    with ThreadPoolExecutor(len(args.patients)) as pool:
        list(pool.map(judge, args.patients))


if __name__ == "__main__":
    main()
