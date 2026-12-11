import argparse
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from modules.backends import ACTIVE, BACKENDS
from modules.module3_evidence import record_judge as rj
from modules.narrative.input_v2 import count_tokens

from .chunks import CHUNK_CHARS, split_documents
from .condense import OUT, numbered_parts

# Input: a case id whose record is staged under pending_diag/data and, when they exist, its latest Module 3 run
# directory and the reader's saved answers (output/<PID>/parts). Output: counts printed to the screen and nothing
# else — never a line of the record, a criterion or an error message, since those can quote the patient.
# Algorithm: (1) asks the LLM host for its model list and a token count, to tell a dead host from a bad request (a host
# without vLLM's root /tokenize, such as the DeepSeek one behind nginx, is counted by its /v1/tokenize or else by the
# prompt_tokens of a 1-token answer, one request at a time and paced when the host is rate-limited);
# (2) splits the record as the judge and the reader do and counts each part's tokens on the host, marking a part
# whose judge request (part + rules and criteria + the judge's answer budget) or reader request would pass the
# host's context; (3) counts the criterion rows of the latest Module 3 run that carry a run error, by kind of error;
# (4) counts the reader answers that are errors, by exception class.

JUDGE_OVERHEAD = 4000  # tokens of rules (about 1,000) and one diagnosis's criteria around the record in a judge request
READER_ROOM = 16384  # output tokens a reader request should still have after its prompt


def _kind(message: str) -> str:
    m = message.lower()
    if "validation error for" in m:  # pydantic: input_value 에 기록 낱말(connection·timeout 등)이 섞일 수 있어 먼저 가름
        return _json_kind(m)
    for kind, words in (("서버 연결 실패", ("connection",)), ("입력이 서버 한도 초과", ("context length", "error code: 400")),
                        ("시간 초과", ("timed out", "timeout")), ("출력 한도에서 잘림", ("finish_reason=length",)),
                        ("해당 기준에 답 없음", ("gave no answer",)),
                        # 12-08: DeepSeek 런의 '기타' 262건을 가르기 위해 추가 (이름만 셈, 메시지는 출력하지 않음)
                        ("요청 속도 한도(429)", ("error code: 429", "rate limit", "ratelimit", "too many requests")),
                        ("서버 내부 오류(5xx)", ("error code: 500", "error code: 502", "error code: 503", "error code: 504",
                                               "internal server error", "bad gateway", "service unavailable")),
                        ("JSON 기타 문법·형식", ("json", "expecting", "validation", "schema", "parse"))):
        if any(w in m for w in words):
            if kind == "JSON 기타 문법·형식":
                return _json_kind(m)
            return kind
    return "기타"


def _json_kind(m: str) -> str:
    """12-08: pydantic 메시지의 유형 낱말로 JSON 오류를 나눈다 (input_value 는 보지 않음)."""
    if "eof while parsing a value at line 1 column 0" in m:
        return "JSON: 빈 답"
    if "eof while parsing" in m:
        return "JSON: 중간에 잘림"
    if "expected value at line 1 column 1" in m or "expecting value: line 1 column 1" in m:
        return "JSON: JSON 이 아닌 답"
    if "type=literal_error" in m or "type=enum" in m:
        return "JSON: 허용되지 않는 낱말"
    if "type=missing" in m:
        return "JSON: 필드 누락"
    if "type=json_invalid" in m:
        return "JSON: 기타 문법"
    found = re.search(r"type=(\w+)", m)
    return f"JSON: 형식({found.group(1)})" if found else "JSON: 기타"


def tokens(text: str) -> int | None:
    n = count_tokens(text)
    if n is not None:
        return n
    h = BACKENDS[ACTIVE]
    base, auth = h.base_url.rstrip("/"), {"Authorization": f"Bearer {h.api_key}"}
    for _ in range(5):  # a rate-limited host (429) is asked again after a pause
        time.sleep(h.min_interval)
        try:
            reply = httpx.post(base + "/tokenize", headers=auth, json={"model": h.model, "prompt": text}, timeout=120)
            if reply.status_code == 200:
                return reply.json()["count"]
            if reply.status_code != 429:
                reply = httpx.post(base + "/chat/completions", headers=auth, timeout=600,
                                   json={"model": h.model, "messages": [{"role": "user", "content": text}], "max_tokens": 1})
                if reply.status_code == 200:
                    return reply.json()["usage"]["prompt_tokens"]
        except httpx.HTTPError:
            return None
        if reply.status_code != 429:
            return None
        time.sleep(max(5.0, h.min_interval * 3))
    return None


def _probe(method: str, url: str, key: str | None, body: dict | None = None) -> str:
    """12-08: 상태 코드와 응답 본문의 '유형 낱말'만 (본문·키는 출력하지 않음). 키 막힘과 서버 다운을 가르려고."""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        reply = httpx.request(method, url, headers=headers, json=body, timeout=30, trust_env=False)
    except httpx.TimeoutException:
        return "시간 초과"
    except httpx.HTTPError as exc:
        return f"연결 실패({type(exc).__name__})"
    text = reply.text[:2000].lower()
    words = [w for w in ("rate", "limit", "quota", "too many", "block", "ban", "forbidden", "expired", "invalid",
                         "unauthorized", "upstream", "bad gateway", "unavailable", "timeout", "overload") if w in text]
    retry = reply.headers.get("retry-after")
    return f"{reply.status_code}" + (f" [{', '.join(words)}]" if words else "") + (f" retry-after={retry}" if retry else "")


def host() -> bool:
    h = BACKENDS[ACTIVE]
    base = h.base_url.rstrip("/")
    with_key = _probe("GET", base + "/models", h.api_key)
    ok = with_key.startswith("200")
    print(f"LLM 서버 {h.base_url}: {'응답함' if ok else '응답 없음'}; 토큰 세기 {('가능' if count_tokens('a b c') else '가능 (/v1/tokenize 또는 응답의 usage)') if ok and tokens('a b c') else '불가'}; "
          f"입력 한도 {h.context:,} 토큰")
    # 12-08: 키 없음 401 + 키 있음 429/403 이면 우리 키가 막힌 것, 둘 다 실패면 서버(앞단)가 내려간 것
    chat = _probe("POST", base + "/chat/completions", h.api_key,
                  {"model": h.model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "temperature": 0})
    print(f"  상태 코드: /models 키 없이 {_probe('GET', base + '/models', None)}, 키로 {with_key}; 짧은 채팅 요청(키) {chat}")
    return ok


def parts(pid: str, count: bool) -> None:
    documents = rj.documents_of(pid)
    split, numbered = split_documents(documents), numbered_parts(documents)
    print(f"기록 {sum(len(d['text']) for d in documents):,}자, 문서 {len(documents)}개 → {len(split)}조각 (조각당 최대 {CHUNK_CHARS:,}자)")
    if not count:
        return
    with ThreadPoolExecutor(1 if BACKENDS[ACTIVE].min_interval else 4) as pool:
        plain = list(pool.map(lambda p: tokens(rj._record(p)[0]), split))
        lined = list(pool.map(lambda p: tokens(p["text"]), numbered))
    if None in plain or None in lined:
        print("  토큰을 세지 못한 조각이 있습니다 (서버 오류) — 표를 건너뜁니다.")
        return
    context = BACKENDS[ACTIVE].context
    print("  조각   글자 수    토큰   기준 판정 요청   줄 선별 요청")
    for k, (p, a, b) in enumerate(zip(split, plain, lined), 1):
        chars = sum(len(d["text"]) for d in p)
        judge = "들어감" if a + JUDGE_OVERHEAD + rj.JUDGE_MAX_TOKENS <= context else "한도 초과"
        reader = "들어감" if b + READER_ROOM + 1024 <= context else "한도 초과"
        print(f"  {k:>3} {chars:>10,} {a:>7,}   {judge:<12} {reader}")
    worst = max(plain)
    if worst + JUDGE_OVERHEAD + rj.JUDGE_MAX_TOKENS > context:
        fit = int(CHUNK_CHARS * (context - JUDGE_OVERHEAD - rj.JUDGE_MAX_TOKENS) / worst / 5000) * 5000
        print(f"  → 한도를 넘는 조각이 있습니다. --chunk-chars {fit} 이하로 Module 3 부터 다시 실행하세요.")


def module3(pid: str) -> None:
    runs = sorted((Path(__file__).resolve().parents[1] / "module3_deterministic" / "output").glob(f"{pid}_*/06_verification_log.json"))
    if not runs:
        print("Module 3 결과 없음")
        return
    log = json.loads(runs[-1].read_text(encoding="utf-8"))
    rows = [r for c in log for r in c.get("rows") or []]
    failed = [r for r in rows if r.get("run_errors")]
    kinds = Counter(_kind(e) for r in failed for e in r["run_errors"])
    print(f"Module 3 ({runs[-1].parent.name[len(pid) + 1:]}): 후보 {len(log)}개, 기준 {len(rows)}개, 요청 오류가 있었던 기준 {len(failed)}개"
          + (" — " + ", ".join(f"{k} {n}" for k, n in kinds.most_common()) if kinds else ""))
    print("  기준 판정: " + ", ".join(f"{k} {n}" for k, n in Counter(r["detail"] for r in rows).most_common()))
    whole = [r for r in failed if r.get("parts") and len({e.split(":")[0] for e in r["run_errors"] if e.startswith("part ")}) == len(r["parts"])]
    if whole:
        print(f"  그중 모든 조각이 오류였던 기준 {len(whole)}개 — 이 기준들은 기록을 읽지 못한 것입니다.")
    # 12-08: 조각 몇 개를 못 읽었는지 (기준 수), 그리고 반박 재확인 단계의 오류인지
    lost_parts = Counter(len({e.split(":")[0] for e in r["run_errors"] if e.startswith("part ")}) for r in failed)
    counter_only = sum(all(e.startswith("counter-evidence check") for e in r["run_errors"]) for r in failed)
    if failed:
        print("  오류 조각 수별 기준 수: " + ", ".join(f"{k}조각 {n}" for k, n in sorted(lost_parts.items()))
              + f"; 반박 재확인 단계 오류만 있는 기준 {counter_only}개")


def reader(pid: str) -> None:
    files = sorted((OUT / pid / "parts").glob("part_*.json"))
    if not files:
        print("서술용 줄 선별: 아직 실행 안 됨")
        return
    runs = [r for f in files for r in json.loads(f.read_text(encoding="utf-8"))["runs"]]
    errors = Counter(r["error"].split(":")[0] for r in runs if "error" in r)
    print(f"서술용 줄 선별: 조각 파일 {len(files)}개, 답 {sum('ranges' in r for r in runs)}개, 오류 {sum(errors.values())}개"
          + (" — " + ", ".join(f"{k}×{n}" for k, n in errors.most_common()) if errors else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description="나눠 읽기 실행 점검: 개수만 출력")
    ap.add_argument("patient")
    args = ap.parse_args()
    alive = host()
    parts(args.patient, alive)
    module3(args.patient)
    reader(args.patient)


if __name__ == "__main__":
    main()
