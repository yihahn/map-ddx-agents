import argparse
import json
import math
import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from dotenv import dotenv_values

# Input: an .env file holding <prefix>_API_BASE, _MODEL and _API_KEY (or --url / --model given), e.g. the DeepSeek host
# behind nginx. Output: a screen report of what the pipeline needs to know about the host — model list and
# max_model_len, the request-rate limit in front of it (how many requests pass back to back, and at what spacing none
# is refused), whether the engine answers at all, whether /tokenize and /metrics answer, which chat-template switch
# turns thinking on and off, whether guided JSON works, characters per token on Korean clinical style text, and —
# only when there is no rate limit — how many requests may be in flight. The key is never printed; error text shown
# has it masked. Only synthetic text is sent, never a record.
# Algorithm: (1) after a minute's rest, tiny requests back to back until the first 429 give the burst; then for
# growing spacings, after a rest each, six requests at that spacing — the first spacing with no 429 is the safe one.
# A 500 still counts as passing nginx, so the limit is measured even while the engine fails. (2) Every later request
# is sent at the safe spacing and retried after a rest on 429. (3) Rounds of N simultaneous requests run only when no
# rate limit was found.

PROXYLESS = dict(trust_env=False)
SAMPLE = ("72세 남자 환자로 3일 전부터 시작된 발열과 기침, 호흡곤란으로 응급실에 내원함. 내원 당시 BP 92/58 mmHg, HR 118회/분, "
          "BT 38.9℃, SpO2 88% (room air). 흉부 X선상 우하엽 경화 소견. WBC 15,800/μL, CRP 18.2 mg/dL, procalcitonin 4.1 ng/mL, "
          "BUN/Cr 38/1.9 mg/dL. 과거력: 고혈압, 제2형 당뇨병(HbA1c 8.1%), 만성 신장병 3기. 복용약: amlodipine 5 mg qd, "
          "metformin 500 mg bid. Impression: community-acquired pneumonia with sepsis, r/o AKI on CKD. Plan: blood culture x2, "
          "sputum culture, ceftriaxone 2 g iv qd + azithromycin 500 mg iv qd, fluid resuscitation, f/u lactate.\n")
REST = 65          # seconds of quiet before each rate measurement, so the previous one's bucket has drained
GAPS = (1, 2, 3, 5, 10, 20)
PER_GAP = 6


def main() -> None:
    ap = argparse.ArgumentParser(description="LLM 서버 점검: 요청 속도 한도, 엔진 상태, thinking 스위치, JSON 출력, 글자/토큰 (키는 출력하지 않음)")
    ap.add_argument("--env-file", type=Path, help="URL·모델·키가 든 .env")
    ap.add_argument("--prefix", default="DeepSeek", help="변수 앞부분: <prefix>_API_BASE, _MODEL, _API_KEY")
    ap.add_argument("--key-var", help="키 변수 이름이 <prefix>_API_KEY 가 아닐 때")
    ap.add_argument("--url")
    ap.add_argument("--model")
    ap.add_argument("--gap", type=float, help="속도 한도 측정을 건너뛰고 이 간격(초)으로 보냄 (이미 아는 경우)")
    ap.add_argument("--params", action="store_true",
                    help="요청 항목 시험만: model·messages 만 넣은 요청에 항목을 하나씩 더해 어느 항목에서 서버가 오류를 내는지 봄")
    ap.add_argument("--pipeline", action="store_true",
                    help="파이프라인 호출 시험만: 서술·Module 3·연결 단계의 실제 호출 코드로 합성 질문 4개를 보냄 "
                         "(temperature 0 고정, JSON 은 프롬프트로, thinking 스위치 thinking — 러너의 DeepSeek 옵션과 같음)")
    ap.add_argument("--max", type=int, default=64, help="동시 요청 시험의 최대 개수 (속도 한도가 없을 때만, 기본 64)")
    args = ap.parse_args()

    values = dotenv_values(args.env_file) if args.env_file else {}
    key = values.get(args.key_var or f"{args.prefix}_API_KEY") or "EMPTY"
    url = (args.url or values.get(f"{args.prefix}_API_BASE") or "").rstrip("/")
    model = args.model or values.get(f"{args.prefix}_MODEL")
    if not url or not model:
        raise SystemExit("URL·모델을 찾지 못했습니다: --url / --model 로 주세요")
    print(f"서버 {url}, 모델 {model}, 키 {'있음' if key != 'EMPTY' else '없음'}", flush=True)
    root = url[:-3] if url.endswith("/v1") else url
    client = httpx.Client(headers={"Authorization": f"Bearer {key}"}, **PROXYLESS,
                          timeout=httpx.Timeout(connect=10, read=600, write=60, pool=600),
                          limits=httpx.Limits(max_connections=args.max + 8, max_keepalive_connections=args.max + 8))
    state = {"gap": 0.0, "last": 0.0}

    def safe(text: str) -> str:
        return text.replace(key, "***")[:200].replace("\n", " ").replace("\r", "")

    def err(code: int, data: dict) -> str:
        if code == 429:
            return "HTTP 429 (nginx 요청 속도 한도)"
        return f"HTTP {code}: {safe(json.dumps(data, ensure_ascii=False))}"

    def rest(seconds: float = REST) -> None:
        print(f"  … {seconds:.0f}초 쉼", flush=True)
        time.sleep(seconds)

    def chat(content: str, max_tokens: int = 64, **extra) -> tuple[int, dict, float]:
        body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, **extra}
        t0 = time.time()
        try:
            r = client.post(url + "/chat/completions", json=body)
        except httpx.HTTPError as exc:
            return -1, {"error": type(exc).__name__}, time.time() - t0
        try:
            data = r.json()
        except ValueError:
            data = {"error": safe(r.text)}
        return r.status_code, data, time.time() - t0

    def paced(fn, *a, **kw):
        """One request at the safe spacing; a 429 is retried after a rest, up to three times."""
        for attempt in range(4):
            wait = state["last"] + state["gap"] - time.time()
            if wait > 0:
                time.sleep(wait)
            state["last"] = time.time()
            out = fn(*a, **kw)
            if out[0] != 429 or attempt == 3:
                return out
            rest()

    if args.pipeline:
        import os
        import sys
        import traceback
        os.environ.update({"LLM_BACKEND": "gpu200", "QWEN38_GPU200_URL": url, "QWEN38_GPU200_MODEL": model,
                           "QWEN38_GPU200_API_KEY": key, "QWEN38_GPU200_MIN_INTERVAL": str(args.gap or 2.4),
                           "LLM_THINKING_KWARG": "thinking", "LLM_FORCE_TEMPERATURE": "0", "LLM_JSON_IN_PROMPT": "1",
                           "LANGFUSE_TRACING_ENABLED": "false", "LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": ""})
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
            os.environ.pop(k, None)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from typing import Literal

        from pydantic import BaseModel, Field

        class Finding(BaseModel):
            name: str = Field(description="the finding")
            verdict: Literal["supported", "refuted", "not_in_record"]
            quotes: list[str] = Field(description="exact sentences from the note that show it")

        class Judgement(BaseModel):
            findings: list[Finding]
            summary: str

        note = ("Note: 72-year-old man, fever 38.9 C for 3 days, cough, SpO2 88% on room air. Chest X-ray: right lower "
                "lobe consolidation. WBC 15,800/uL. No rash. Blood culture pending.")
        question = (note + "\n\nFor each finding — fever, hypoxemia, rash, positive blood culture — say whether the note "
                    "supports it, refutes it or does not mention it, quoting the note's sentences.")
        from modules.module3_deterministic.llm import get_llm
        from modules.narrative.llm_call import structured
        from modules.narrative_link.llm import asker
        tests = [("서술 (스트리밍, thinking 끔)", lambda: structured(Judgement, 4096, thinking=False)(question)),
                 ("서술 (스트리밍, thinking 켬)", lambda: structured(Judgement, 16384, thinking=True)(question)),
                 ("Module 1~3 (langchain)", lambda: get_llm().with_structured_output(Judgement).invoke(question)),
                 ("연결 단계", lambda: asker("qwen", Judgement, 4096)(question)[0])]
        print("\n## 파이프라인 호출 시험 (합성 메모, 기대: fever·hypoxemia supported, rash refuted, blood culture not_in_record)")
        for label, call in tests:
            t0 = time.time()
            try:
                out = call()
                verdicts = ", ".join(f"{f.name}={f.verdict}" for f in out.findings)
                print(f"  {label:<28} 성공 {time.time() - t0:.0f}s — {verdicts}", flush=True)
            except Exception as exc:
                print(f"  {label:<28} 실패 {time.time() - t0:.0f}s — {type(exc).__name__}: {safe(str(exc))[:160]}", flush=True)
                if os.environ.get("PROBE_TRACE"):
                    traceback.print_exc()
        return

    if args.params:
        state["gap"] = args.gap if args.gap is not None else 2.4
        schema = {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]}
        fmt = {"type": "json_schema", "json_schema": {"name": "Answer", "schema": schema}}
        variants = [("맨몸 (model·messages 만)", {}),
                    ("max_tokens=1", {"max_tokens": 1}), ("max_tokens=64", {"max_tokens": 64}),
                    ("max_tokens=4096", {"max_tokens": 4096}), ("max_tokens=32768", {"max_tokens": 32768}),
                    ("temperature=0.6", {"temperature": 0.6}), ("temperature=0", {"temperature": 0}),
                    ("temperature=1.0", {"temperature": 1.0}),
                    ("top_p=0.95", {"top_p": 0.95}), ("top_p=1.0", {"top_p": 1.0}),
                    ("stream=True", {"stream": True}),
                    ("chat_template_kwargs thinking=False", {"chat_template_kwargs": {"thinking": False}}),
                    ("chat_template_kwargs thinking=True", {"chat_template_kwargs": {"thinking": True}}),
                    ("chat_template_kwargs enable_thinking=False", {"chat_template_kwargs": {"enable_thinking": False}}),
                    ("reasoning_effort=medium", {"reasoning_effort": "medium"}),
                    ("reasoning_effort=low", {"reasoning_effort": "low"}), ("reasoning_effort=high", {"reasoning_effort": "high"}),
                    ("reasoning_effort=xhigh (HA 폴백이 씀)", {"reasoning_effort": "xhigh"}),
                    ("response_format json_schema", {"response_format": fmt}),
                    ("파이프라인과 같은 조합", {"max_tokens": 4096, "temperature": 0.6, "top_p": 0.95, "stream": True,
                                          "response_format": fmt, "chat_template_kwargs": {"enable_thinking": False, "thinking": False}})]
        print(f"\n## 요청 항목 시험 ({state['gap']}초 간격, 질문: 17×23)", flush=True)

        def one(extra: dict):
            body = {"model": model, "messages": [{"role": "user", "content": "17×23은 얼마인가? 숫자만 답하라." +
                                                   (" JSON 으로." if "response_format" in extra else "")}], **extra}
            try:
                r = client.post(url + "/chat/completions", json=body)
            except httpx.HTTPError as exc:
                return -1, type(exc).__name__, 0
            text = r.text
            if r.status_code == 200 and extra.get("stream"):
                text = "".join(json.loads(l[5:])["choices"][0]["delta"].get("content") or ""
                               for l in text.splitlines() if l.startswith("data:") and "[DONE]" not in l
                               and json.loads(l[5:]).get("choices"))
            elif r.status_code == 200:
                msg = r.json()["choices"][0]["message"]
                text = (msg.get("content") or "") + (" [추론 있음]" if msg.get("reasoning_content") or msg.get("reasoning") else "")
            return r.status_code, text, 0
        for label, extra in variants:
            code, text, _ = paced(one, extra)
            shown = safe(text)[:60] if code == 200 else ("nginx 속도 한도" if code == 429 else safe(text)[:150])
            print(f"  {label:<45} HTTP {code}  {shown}", flush=True)
        return

    # 1. model list
    print("\n## 1. /models", flush=True)
    r = client.get(url + "/models")
    if r.status_code != 200:
        raise SystemExit(f"  HTTP {r.status_code}: {safe(r.text)} — 키·URL 을 확인하세요")
    for m in r.json().get("data", []):
        print(f"  id={m.get('id')}  max_model_len={m.get('max_model_len')}  owned_by={m.get('owned_by')}")

    # 2. request-rate limit (a 500 has passed nginx just as a 200 has)
    engine = Counter()
    first_engine_error = ""

    def note(code: int, data: dict) -> None:
        nonlocal first_engine_error
        if code != 429:
            engine[code] += 1
            if code != 200 and not first_engine_error:
                first_engine_error = err(code, data)

    burst, safe_gap = None, args.gap
    if args.gap is None:
        print(f"\n## 2. 요청 속도 한도 (짧은 요청; 최대 약 {(REST * (len(GAPS) + 1) + PER_GAP * sum(GAPS)) / 60:.0f}분)", flush=True)
        rest()
        burst = 0
        for _ in range(20):
            code, data, _ = chat("hi", 1)
            note(code, data)
            if code == 429:
                break
            burst += 1
        print(f"  연달아 보냈을 때 통과 {burst}개" + (" 이후 429" if burst < 20 else " (20개 모두 통과 — 연타 제한 없음)"), flush=True)
        if burst >= 20:
            safe_gap = 0.0
        else:
            for gap in GAPS:
                rest()
                refused = 0
                for k in range(PER_GAP):
                    t0 = time.time()
                    code, data, _ = chat("hi", 1)
                    note(code, data)
                    refused += code == 429
                    if k < PER_GAP - 1:
                        time.sleep(max(0.0, gap - (time.time() - t0)))
                print(f"  {gap:>4}초 간격 {PER_GAP}개: 거절 {refused}개", flush=True)
                if refused == 0:
                    safe_gap = gap
                    break
    state["gap"] = safe_gap or 0.0
    print(f"  엔진까지 간 요청의 응답: {dict(engine) or '없음'}" + (f"\n  첫 엔진 오류: {first_engine_error}" if first_engine_error else ""))
    if args.gap is None and safe_gap is None:
        print(f"\n## 요약\n  {GAPS[-1]}초 간격에서도 거절 — 분당 3회 미만이거나 키의 할당량이 바닥남. 서버 담당자에게 한도를 물어야 합니다.")
        return
    if engine and not engine.get(200):
        print(f"\n## 요약\n  속도 한도: 연달아 {burst}개, 이후 {safe_gap}초 간격이면 거절 없음.\n"
              "  엔진이 답을 하나도 못 냄 (위 첫 엔진 오류) — 서버 쪽 설정 문제라 고쳐진 뒤 --gap 으로 이 점검을 다시 하세요.")
        return
    rest()

    # 3. side endpoints the pipeline uses when present
    print("\n## 3. 부가 엔드포인트", flush=True)
    tokenize_url = None
    for name, method, path, body in (("/tokenize", "POST", root + "/tokenize", {"model": model, "prompt": "a b c"}),
                                     ("/v1/tokenize", "POST", url + "/tokenize", {"model": model, "prompt": "a b c"}),
                                     ("/metrics", "GET", root + "/metrics", None)):
        def call(method=method, path=path, body=body):
            try:
                rr = client.request(method, path, json=body, timeout=20)
                return rr.status_code, rr, 0
            except httpx.HTTPError as exc:
                return -1, exc, 0
        code, rr, _ = paced(call)
        if code == 200 and "tokenize" in name and tokenize_url is None:
            tokenize_url = path
        print(f"  {name}: " + (f"HTTP {code}" if code != -1 else type(rr).__name__)
              + (" (vLLM 지표 있음)" if code == 200 and name == "/metrics" and "vllm:" in rr.text else ""), flush=True)

    # 4. thinking switch
    print("\n## 4. thinking 스위치 (질문: 17×23, 답 최대 4096 토큰)", flush=True)
    q = "17×23은 얼마인가? 숫자만 답하라."
    variants = [("아무것도 안 줌", {}),
                ("enable_thinking=False", {"chat_template_kwargs": {"enable_thinking": False}}),
                ("enable_thinking=True", {"chat_template_kwargs": {"enable_thinking": True}}),
                ("thinking=False", {"chat_template_kwargs": {"thinking": False}}),
                ("thinking=True", {"chat_template_kwargs": {"thinking": True}}),
                ("thinking=True + reasoning_effort=medium", {"chat_template_kwargs": {"thinking": True}, "reasoning_effort": "medium"}),
                ("enable_thinking=True + reasoning_effort=medium", {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "medium"})]
    for label, extra in variants:
        code, data, secs = paced(chat, q, 4096, **extra)
        if code != 200:
            print(f"  {label:<45} {err(code, data)}", flush=True)
            continue
        msg, usage = data["choices"][0]["message"], data.get("usage") or {}
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content = msg.get("content") or ""
        print(f"  {label:<45} 추론 {len(reasoning):>5}자, 본문 {len(content):>4}자"
              f"{' (본문에 <think>)' if '<think>' in content or '</think>' in content else ''}, "
              f"출력 {usage.get('completion_tokens')} 토큰, {secs:.1f}s, 답={safe(content.strip())[:20]!r}", flush=True)

    # 5. guided JSON
    print("\n## 5. JSON 스키마 출력 (response_format json_schema)", flush=True)
    schema = {"type": "object", "properties": {"answer": {"type": "integer"}, "reason": {"type": "string"}},
              "required": ["answer", "reason"]}
    fmt = {"type": "json_schema", "json_schema": {"name": "Answer", "schema": schema}}
    for label, kwargs in (("thinking 끔", {"enable_thinking": False, "thinking": False}),
                          ("thinking 켬", {"enable_thinking": True, "thinking": True})):
        code, data, secs = paced(chat, q + " JSON 으로.", 4096, response_format=fmt, chat_template_kwargs=kwargs)
        if code != 200:
            print(f"  {label}: {err(code, data)}", flush=True)
            continue
        content = data["choices"][0]["message"].get("content") or ""
        try:
            parsed = json.loads(content)
            ok = "스키마대로 파싱됨" if isinstance(parsed, dict) and set(parsed) >= {"answer", "reason"} else "파싱됐지만 키 누락"
        except ValueError:
            ok = "파싱 실패"
        print(f"  {label}: {ok}, finish={data['choices'][0].get('finish_reason')}, {secs:.1f}s", flush=True)

    # 6. characters per token
    print("\n## 6. 글자/토큰 (합성 한국어 진료기록 문체)", flush=True)
    text = SAMPLE * 20
    if tokenize_url:
        def count():
            rr = client.post(tokenize_url, json={"model": model, "prompt": text}, timeout=60)
            return rr.status_code, rr, 0
        code, rr, _ = paced(count)
        n = rr.json().get("count") if code == 200 else None
    else:
        off = {"chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
        code, base, _ = paced(chat, "a", 1, **off)
        code2, data, _ = paced(chat, text, 1, **off)
        n = (data["usage"]["prompt_tokens"] - base["usage"]["prompt_tokens"] + 1) if code == code2 == 200 else None
    print(f"  {len(text):,}자 → {n:,} 토큰 = {len(text) / n:.2f} 자/토큰 (참고: Qwen3.8 실기록 약 1.7)" if n else f"  HTTP {code}")

    # 7. concurrency, only when nothing limits the rate
    best, first_bad, accepted = 0, None, 0
    if state["gap"] == 0:
        print(f"\n## 7. 동시 요청 한도 (짧은 요청 N개를 한꺼번에, N=1,2,4,…,{args.max})", flush=True)
        levels, n = [], 1
        while n <= args.max:
            levels.append(n)
            n = n * 2 if n < 16 else n + 16
        base_latency = None
        off = {"chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
        for n in levels:
            with ThreadPoolExecutor(n) as pool:
                results = list(pool.map(lambda _: chat("다음 단어를 영어로 번역하라: 폐렴", 32, **off), range(n)))
            codes = Counter(c for c, *_ in results)
            lat = [s for c, _, s in results if c == 200]
            med = statistics.median(lat) if lat else float("nan")
            base_latency = base_latency or med
            print(f"  N={n:>3}: " + ", ".join(f"HTTP {c}×{k}" for c, k in sorted(codes.items()))
                  + (f", 지연 중앙값 {med:.1f}s (N=1 의 {med / base_latency:.1f}배)" if lat else ""), flush=True)
            if set(codes) != {200}:
                first_bad, accepted = n, codes.get(200, 0)
                break
            best = n
            time.sleep(2)

    print("\n## 요약")
    if state["gap"]:
        print(f"  요청 속도 한도: 연달아 {burst if burst is not None else '?'}개, 이후 {state['gap']}초 간격이면 거절 없음 "
              f"→ 러너에 --min-interval {math.ceil(state['gap'] * 1.2 * 10) / 10} (요청 간격, 여유 20%)")
        print("  동시 요청 수는 이 간격과 응답 시간이 정함 (요청 간격이 지켜지는 한 --concurrency 는 기본 8 그대로 둬도 됨)")
    elif first_bad:
        print(f"  동시 {best}개까지는 모두 200, {first_bad}개를 한꺼번에 보내자 {accepted}개만 200 → 동시 한도는 약 {max(best, accepted)}개")
    else:
        print(f"  속도 한도 없음, 동시 {best}개까지 모두 200")


if __name__ == "__main__":
    main()
