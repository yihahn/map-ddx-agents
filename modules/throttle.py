import json
import re
import os
import threading
import time

import httpx

# Input: a request timeout and the minimum spacing a host needs between requests. Output: an
# httpx.Client that spaces every request it sends by at least that many seconds, shared by every
# thread in the process (llm_http_client) — one client per spacing, so hosts with different limits
# do not queue behind each other. Algorithm: one lock-protected "earliest next call time" per
# client that each request claims before it is sent, which is the same shape as the NCBI limiter in
# module2_deterministic/pubmed.py and for the same reason — Send fans branches out as threads, so a
# per-call sleep would let them collectively blow past the cap. The infer:11239 host answers 429
# with no Retry-After and no rate headers, measured at a burst of 5 and then roughly one request
# per 6 seconds sustained, so the only way to stay inside it is to not ask too often: retries
# recover a collision, they do not prevent one, and a branch that exhausts them raises and takes
# the whole graph down — 30 of PT09's 37 diagnoses went unverified that way. The spacing itself is
# each backend's min_interval in modules/backends.py; a host with no limit gets a client with no
# hook at all.

_lock = threading.Lock()
_clients: dict[float, httpx.Client] = {}
# Host quirks, each off unless its environment variable is set, applied to every chat request on its way out so that no
# module changes (the DeepSeek host behind nginx, measured 2026-12-07, needs all three):
#   LLM_THINKING_KWARG     the chat-template switch the model reads for thinking when it is not Qwen's enable_thinking
#                          (DeepSeek's is "thinking"); each request's enable_thinking is copied to it.
#   LLM_FORCE_TEMPERATURE  a temperature every request is sent with (that host answers 500 to any temperature but 0).
#                          Greedy decoding answers a repeated request identically, so a request whose body was already
#                          sent gets "(attempt n)" after its prompt: a retry after an unparseable answer can then differ.
#   LLM_JSON_IN_PROMPT     for a host without guided decoding (response_format json_schema answers 400): the schema is
#                          moved into the prompt, and the answer's content is cut down to the JSON value it holds
#                          (code fences and prose around it dropped), streamed answers re-sent as one chunk.
#   LLM_FORCE_THINKING     every request is sent with thinking on, including the ones a module sends with it off (the
#                          citation check's fast passes, the record reader, ...); their output cap is raised to at least
#                          LLM_THINKING_MIN_TOKENS (default 32768), since the reasoning counts toward it.
#   LLM_FORCE_EFFORT       the reasoning_effort every thinking request is sent with (e.g. medium), replacing its own.
#   LLM_THINKING_FALLBACK_OFF  a thinking request whose answer comes back empty or cut at the length limit is sent once
#                          more with thinking off (same prompt, same cap); the second answer is the one passed on.
THINKING_KWARG = os.environ.get("LLM_THINKING_KWARG", "")
FORCE_EFFORT = os.environ.get("LLM_FORCE_EFFORT", "")
FALLBACK_OFF = os.environ.get("LLM_THINKING_FALLBACK_OFF", "") not in ("", "0", "off")
FORCE_THINKING = os.environ.get("LLM_FORCE_THINKING", "") not in ("", "0", "off")
THINKING_MIN_TOKENS = int(os.environ.get("LLM_THINKING_MIN_TOKENS", "32768"))
FORCE_TEMPERATURE = os.environ.get("LLM_FORCE_TEMPERATURE", "")
JSON_IN_PROMPT = os.environ.get("LLM_JSON_IN_PROMPT", "") not in ("", "0", "off")
# 12-08: 동시 요청 상한 (프로세스 전체). 긴 기록 코드(longrecord)는 조각 수만큼 스레드를 열고, /metrics 가 없는 서버
# (DeepSeek)에선 Module 3 의 대기 장치도 통과하므로 --concurrency 1 이 지켜지지 않아 429 가 났다. 요청 간격도 이
# 자리를 얻은 뒤에 센다.
MAX_INFLIGHT = int(os.environ.get("LLM_MAX_INFLIGHT", "0") or 0)
_inflight = threading.BoundedSemaphore(MAX_INFLIGHT) if MAX_INFLIGHT > 0 else None
_JSON_ASK = ("\n\nRespond with a single JSON value that conforms to the JSON Schema below. Output only the JSON: no "
             "explanation, no markdown code fences.\nJSON Schema:\n{schema}")
_seen: dict[str, int] = {}
_seen_lock = threading.Lock()


def _append(messages: list, text: str) -> None:
    last = next(m for m in reversed(messages) if m.get("role") == "user")
    if isinstance(last.get("content"), list):
        last["content"] = last["content"] + [{"type": "text", "text": text}]
    else:
        last["content"] = (last.get("content") or "") + text


def _answer(raw: bytes, stream: bool) -> tuple[str, str | None, bool]:
    """(content, finish_reason, has tool calls) of a chat completion response body, streamed or not."""
    if stream:
        chunks = [json.loads(line[5:]) for line in raw.decode("utf-8").splitlines()
                  if line.startswith("data:") and line[5:].strip() != "[DONE]"]
        choices = [c for ch in chunks for c in ch.get("choices") or []]
        text = "".join((c.get("delta") or {}).get("content") or "" for c in choices)
        tools = any((c.get("delta") or {}).get("tool_calls") for c in choices)
        finish = next((c["finish_reason"] for c in reversed(choices) if c.get("finish_reason")), None)
        return text, finish, tools
    c = (json.loads(raw).get("choices") or [{}])[0]
    msg = c.get("message") or {}
    return msg.get("content") or "", c.get("finish_reason"), bool(msg.get("tool_calls"))


def _fill_empty(value, schema: dict, defs: dict):
    """12-08 (DeepSeek, guided decoding 없음): 답이 빠뜨린 필수 칸 중 '비어 있음'이 뜻이 되는 칸만 채운다 —
    문자열은 "", 배열은 []. 정수·허용 낱말 칸은 채우지 않으므로 그런 답은 여전히 검증에서 떨어진다."""
    while "$ref" in schema:
        schema = defs.get(schema["$ref"].split("/")[-1], {})
    if isinstance(value, dict):
        props = schema.get("properties") or {}
        for name in schema.get("required") or []:
            if name not in value:
                prop = props.get(name) or {}
                kind = None if ("enum" in prop or "const" in prop) else prop.get("type")
                if kind == "string":
                    value[name] = ""
                elif kind == "array":
                    value[name] = []
        for name, sub in props.items():
            if name in value:
                _fill_empty(value[name], sub, defs)
    elif isinstance(value, list) and isinstance(schema.get("items"), dict):
        for item in value:
            _fill_empty(item, schema["items"], defs)
    return value


def json_only(text: str, schema: dict | None = None) -> str:
    """The first JSON object or array in a reply, re-serialised; the reply unchanged when it holds none.
    12-08: 문자열 안의 줄바꿈·탭(기록 인용)을 허용(strict=False)하고, '{' 와 '[' 중 먼저 나온 쪽이 안 풀리면 다른 쪽도
    시도한다. schema 가 오면 빈 값이 뜻이 되는 빠진 필수 칸을 채운다."""
    t = text.split("</think>")[-1]
    if "```" in t:
        fenced = t.split("```")[1]
        t = fenced[4:] if fenced.lower().startswith("json") else fenced
    starts = sorted(i for i in (t.find("{"), t.find("[")) if i >= 0)
    if (schema or {}).get("type") == "object" and t.find("{") >= 0:
        starts = sorted(set(starts) | {m.start() for m in re.finditer(r"\{", t)})[:50]
    for start in starts:
        try:
            value, _ = json.JSONDecoder(strict=False).raw_decode(t[start:])
        except ValueError:
            continue
        want = (schema or {}).get("type")
        if (want == "object" and not isinstance(value, dict)) or (want == "array" and not isinstance(value, list)):
            continue  # 앞의 설명 문장 속 [1] 같은 것
        if schema:
            value = _fill_empty(value, schema, schema.get("$defs") or schema.get("definitions") or {})
        return json.dumps(value, ensure_ascii=False)
    return text


class _HostQuirks(httpx.HTTPTransport):
    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if request.method != "POST" or not request.url.path.endswith("/chat/completions"):
            return super().handle_request(request)
        body = json.loads(request.read())
        kwargs = body.get("chat_template_kwargs") or {}
        asked = {}  # output caps raised below, with the value the module asked for
        if FORCE_THINKING:
            kwargs["enable_thinking"] = True
            body["chat_template_kwargs"] = kwargs
            for cap in ("max_tokens", "max_completion_tokens"):
                if body.get(cap) is not None and body[cap] < THINKING_MIN_TOKENS:
                    asked[cap], body[cap] = body[cap], THINKING_MIN_TOKENS
        if FORCE_EFFORT and kwargs.get("enable_thinking"):
            body["reasoning_effort"] = FORCE_EFFORT
        if THINKING_KWARG and "enable_thinking" in kwargs:
            kwargs[THINKING_KWARG] = kwargs["enable_thinking"]
        fmt = body.get("response_format") or {}
        cut = JSON_IN_PROMPT and fmt.get("type") in ("json_schema", "json_object")
        if cut:
            body.pop("response_format")
            schema = (fmt.get("json_schema") or {}).get("schema", {"type": "object"})
            _append(body["messages"], _JSON_ASK.format(schema=json.dumps(schema, ensure_ascii=False)))
        if FORCE_TEMPERATURE:
            body["temperature"] = float(FORCE_TEMPERATURE)
            key = json.dumps(body, sort_keys=True, ensure_ascii=False)
            with _seen_lock:
                _seen[key] = n = _seen.get(key, 0) + 1
            if n > 1:
                _append(body["messages"], f"\n\n(attempt {n})")
        headers = {k: v for k, v in request.headers.items() if k.lower() != "content-length"}
        original = request
        request = httpx.Request(request.method, request.url, headers=headers, json=body, extensions=request.extensions)
        response = super().handle_request(request)
        if asked and response.status_code == 400:
            # the raised cap can pass a small context (Qwen 131k) on a long prompt: send it as the module asked
            response.read()
            response.close()
            body.update(asked)
            request = httpx.Request(original.method, original.url, headers=headers, json=body, extensions=original.extensions)
            response = super().handle_request(request)
        if FALLBACK_OFF and kwargs.get("enable_thinking") and response.status_code == 200:
            raw = response.read()
            response.close()
            text, finish, tools = _answer(raw, bool(body.get("stream")))
            if (not text.strip() and not tools) or finish == "length":
                print(f"[llm] thinking 답이 {'잘림' if finish == 'length' else '빔'} → thinking 끔으로 1회 재요청", flush=True)
                off = json.loads(json.dumps(body))
                off.pop("reasoning_effort", None)
                off["chat_template_kwargs"]["enable_thinking"] = False
                if THINKING_KWARG:
                    off["chat_template_kwargs"][THINKING_KWARG] = False
                request = httpx.Request(original.method, original.url, headers=headers, json=off, extensions=original.extensions)
                response = super().handle_request(request)
            else:
                keep = {k: v for k, v in response.headers.items() if k.lower() not in ("content-length", "content-encoding", "transfer-encoding")}
                response = httpx.Response(response.status_code, headers=keep, content=raw, request=request)
        if not cut or response.status_code != 200:
            return response
        raw = response.read()
        response.close()
        if body.get("stream"):
            chunks = [json.loads(line[5:]) for line in raw.decode("utf-8").splitlines()
                      if line.startswith("data:") and line[5:].strip() != "[DONE]"]
            text = "".join((c.get("delta") or {}).get("content") or "" for ch in chunks for c in ch.get("choices") or [])
            placed = False
            for ch in chunks:
                for c in ch.get("choices") or []:
                    delta = c.get("delta") or {}
                    if delta.get("content") is not None:
                        delta["content"] = "" if placed else json_only(text, schema)
                        placed = True
            raw = "".join(f"data: {json.dumps(ch, ensure_ascii=False)}\n\n" for ch in chunks).encode() + b"data: [DONE]\n\n"
        else:
            data = json.loads(raw)
            for c in data.get("choices") or []:
                if (c.get("message") or {}).get("content"):
                    c["message"]["content"] = json_only(c["message"]["content"], schema)
            raw = json.dumps(data, ensure_ascii=False).encode()
        keep = {k: v for k, v in response.headers.items() if k.lower() not in ("content-length", "content-encoding", "transfer-encoding")}
        return httpx.Response(response.status_code, headers=keep, content=raw, request=request)


def _spacer(min_interval: float):
    """A request hook that holds each request until min_interval has passed since the last one."""
    state = {"next_at": 0.0}
    lock = threading.Lock()

    def claim_slot(_request: httpx.Request) -> None:
        with lock:
            now = time.monotonic()
            wait = max(0.0, state["next_at"] - now)
            state["next_at"] = max(now, state["next_at"]) + min_interval
        if wait:
            time.sleep(wait)

    return claim_slot


class _Capped(httpx.BaseTransport):
    """12-08: 프로세스 전체에서 LLM_MAX_INFLIGHT 개까지만 요청을 보낸다. 자리를 얻은 뒤 간격을 지키고, 응답 본문을 다
    받은 뒤에 자리를 돌려준다 (연결을 잡고 있는 동안이 서버의 동시 연결 한도에 걸리는 시간이므로)."""

    def __init__(self, inner: httpx.BaseTransport, spacer=None):
        self.inner, self.spacer = inner, spacer

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        with _inflight:
            if self.spacer:
                self.spacer(request)
            response = self.inner.handle_request(request)
            try:
                raw = response.read()
            finally:
                response.close()
        keep = {k: v for k, v in response.headers.items() if k.lower() not in ("content-length", "content-encoding", "transfer-encoding")}
        return httpx.Response(response.status_code, headers=keep, content=raw, request=request)

    def close(self) -> None:
        self.inner.close()


def llm_http_client(timeout: httpx.Timeout, min_interval: float = 0.0) -> httpx.Client:
    """An httpx client that throttles itself, for ChatOpenAI to send its requests through.

    trust_env is off: the inference hosts sit on this machine's own subnet, while the environment
    points at an HTTP proxy that cannot resolve the hospital's internal names and answers
    ERR_DNS_FAIL for them. Ignoring the proxy here means a run no longer depends on NO_PROXY being
    exported by whoever starts it.

    One client per spacing for the process, because get_llm() is called per node rather than once
    per run: a fresh client each time would open a fresh connection pool, and the point of the
    throttle is that everything bound for one host shares one queue. The first caller's timeout is
    the one that applies; all three modules pass the same values.
    """
    with _lock:
        if min_interval not in _clients:
            quirks = (_HostQuirks() if THINKING_KWARG or FORCE_TEMPERATURE or JSON_IN_PROMPT or FORCE_THINKING
                      or FORCE_EFFORT or FALLBACK_OFF else None)
            if _inflight is not None:
                spacer = _spacer(min_interval) if min_interval > 0 else None
                transport, hooks = _Capped(quirks or httpx.HTTPTransport(), spacer), {}
            else:
                hooks = {"request": [_spacer(min_interval)]} if min_interval > 0 else {}
                transport = quirks
            _clients[min_interval] = httpx.Client(timeout=timeout, trust_env=False, event_hooks=hooks, transport=transport)
    return _clients[min_interval]
