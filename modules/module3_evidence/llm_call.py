import threading
import time

import httpx
import openai
from pydantic import BaseModel

from ..backends import ACTIVE, BACKENDS

# Input: a pydantic model class, an answer budget in tokens and a prompt. Output: structured(model_cls, max_tokens)
# -> a callable that returns one validated instance of that class from the active Qwen host. Algorithm: the
# project's get_llm() supplies the client, model, sampling and the thinking switch (LLM_BACKEND, LLM_THINKING), and
# the request is a plain chat.completions call with vLLM guided decoding (response_format json_schema), streamed so
# the read timeout bounds the gap between chunks and not the whole answer; a truncated or unparseable answer, or a
# failed or interrupted connection, is asked again (requests made this way are not traced in Langfuse, as
# collapse's are not). Before each request one thread at a time reads the host's /metrics and waits
# until fewer requests are running than the host's concurrency, none is waiting and the KV cache is at most MAX_KV
# full: whole-record prompts added to a filling cache are preempted and stall. A host that serves no /metrics (the
# nginx-fronted one) is not gated.

RETRIES = 2          # further attempts after a truncated or unparseable answer or a failed connection
MAX_KV = 0.45
POLL, STAGGER = 10.0, 3.0
_lock = threading.Lock()


def host_load() -> tuple[float, float, float] | None:
    """(requests running, requests waiting, share of the KV cache in use) of the active host; None when the host
    serves no vLLM metrics."""
    base = BACKENDS[ACTIVE].base_url.rstrip("/")
    base = base[:-3] if base.endswith("/v1") else base
    try:
        reply = httpx.get(base + "/metrics", timeout=10, trust_env=False)
    except httpx.HTTPError:
        return None
    if reply.status_code != 200 or "vllm:num_requests_running" not in reply.text:
        return None
    values = {"num_requests_running": 0.0, "num_requests_waiting": 0.0, "kv_cache_usage_perc": 0.0}
    for line in reply.text.splitlines():
        for key in values:
            if line.startswith(f"vllm:{key}{{"):
                values[key] = float(line.rsplit(" ", 1)[1])
    return values["num_requests_running"], values["num_requests_waiting"], values["kv_cache_usage_perc"]


def wait_turn() -> None:
    with _lock:
        waited = 0.0
        while (load := host_load()) is not None:
            running, waiting, kv = load
            if running < BACKENDS[ACTIVE].concurrency and waiting == 0 and kv <= MAX_KV:
                break
            time.sleep(POLL)
            waited += POLL
            if waited % 300 < POLL:
                print(f"  waiting for {ACTIVE}: {running:.0f} running, {waiting:.0f} waiting, KV {kv:.0%}", flush=True)
        time.sleep(STAGGER)


# Errors worth a second request: a dropped or timed-out connection, the host's 429 and its 5xx. A 400 (prompt too
# long) or a 401 comes back the same however often it is asked.
_TRANSIENT = (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError, httpx.HTTPError)


def structured(model_cls: type[BaseModel], max_tokens: int):
    from ..module3_deterministic.llm import get_llm  # here, so that importing this package for a constant stays light

    llm = get_llm(max_tokens=max_tokens)
    fmt = {"type": "json_schema", "json_schema": {"name": model_cls.__name__, "schema": model_cls.model_json_schema()}}

    def invoke(prompt: str) -> BaseModel:
        last_error: Exception | None = None
        for _ in range(1 + RETRIES):
            wait_turn()
            try:
                stream = llm.root_client.chat.completions.create(
                    model=llm.model_name, messages=[{"role": "user", "content": prompt}], max_tokens=llm.max_tokens,
                    temperature=llm.temperature, top_p=llm.top_p, response_format=fmt, stream=True, extra_body=llm.extra_body)
                content, finish = [], None
                for chunk in stream:
                    if not chunk.choices:
                        continue
                    if chunk.choices[0].delta.content:
                        content.append(chunk.choices[0].delta.content)
                    finish = chunk.choices[0].finish_reason or finish
                if finish == "length":
                    raise ValueError("finish_reason=length")
                return model_cls.model_validate_json("".join(content))
            except (ValueError, *_TRANSIENT) as exc:  # the stream can also break while it is being read
                last_error = exc
        raise last_error

    return invoke
