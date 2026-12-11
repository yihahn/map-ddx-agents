import threading
import time

import httpx
import openai
from pydantic import BaseModel

# Input: a backend name (only "qwen": the project's Qwen host named by LLM_BACKEND), a pydantic model class and an
# answer budget. Output: asker(backend, cls, max_tokens) -> a callable prompt -> (validated instance, {"seconds",
# "prompt_tokens", "completion_tokens"}). Algorithm: the project's get_llm() client (thinking on) with vLLM guided
# JSON, streamed; a truncated or unparseable answer or a failed connection is asked again, RETRIES times at most.
# Each request first takes one of this process's own slots (Slots): our requests in flight are bounded by how full
# the host's KV cache is (KV_STEPS) and by the host's concurrency in modules/backends.py, and none is added while the
# host has requests waiting or all HOST_SLOTS running. A host that serves no /metrics is bounded by our count alone.

RETRIES = 2
HOST_SLOTS = 16
# KV cache in use up to -> our requests in flight; above the last, none. Measured on a host used by this work alone;
# on a host shared with others lower the first number to the share that is yours.
KV_STEPS = ((0.50, 16), (0.70, 6), (0.85, 4))
_TRANSIENT = (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError, httpx.HTTPError)


def _read(stream) -> tuple[str, str | None, object]:
    content, finish, usage = [], None, None
    for chunk in stream:
        usage = getattr(chunk, "usage", None) or usage
        if not chunk.choices:
            continue
        if chunk.choices[0].delta.content:
            content.append(chunk.choices[0].delta.content)
        finish = chunk.choices[0].finish_reason or finish
    return "".join(content), finish, usage


def _meta(started: float, usage) -> dict:
    return {"seconds": round(time.time() - started, 1), "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None)}


class Slots:
    """Our own requests in flight on the Qwen host, counted in this process: acquire() returns once a slot is free
    under the host's present load, release() gives it back."""

    def __init__(self) -> None:
        self.lock, self.busy = threading.Lock(), 0

    def acquire(self) -> None:
        from modules.backends import ACTIVE, BACKENDS
        from modules.module3_evidence.llm_call import POLL, STAGGER, host_load

        while True:
            with self.lock:  # one thread at a time reads the load, so two do not take the same free slot
                running, waiting, kv = host_load() or (0.0, 0.0, 0.0)  # a host without metrics is bounded by our count alone
                allowed = min(next((n for top, n in KV_STEPS if kv <= top), 0), BACKENDS[ACTIVE].concurrency)
                if self.busy < allowed and waiting == 0 and running < HOST_SLOTS:
                    self.busy += 1
                    time.sleep(STAGGER)  # the next thread reads the load after this request shows in it
                    return
            time.sleep(POLL)

    def release(self) -> None:
        with self.lock:
            self.busy -= 1


slots = Slots()


def _qwen(cls: type[BaseModel], max_tokens: int):
    from modules.module3_deterministic.llm import get_llm

    llm = get_llm(max_tokens=max_tokens)
    fmt = {"type": "json_schema", "json_schema": {"name": cls.__name__, "schema": cls.model_json_schema()}}

    def invoke(prompt: str):
        last: Exception | None = None
        for _ in range(1 + RETRIES):
            slots.acquire()
            started = time.time()
            try:
                text, finish, usage = _read(llm.root_client.chat.completions.create(
                    model=llm.model_name, messages=[{"role": "user", "content": prompt}], max_tokens=llm.max_tokens,
                    temperature=llm.temperature, top_p=llm.top_p, response_format=fmt, stream=True,
                    stream_options={"include_usage": True}, extra_body=llm.extra_body))
                if finish == "length":
                    raise ValueError("finish_reason=length")
                return cls.model_validate_json(text), _meta(started, usage)
            except (ValueError, *_TRANSIENT) as exc:
                last = exc
            finally:
                slots.release()
        raise last

    return invoke


def asker(backend: str, cls: type[BaseModel], max_tokens: int):
    return {"qwen": _qwen}[backend](cls, max_tokens)
