from typing import Callable

import httpx
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from ..backends import ACTIVE, BACKENDS, REASONING_EFFORT, THINKING
from ..throttle import llm_http_client

# Input: an answer budget in tokens, and for structured() a pydantic model class. Output: get_llm(max_tokens,
# timeout, thinking) -> a streaming ChatOpenAI on the host named by LLM_BACKEND; structured(model_cls, max_tokens,
# timeout, thinking) -> a callable returning one validated instance of the class. Algorithm: the same request the
# pipeline's own helpers make (modules/module3_deterministic/llm.py and collapse.py: Qwen sampling, streamed,
# vLLM guided decoding for structured answers, a truncated or unparseable answer asked again), with the two things
# the Narrative step needs and those helpers do not take in every copy of the project: a read timeout per call (a
# whole-record prompt may sit queued for a long time) and the thinking switch per call (the citation check asks
# narrow questions with it off). Kept in this folder so that the step runs without changes to shared files.

TEMPERATURE, TOP_P = 0.6, 0.95
REQUEST_TIMEOUT = httpx.Timeout(connect=10.0, read=1200.0, write=60.0, pool=60.0)
MAX_RETRIES = 5
DEFAULT_MAX_TOKENS = 40960
CALL_RETRIES = 2  # same-settings retries of one structured call on a truncated or unparseable reply


def _extra_body(thinking: bool) -> dict:
    return ({"chat_template_kwargs": {"enable_thinking": True}}
            | ({"reasoning_effort": REASONING_EFFORT} if REASONING_EFFORT else {})
            if thinking else {"chat_template_kwargs": {"enable_thinking": False}})


def get_llm(max_tokens: int | None = None, timeout: float | None = None, thinking: bool | None = None) -> ChatOpenAI:
    """timeout: seconds the client waits between streamed chunks; thinking: overrides LLM_THINKING for this instance."""
    host = BACKENDS[ACTIVE]
    timeout = timeout or REQUEST_TIMEOUT
    return ChatOpenAI(
        model=host.model, base_url=host.base_url, api_key=host.api_key, temperature=TEMPERATURE, top_p=TOP_P,
        max_tokens=max_tokens or DEFAULT_MAX_TOKENS, http_client=llm_http_client(timeout, host.min_interval),
        timeout=timeout, max_retries=MAX_RETRIES, streaming=True,
        extra_body=_extra_body(THINKING if thinking is None else thinking),
    )


def structured(model_cls: type[BaseModel], max_tokens: int, timeout: float | None = None,
               thinking: bool | None = None) -> Callable[[str], BaseModel]:
    """One structured answer via guided decoding on a plain chat.completions request, streamed so that the read
    timeout bounds the gap between chunks and not the whole answer."""
    llm = get_llm(max_tokens=max_tokens, timeout=timeout, thinking=thinking)
    fmt = {"type": "json_schema", "json_schema": {"name": model_cls.__name__, "schema": model_cls.model_json_schema()}}

    def invoke(prompt: str) -> BaseModel:
        last_error: Exception | None = None
        for _ in range(1 + CALL_RETRIES):
            stream = llm.root_client.chat.completions.create(
                model=llm.model_name, messages=[{"role": "user", "content": prompt}], max_tokens=llm.max_tokens,
                temperature=llm.temperature, top_p=llm.top_p, response_format=fmt, stream=True, extra_body=llm.extra_body)
            content, finish = [], None
            for chunk in stream:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.delta.content:
                    content.append(choice.delta.content)
                finish = choice.finish_reason or finish
            text = "".join(content)
            try:
                if finish == "length":
                    raise ValueError("finish_reason=length")
                return model_cls.model_validate_json(text)
            except ValueError as exc:
                last_error = exc
                print(f"  {model_cls.__name__}: retry after {str(exc)[:60]} ({len(text)} chars)", flush=True)
        raise last_error

    return invoke
