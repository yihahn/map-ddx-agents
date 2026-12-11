import os
from typing import Any

from langchain_core.outputs import ChatResult
from langchain_openai import ChatOpenAI

from .backends import THINKING

# Input: the same constructor arguments as ChatOpenAI; LLM_THINKING (modules/backends.py) and
# LLM_FALLBACK_EFFORT (default "medium") from the environment. Output: a ChatOpenAI whose every
# call, when thinking is on, is retried once at the fallback effort if the first answer came back
# unusable — empty content with no tool call, or cut off at the length limit.
# Algorithm: at xhigh the model can spend its whole budget reasoning and return nothing, which a
# structured-output call then fails to parse and takes its branch down with it (2026-11-18, the
# HyperAgents runs on qwen38-flash-next lost 5 of 7 answers that way). The retry keeps thinking on
# and only lowers reasoning_effort, by overriding extra_body for that one request, so the node code
# (with_structured_output, bind, invoke) needs no change.

FALLBACK_EFFORT = os.environ.get("LLM_FALLBACK_EFFORT", "medium")
_FALLBACK_BODY = {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": FALLBACK_EFFORT}


def _unusable(result: ChatResult) -> bool:
    gen = result.generations[0]
    msg = gen.message
    finish = (gen.generation_info or {}).get("finish_reason")
    empty = not str(msg.content or "").strip() and not getattr(msg, "tool_calls", None)
    return empty or finish == "length"


class ThinkingFallbackChatOpenAI(ChatOpenAI):
    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        if THINKING and FALLBACK_EFFORT and _unusable(result):
            print(f"[llm] 빈 답·잘림 → thinking 유지, reasoning_effort={FALLBACK_EFFORT} 로 1회 재요청", flush=True)
            result = super()._generate(messages, stop=stop, run_manager=run_manager,
                                       **{**kwargs, "extra_body": _FALLBACK_BODY})
        return result

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        result = await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
        if THINKING and FALLBACK_EFFORT and _unusable(result):
            print(f"[llm] 빈 답·잘림 → thinking 유지, reasoning_effort={FALLBACK_EFFORT} 로 1회 재요청", flush=True)
            result = await super()._agenerate(messages, stop=stop, run_manager=run_manager,
                                              **{**kwargs, "extra_body": _FALLBACK_BODY})
        return result
