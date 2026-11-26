"""LLM with a provider fallback chain.

chat(history, system) -> {"text", "provider"}
history: [{"role": "user"|"assistant", "content": str}, ...]
"""
import logging
import re

from .config import SYSTEM_PROMPT, env, order, DEFAULT_LLM_ORDER

log = logging.getLogger("llm")


def _groq(history: list[dict], system: str) -> str:
    key = env("GROQ_API_KEY")
    if not key:
        raise RuntimeError("no GROQ_API_KEY")
    from groq import Groq

    res = Groq(api_key=key).chat.completions.create(
        model=env("GROQ_LLM_MODEL", "llama-3.3-70b-versatile"),
        messages=[{"role": "system", "content": system}, *history],
        temperature=0.4,
        max_tokens=300,
    )
    return res.choices[0].message.content


def _gemini(history: list[dict], system: str) -> str:
    key = env("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("no GEMINI_API_KEY")
    from google import genai
    from google.genai import types

    contents = [
        types.Content(role="model" if m["role"] == "assistant" else "user",
                      parts=[types.Part(text=m["content"])])
        for m in history
    ]
    res = genai.Client(api_key=key).models.generate_content(
        model=env("GEMINI_MODEL", "gemini-2.5-flash"),
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=system, temperature=0.4,
                                           max_output_tokens=300),
    )
    return res.text


def _openai_compatible(url: str, headers: dict, model: str, history, system, timeout: float = 60) -> str:
    import httpx

    r = httpx.post(
        url,
        headers=headers,
        json={"model": model, "messages": [{"role": "system", "content": system}, *history],
              "temperature": 0.4, "max_tokens": 300},
        timeout=httpx.Timeout(timeout, connect=2.0),
    )
    r.raise_for_status()
    content = r.json()["choices"][0]["message"]["content"]
    if not content:
        raise RuntimeError(f"{model} returned empty content")
    return content


def _sarvam(history: list[dict], system: str) -> str:
    key = env("SARVAM_API_KEY")
    if not key:
        raise RuntimeError("no SARVAM_API_KEY")
    return _openai_compatible("https://api.sarvam.ai/v1/chat/completions",
                              {"api-subscription-key": key},
                              env("SARVAM_LLM_MODEL", "sarvam-105b-conversations"), history, system,
                              float(env("SARVAM_LLM_TIMEOUT", "6")))


def _local(history: list[dict], system: str) -> str:
    # Any OpenAI-compatible local server (Ollama / vLLM / llama.cpp) (e.g. on a GPU box).
    return _openai_compatible(env("LOCAL_LLM_URL", "http://127.0.0.1:8792/v1/chat/completions"),
                              {}, env("LOCAL_LLM_MODEL", "qwen3.8-27b"), history, system,
                              float(env("LOCAL_LLM_TIMEOUT", "15")))


PROVIDERS = {"groq": _groq, "gemini": _gemini, "sarvam": _sarvam, "local": _local}


def chat(history: list[dict], system: str = SYSTEM_PROMPT) -> dict:
    errors = []
    for name in order("LLM_ORDER", DEFAULT_LLM_ORDER):
        try:
            return {"text": PROVIDERS[name](history, system).strip(), "provider": name}
        except Exception as e:
            log.warning("LLM %s failed: %s", name, e)
            errors.append(f"{name}: {e}")
    raise RuntimeError("all LLM providers failed: " + " | ".join(errors))


# ---------- streaming ----------
# OpenAI-compatible servers (llama.cpp local, Sarvam) can stream tokens. Others fall back to
# one-shot chat() and yield the whole reply as a single piece.
STREAMABLE = {
    "local": lambda: (env("LOCAL_LLM_URL", "http://127.0.0.1:8792/v1/chat/completions"), {},
                      env("LOCAL_LLM_MODEL", "qwen3.8-27b"), float(env("LOCAL_LLM_TIMEOUT", "15"))),
    "sarvam": lambda: ("https://api.sarvam.ai/v1/chat/completions",
                       {"api-subscription-key": env("SARVAM_API_KEY")},
                       env("SARVAM_LLM_MODEL", "sarvam-105b-conversations"),
                       float(env("SARVAM_LLM_TIMEOUT", "6"))),
}


def _stream_openai(url, headers, model, timeout, history, system, tools=None, calls_out=None,
                   tool_choice=None):
    """Yield text pieces. If `tools` is given and the model calls tools, the assembled calls
    [{"id","name","arguments"}] are appended to `calls_out` (no text is yielded for them)."""
    import json

    import httpx

    body = {"model": model, "stream": True, "temperature": 0.4, "max_tokens": 300,
            "messages": [{"role": "system", "content": system}, *history]}
    # Guard against loops (seen: the same sentence repeated until max_tokens).
    body["frequency_penalty"] = 0.4
    body["repeat_penalty"] = 1.15  # llama.cpp-specific; other servers ignore it
    if tools:
        body["tools"] = tools
        body["temperature"] = 0.2  # argument extraction wants determinism
        if tool_choice:
            body["tool_choice"] = tool_choice
    calls: dict[int, dict] = {}
    with httpx.stream("POST", url, headers=headers, json=body,
                      timeout=httpx.Timeout(timeout, connect=2.0)) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                delta = json.loads(data)["choices"][0].get("delta") or {}
            except (ValueError, KeyError, IndexError):
                continue
            for tc in delta.get("tool_calls") or []:
                c = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                c["id"] = tc.get("id") or c["id"]
                fn = tc.get("function") or {}
                c["name"] += fn.get("name") or ""
                c["arguments"] += fn.get("arguments") or ""
            if delta.get("content"):
                yield delta["content"]
    if calls_out is not None:
        calls_out.extend(c for _, c in sorted(calls.items()) if c["name"])


def stream_chat(history: list[dict], system: str = SYSTEM_PROMPT):
    """Yield (provider, text_piece). Falls through providers only if one fails BEFORE its first token."""
    errors = []
    for name in order("LLM_ORDER", DEFAULT_LLM_ORDER):
        started = False
        try:
            if name in STREAMABLE:
                if name == "sarvam" and not env("SARVAM_API_KEY"):
                    raise RuntimeError("no SARVAM_API_KEY")
                url, headers, model, timeout = STREAMABLE[name]()
                for piece in _stream_openai(url, headers, model, timeout, history, system):
                    started = True
                    yield name, piece
            else:
                text = PROVIDERS[name](history, system).strip()
                started = True
                yield name, text
            if started:
                return
            raise RuntimeError("empty reply")
        except Exception as e:
            if started:  # mid-reply failure: stop here rather than restart with another voice/LLM
                log.warning("LLM %s failed mid-stream: %s", name, e)
                return
            log.warning("LLM %s failed: %s", name, e)
            errors.append(f"{name}: {e}")
    raise RuntimeError("all LLM providers failed: " + " | ".join(errors))


# ---------- streaming with tools ----------
MAX_TOOL_ROUNDS = 3
HOLD_CHARS = 80
_SENT_DONE = re.compile(r"[.!?।॥](?:\s|$)")


def stream_turn(history: list[dict], system: str, use_tools: bool = True, shop: str = "demo",
                force_tool: bool = False, pre_tools: list | None = None):
    """Like stream_chat, but the model may call app/tools.py functions first.

    Yields events:
      {"type": "text", "text": piece, "provider": name}
      {"type": "tool", "name", "args", "result", "provider"}   (after the tool really ran)
    Provider fallback happens only before anything was yielded in a round, so a tool is never
    executed twice and a reply never switches voice mid-sentence.
    """
    import json

    from . import tools as T

    schemas = T.schemas() if use_tools else None
    msgs = list(history)
    if force_tool and msgs:
        # Ledger command: the model's own earlier replies ("...saved", "...correct?") make it imitate
        # instead of calling the tool. Give it ONLY the current sentence + earlier USER sentences as context.
        prev_user = [m["content"] for m in msgs[:-1] if m.get("role") == "user"][-3:]
        if prev_user:
            system = system + " Earlier the user said (for context only, already handled): " + " | ".join(prev_user)
        msgs = [msgs[-1]]
    if use_tools and msgs and msgs[-1].get("role") == "user":  # "ढाई सौ" -> "250" before the LLM sees it
        msgs[-1] = {**msgs[-1], "content": T.normalize_numbers(msgs[-1]["content"])}
    # Tool calls the SERVER already ran deterministically (e.g. yes/no to a pending entry): show them to
    # the model as if it had made them, so it only has to phrase the result.
    for i, (tname, targs, tresult) in enumerate(pre_tools or []):
        cid = f"call_pre_{i}"
        msgs.append({"role": "assistant", "content": None, "tool_calls": [{"id": cid, "type": "function",
                     "function": {"name": tname, "arguments": json.dumps(targs, ensure_ascii=False)}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": json.dumps(tresult, ensure_ascii=False)})
    spoken = False  # any text yielded in an earlier round (for a separating space)
    for rnd in range(MAX_TOOL_ROUNDS):
        offer = schemas if rnd < MAX_TOOL_ROUNDS - 1 else None
        # Ledger-type sentence: the model MUST call a tool in the first round (it otherwise sometimes
        # just *says* "saved" by imitating earlier replies in the history).
        choice = "required" if (force_tool and rnd == 0 and offer and not pre_tools) else None
        calls, text, errors, provider = [], "", [], None
        for name in order("LLM_ORDER", DEFAULT_LLM_ORDER):
            started = False
            calls.clear()
            try:
                if name in STREAMABLE:
                    if name == "sarvam" and not env("SARVAM_API_KEY"):
                        raise RuntimeError("no SARVAM_API_KEY")
                    url, headers, model, timeout = STREAMABLE[name]()
                    # Models sometimes say "I'm noting it down..." and THEN call the tool. Hold text
                    # until the first sentence is followed by more text (or HOLD_CHARS), so a preamble
                    # right before a tool call is dropped instead of spoken (design rule 3).
                    held, release = "", not offer
                    if choice:  # forced tool round: speak nothing before the call (held text is dropped)
                        release = False
                    for piece in _stream_openai(url, headers, model, timeout, msgs, system, offer, calls,
                                                tool_choice=choice):
                        if not release:
                            # more real text after a finished sentence = not a preamble
                            release = not choice and ((bool(piece.strip()) and bool(_SENT_DONE.search(held)))
                                                      or len(held) + len(piece) > HOLD_CHARS)
                            held += piece
                            if not release:
                                continue
                            piece, held = held, ""
                        if not started and spoken:
                            piece = " " + piece.lstrip()
                        started = True
                        text += piece
                        yield {"type": "text", "text": piece, "provider": name}
                    if held and not calls:  # short reply that never hit the release point
                        piece = (" " if spoken else "") + held
                        started = True
                        text += piece
                        yield {"type": "text", "text": piece, "provider": name}
                    elif held:
                        log.info("dropped pre-tool preamble: %r", held)
                elif rnd == 0:  # no tool support: plain reply, only possible before any tool ran
                    reply = PROVIDERS[name](msgs, system).strip()
                    started = True
                    yield {"type": "text", "text": reply, "provider": name}
                else:
                    raise RuntimeError("provider has no tool support")
                if started or calls:
                    provider = name
                    break
                raise RuntimeError("empty reply")
            except Exception as e:
                if started:
                    log.warning("LLM %s failed mid-stream: %s", name, e)
                    return
                log.warning("LLM %s failed: %s", name, e)
                errors.append(f"{name}: {e}")
        else:
            raise RuntimeError("all LLM providers failed: " + " | ".join(errors))
        spoken = spoken or bool(text)
        if not calls:
            return
        msgs.append({"role": "assistant", "content": text or None,
                     "tool_calls": [{"id": c["id"] or f"call_{rnd}_{i}", "type": "function",
                                     "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                                    for i, c in enumerate(calls)]})
        for i, c in enumerate(calls):
            result = T.run(c["name"], c["arguments"], shop=shop)
            log.info("tool %s(%s) -> %s", c["name"], c["arguments"], result)
            try:
                args = json.loads(c["arguments"] or "{}")
            except ValueError:
                args = c["arguments"]
            yield {"type": "tool", "name": c["name"], "args": args, "result": result, "provider": provider}
            msgs.append({"role": "tool", "tool_call_id": c["id"] or f"call_{rnd}_{i}",
                         "content": json.dumps(result, ensure_ascii=False)})


# ---------- availability (decides full vs offline mode) ----------
_avail_cache = {"t": 0.0, "v": []}


def available() -> list[str]:
    """LLM providers usable right now: local server answering /health, or cloud ones with a key set.
    Empty list = offline mode (rule-based khata brain, app/rules.py)."""
    import time

    import httpx

    if time.time() - _avail_cache["t"] < 20:
        return _avail_cache["v"]
    out = []
    for name in order("LLM_ORDER", DEFAULT_LLM_ORDER):
        if name == "local":
            base = env("LOCAL_LLM_URL", "http://127.0.0.1:8792/v1/chat/completions").split("/v1/")[0]
            try:
                if httpx.get(base + "/health", timeout=0.5).status_code == 200:
                    out.append(name)
            except Exception:
                pass
        elif name in ("sarvam", "groq", "gemini") and env(f"{name.upper()}_API_KEY"):
            out.append(name)
    _avail_cache.update(t=time.time(), v=out)
    return out
