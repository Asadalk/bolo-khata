# Grounded facts: how to wire it in

Module: `app/knowledge.py` (stdlib only, <1 ms per lookup). Data: `knowledge/*.json`.
Eval: `./env/bin/python scripts/eval_grounding.py` (`--no-llm` for retrieval only) → `knowledge/results/grounding_eval.json`.

## 1. Per turn: append the facts block to the system prompt (required)

In the turn handler (`/api/turn_stream` and `/api/turn`), after STT gives `transcript` and `lang`:

```python
from .knowledge import facts_block, unlisted_numbers

facts = facts_block(transcript, lang)                       # always returns a string
system = system_for(lang, tools=use_tools) + facts          # facts go LAST (after language + tool rules)
```

`facts_block` always returns text. When nothing matches, it returns a short "never invent a number; emergency is 112" rule.
Only `verified: true` entries can put numbers into the prompt. Unverified entries that have numbers are never shown.
For multi-turn chats, run the lookup on the latest user utterance. If the follow-up is vague ("aur number?"),
run it on `previous_user_text + " " + transcript`.

## 2. Post-check before TTS (recommended, cheap)

Replies are streamed sentence by sentence, so check each chunk before it is sent to TTS:

```python
bad = unlisted_numbers(chunk, facts)        # phone/helpline-like numbers not in this turn's facts
if bad:
    log.warning("unlisted number(s) %s in reply", bad)
    chunk = SAFE_LINE[lang]                  # e.g. "Please check the official website for the number."
```

It ignores amounts (₹6000, "500 रुपये", "5 lakh"), short numbers (<3 digits) and Indic digits that match a listed number.
Known false positive: a bare year like "2024" with no unit word after it gets flagged.
Numbers spelled out as words ("एक नौ तीन शून्य") are not detected.

## 3. Optional: as a tool (if tool calling is on)

`knowledge.TOOL_SPEC` (OpenAI function schema, name `official_info`) and `knowledge.tool_official_info(query, lang)`
return `{"ok", "facts": [...]}`. Keep step 1 anyway. The system-prompt block works even when the model skips the tool.

## Editing data

Add or modify entries in `knowledge/*.json`. Every entry needs `id, track, kind, title, fact, numbers, urls, aliases{lang:[...]}, source, verified`.
Set `verified: true` only after checking an official .gov.in/.nic.in page, and add a `checked` note.
Aliases: give native-script words (they are substring-matched, so stems work) plus romanised Hinglish (matched on word
prefixes after a spelling skeleton, so bijlee/bijli and aadhar/aadhaar are treated as the same).
Re-run `scripts/eval_grounding.py --no-llm` after every edit. `knowledge.reload()` clears the cache in a running server.
