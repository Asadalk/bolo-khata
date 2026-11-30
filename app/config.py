import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
# Every model download stays inside the project folder.
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf"))


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


# Defaults that work with NO keys (on-device first where it matters). Overridable via env / .env.
DEFAULT_STT_ORDER = "sarvam,groq,local"
DEFAULT_LLM_ORDER = "sarvam,groq,gemini"
DEFAULT_TTS_ORDER = "kokoro,sarvam"


def order(name: str, default: str) -> list[str]:
    return [p.strip() for p in env(name, default).split(",") if p.strip()]


# The one place the "product" lives. On PS day, mostly this changes.
SYSTEM_PROMPT = env(
    "SYSTEM_PROMPT",
    "You are a helpful voice assistant for people in India. "
    "Replies are spoken aloud, so keep them short (1-3 sentences), "
    "no markdown, no lists, no emojis. Never claim to have done an action (like setting a reminder) "
    "unless a tool result confirms it.",
)

# Appended when tools are offered (local llama.cpp / Sarvam). Design rule: code does all maths.
TOOL_RULES = env(
    "TOOL_RULES",
    "You have tools for the shop udhaar/khata ledger, reminders and a calculator. Call a tool whenever the "
    "user wants to record, check or compute something (call it directly, with no text before the call); never do "
    "arithmetic yourself and never invent a number, date or balance that is not in a tool result. If an amount, "
    "name or time is missing, ask for it instead of guessing. After a tool result, answer in ONE short sentence "
    "with the exact numbers from it, written as digits; say rupees only when the number is money. "
    "If a result has needs_confirmation, nothing is saved yet: ask the user its ask_user question in one short "
    "sentence (repeat the name and amount) and do NOT say it was saved. When the user then answers yes/haan/sahi "
    "call ledger_confirm(answer='yes') (add person if they chose a name), or answer='no' for nahi/galat. "
    "If a tool says ok=false for another reason, say it was NOT done and why.",
)
TOOLS_ENABLED = env("TOOLS_ENABLED", "1") not in ("0", "false", "no")


LANG_NAMES = {
    "hi-IN": "Hindi (Devanagari script)", "en-IN": "English", "bn-IN": "Bengali (Bengali script)",
    "ta-IN": "Tamil (Tamil script)", "te-IN": "Telugu (Telugu script)", "kn-IN": "Kannada (Kannada script)",
    "ml-IN": "Malayalam (Malayalam script)", "mr-IN": "Marathi (Devanagari script)",
    "gu-IN": "Gujarati (Gujarati script)", "pa-IN": "Punjabi (Gurmukhi script)", "od-IN": "Odia (Odia script)",
}


def system_for(lang: str, base: str = SYSTEM_PROMPT, tools: bool = False) -> str:
    """Language is decided by STT, not guessed by the LLM."""
    name = LANG_NAMES.get(lang)
    if tools:
        base = base + " " + TOOL_RULES
    return base + (f" The user is speaking {name}. Reply ONLY in {name}." if name else "")


def cpu_budget() -> int:
    """CPUs this process may really use. In Docker with --cpus / compose limits, os.cpu_count() still reports
    every host core; starting that many threads under a smaller quota makes everything SLOWER (throttling)."""
    n = os.cpu_count() or 4
    try:
        n = min(n, len(os.sched_getaffinity(0)))
    except Exception:
        pass
    for path in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
        try:
            txt = Path(path).read_text().split()
            if path.endswith("cpu.max") and txt[0] != "max":
                n = min(n, max(1, int(int(txt[0]) / int(txt[1]))))
            elif path.endswith("quota_us") and int(txt[0]) > 0:
                period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
                n = min(n, max(1, int(txt[0]) // period))
        except Exception:
            continue
    cap = int(env("MAX_THREADS", "0"))      # 0 = no fixed cap: use every CPU the machine / container really offers
    return max(1, min(n, cap) if cap > 0 else n)
