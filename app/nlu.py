"""Khata understanding: several independent judges vote; code decides; models never calculate.

    understand(text, known_customers, prev_person) -> {"actions": [...], "judges": {...}}

Pipeline
  1. split the utterance into clauses ("रमेश से 300 हटाओ और राजू में 300 जोड़ो" -> 2 clauses)
  2. per clause, intent scores from
       A. semantic judge  - multilingual sentence embeddings, k-NN over an exemplar bank
       B. lexical judge   - character n-gram TF-IDF, k-NN over the same bank (robust to spelling)
       C. LLM judge       - optional; fills a JSON form (intent, name, amount, qty, rate). It EXTRACTS
                            numbers that were said; it never computes anything.
  3. slots by code: amount (qty x rate / number next to rupees / the only number), person (known customer,
     postposition rule, pronoun -> previous customer, or the LLM's reading)
  4. vote: weighted intent score; each action gets a decision:
       "execute"  - judges agree, score and margin above thresholds, slots complete
       "confirm"  - plausible but not certain -> read back and ask haan/na
       "ask"      - ledger intent but a slot is missing (name / amount)
     Non-ledger clauses get intent "other" and are handled by the conversational path.
"""
import json
import logging
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import ROOT, env

log = logging.getLogger("nlu")

INTENTS = ["credit", "payment", "balance", "total", "summary", "undo", "remind", "yes", "no", "other"]
LEDGER = {"credit", "payment", "balance", "total", "summary", "undo", "remind"}
NEEDS_PERSON = {"credit", "payment", "balance", "remind"}
NEEDS_AMOUNT = {"credit", "payment"}
BANK_PATH = ROOT / "nlu" / "data" / "bank.jsonl"

# weights / thresholds (tuned on the dev split by nlu/eval.py; overridable by env)
W_EMB = float(env("NLU_W_EMB", "0.45"))
W_LEX = float(env("NLU_W_LEX", "0.25"))
W_LLM = float(env("NLU_W_LLM", "0.30"))
TAU = float(env("NLU_TAU", "0.55"))       # min combined score to act without asking
TAU_MIN = float(env("NLU_TAU_MIN", "0.25"))  # below this the clause is not treated as a ledger instruction
MARGIN = float(env("NLU_MARGIN", "0.40"))  # min gap to the runner-up intent
MARGIN_READ_ONLY = float(env("NLU_MARGIN_READ_ONLY", "0.05"))  # answering a question nobody asked is also wrong
K = 3

_PRONOUN = re.compile(r"(?<!\S)(उसके|उसका|उसकी|उसको|उसे|उसने|उनका|उनके|उनको|उन्हें|उन्होंने|usko|uska|uske|usne|"
                      r"unka|unke|unko|unhe|him|her|his|their|he|she|they|them|hers)(?!\S)", re.I)
_SPLIT = re.compile(r"\s*(?:,\s*)?(?<!\S)(?:और|aur|फिर|phir|then|and|तथा|साथ ही|उसके बाद|अब|ab)(?!\S)\s*|\s*[,;]\s*", re.I)


# ------------------------------------------------------------------ exemplar bank
@lru_cache(maxsize=1)
def _bank():
    rows = []
    # clean exemplars + the same sentences as the offline speech model actually transcribes them
    # (speech-noise augmented exemplars were tried and made accuracy WORSE: clean bank only)
    for path in (BANK_PATH,):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if len(r["actions"]) == 1:
                a = r["actions"][0]
                rows.append((mask(r["text"], [a["person"]] if a.get("person") else []), a["intent"]))
    rows += _train_rows()
    if not rows:
        log.warning("NLU exemplar bank missing: %s", BANK_PATH)
    return [t for t, _ in rows], np.array([i for _, i in rows])


# message type (as generated per speaking style) -> intent the judges should learn
_TYPE_INTENT = {"credit": "credit", "credit_items": "credit", "missing_name": "credit", "missing_amt": "credit",
                "pron_credit": "credit", "payment": "payment", "pron_payment": "payment", "balance": "balance",
                "pron_balance": "balance", "total": "total", "summary": "summary", "undo": "undo", "remind": "remind",
                "yes": "yes", "no": "no", "unclear": "other", "chatter": "other", "chatter_name": "other",
                "chatter_num": "other"}


def _train_rows():
    """Dialect exemplars (nlu/dialect_train.json): sentences with <NAME>/<AMT> placeholders written by an LLM in 14
    speaking styles. Placeholders become the same mask tokens the judges see at run time. Sentences that also occur in
    the dev suite (dialect_bank.json) are dropped, so train and dev stay independent."""
    path = BANK_PATH.with_name("dialect_train.json")
    if env("NLU_TRAIN_BANK", "1") == "0" or not path.exists():
        return []
    train = json.loads(path.read_text(encoding="utf-8"))
    dev_path = BANK_PATH.with_name("dialect_bank.json")
    dev = set()
    if dev_path.exists():
        dev = {x for d in json.loads(dev_path.read_text(encoding="utf-8")).values() for v in d.values() for x in v}
    out = []
    for style, cells in train.items():
        for mtype, sents in cells.items():
            intent = _TYPE_INTENT.get(mtype)
            if not intent:
                continue
            for x in sents:
                if x in dev:
                    continue
                t = re.sub(r"<NAME2?>", NAME_MASK, x)
                t = re.sub(r"<(?:AMT2?|QTY|RATE)>", "#", t).replace("<ITEM>", "सामान")
                out.append((t, intent))
    return out


NAME_MASK = "ग्राहक"   # "customer"


def mask(text: str, names: list[str]) -> str:
    """Judges must decide on the SHAPE of the sentence, not on who or how much: customer names -> ग्राहक,
    numbers -> #. (Without this, the judges matched the name 'Raju' to exemplars that happened to be payments.)"""
    from . import tools as T
    t = T.normalize_numbers(text)
    words = re.findall(r"\S+", t)
    out = []
    for w in words:
        core = w.strip(",.!?।\"'")
        if core and any(T.names_match(core, n) for n in names if n and n != "<prev>"):
            w = w.replace(core, NAME_MASK)
        out.append(w)
    t = re.sub(r"\d+(?:\.\d+)?", "#", " ".join(out))
    if env("NLU_STRIP_PUNCT", "0") == "0":   # measured: stripping punctuation LOWERS accuracy (tuned with it)
        return t
    return re.sub(r"[?!।.,]+", " ", t).strip()    # "कितना बाकी है?" and "कितना बाकी है" must score the same


# ------------------------------------------------------------------ judge A: embeddings
class _Embedder:
    def __init__(self, name: str):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()
        self.dev = "cuda" if torch.cuda.is_available() and env("NLU_DEVICE", "auto") != "cpu" else "cpu"
        self.model.to(self.dev)
        self.prefix = "query: " if "e5" in name else ""
        self.cls = "LaBSE" in name

    def encode(self, texts: list[str]) -> np.ndarray:
        import torch

        out = []
        for i in range(0, len(texts), 64):
            b = self.tok([self.prefix + t for t in texts[i:i + 64]], padding=True, truncation=True,
                         max_length=64, return_tensors="pt").to(self.dev)
            with torch.inference_mode():
                h = self.model(**b).last_hidden_state
            if self.cls:
                v = h[:, 0]
            else:
                m = b["attention_mask"].unsqueeze(-1).float()
                v = (h * m).sum(1) / m.sum(1)
            out.append(torch.nn.functional.normalize(v, dim=-1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1))


@lru_cache(maxsize=4)
def _emb(name: str):
    e = _Embedder(name)
    texts, _ = _bank()
    return e, e.encode(texts) if texts else None


def _knn_scores(sims: np.ndarray, labels: np.ndarray) -> dict:
    out = {}
    for it in INTENTS:
        s = sims[labels == it]
        out[it] = float(np.sort(s)[-K:].mean()) if s.size else 0.0
    return out


def judge_semantic(clauses: list[str], model: str | None = None) -> list[dict]:
    model = model or env("NLU_EMBED", "intfloat/multilingual-e5-small")
    e, bank_vecs = _emb(model)
    if bank_vecs is None:
        return [{} for _ in clauses]
    _, labels = _bank()
    q = e.encode(clauses)
    return [_knn_scores(bank_vecs @ v, labels) for v in q]


# ------------------------------------------------------------------ judge B: character n-grams
@lru_cache(maxsize=1)
def _lex():
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts, _ = _bank()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=1)
    mat = vec.fit_transform([_norm_text(t) for t in texts]) if texts else None
    return vec, mat


def _norm_text(t: str) -> str:
    return t.lower()


def judge_lexical(clauses: list[str]) -> list[dict]:
    vec, mat = _lex()
    if mat is None:
        return [{} for _ in clauses]
    _, labels = _bank()
    q = vec.transform([_norm_text(c) for c in clauses])
    sims = (q @ mat.T).toarray()
    return [_knn_scores(s, labels) for s in sims]


# ------------------------------------------------------------------ judge D: grammatical cues ("word score")
# Not a dialect word list: direction comes from Hindi grammar - the postposition (को/में = to, ने/से = by/from)
# plus the verb's direction. One vote among the judges, never decisive alone.
_W = r"(?<![^\s,.!?।])"; _E = r"(?![^\s,.!?।])"  # word edges that work for Devanagari (Python \b doesn't)
_CUES = {
    "credit": [rf"{_W}(को|ko|में|mein|me|के नाम|ke naam){_E}.*\d", r"(उधार|udhaar|udhar|credit|क्रेडिट)",
               r"(जोड़|जोड|jod|add|plus|चढ़ा|चढा|chadha|डाल|daal|ले गया|ले गई|ले गए|le gaya|लिया|liya|took|सामान)"],
    "payment": [rf"{_W}(ने|ne){_E}.*(दिए|दिया|दिये|दे दिए|diye|diya|लौटा|lauta|जमा|jama|चुका|chuka|भर|paid)",
                rf"{_W}(से|se){_E}.*(हटा|घटा|काट|कम|hata|ghata|kaat|kam|minus|मिले|mile)",
                r"(paid|returned|deposit|repaid|wapas|वापस|लौटा|lauta|चुका|chuka|deduct|minus|subtract)",
                r"(बंद कर|बन्द कर|खत्म|ख़त्म|चुकता|चुकती|settle|settled|clear|साफ़ कर|साफ कर|band kar|khatam|chukta)",
                r"(गल्ले|गल्ला|गल्लो|कैश बॉक्स|कैश बाक्स|cash box|cashbox|तिजोरी|till).*(डाल|daal|रख|जमा|jama)"],
    "balance": [r"(कितना|कितने|kitna|kitne|how much).*(बाकी|बकाया|baaki|baki|bakaya|owe|due|pending|हिसाब|hisab|चढ़ा)",
                r"(बाकी|बकाया|owe|owes|due)"],
    "total": [r"(कुल|सब|सबका|सबको|पूरा|पूरी|पूरे|total|all|everyone|सारे).*(बाकी|बकाया|owe|due|pending|लेना)"],
    "summary": [r"(आज|today|aaj).*(कितना|how much|kitna|हिसाब)"],
    "undo": [r"(गलत|galat|undo|मिटा|mita|पिछली|पिछला|last entry|अभी लिखा)"],
    "remind": [r"(याद|yaad|remind|reminder|रिमाइंडर|मैसेज|message|whatsapp|व्हाट्स|वाट्स|वॉट्स|व्हॉट्स|व्हाट्|whats ?app|watsapp|vatsap)"],
}


def judge_cues(clauses: list[str]) -> list[dict]:
    from . import rules
    out = []
    for c in clauses:
        t = rules.T.normalize_numbers(rules.fix_asr(c)).lower()
        sc = {it: float(sum(bool(re.search(p, t, re.I)) for p in pats)) for it, pats in _CUES.items()}
        if sc["total"]:
            sc["balance"] *= 0.5        # "कुल कितना बाकी" is the shop total, not one person
        if sc["payment"] and sc["credit"]:
            sc["credit"] -= 0.5         # "X ne 500 diye, likh do": the payment verb outweighs "likh"
        out.append(sc)
    return out


def _probs(scores: dict, temp: float) -> dict:
    """Calibrate a judge's raw scores into probabilities over intents (softmax with a temperature),
    so judges with different scales (cosine ~0.9 vs counts 0-3) can be weighed fairly."""
    if not scores:
        return {it: 1.0 / len(INTENTS) for it in INTENTS}
    v = np.array([scores.get(it, 0.0) for it in INTENTS], dtype=float) / temp
    v = np.exp(v - v.max())
    return dict(zip(INTENTS, (v / v.sum()).tolist()))


T_SEM = float(env("NLU_T_SEM", "0.04"))
T_LEX = float(env("NLU_T_LEX", "0.05"))
T_CUE = float(env("NLU_T_CUE", "0.7"))
W_CUE = float(env("NLU_W_CUE", "0.45"))


# ------------------------------------------------------------------ judge C: LLM fills a JSON form
LLM_PROMPT = (
    "You convert what an Indian kirana shopkeeper SAID into a JSON list of actions for their credit book. "
    "Do NOT calculate anything and do NOT invent numbers: copy only numbers that were said (digits or words). "
    "If items were bought at a rate, give qty and rate separately (code multiplies). "
    "Intents: credit (customer took goods/money on credit, add to their dues: likh/jodo/chadha/daal/udhaar/add), "
    "payment (customer paid or the amount must be subtracted: lauta/jama/diye/hatao/ghatao/kaat/minus/kam), "
    "balance (how much a customer owes), total (total dues of the whole shop), summary (today's credit and "
    "receipts), undo (cancel/remove the LAST entry), remind (send a payment reminder), yes, no (answers to a "
    "question), other (anything not about the credit book). "
    "person = customer name in English letters, or \"<prev>\" for a pronoun like us/uske/uska/unka. "
    'Reply ONLY with JSON: {"actions": [{"intent": "...", "person": "... or null", "amount": number or null, '
    '"qty": number or null, "rate": number or null}]} - one action per thing they asked, in order.'
)


def judge_llm(text: str) -> list[dict] | None:
    """JSON actions from the first reachable LLM, or None. Same provider order as the chat path."""
    import httpx

    from . import llm as L

    # Only models that MEASURED well as ledger judges (nlu/eval.py): local Qwen-27B 96% exact / 2.7% wrong.
    # Sarvam-105B measured 73% / 18.5% wrong-execute -> excluded; the offline vote is safer than that.
    judges = [j.strip() for j in env("NLU_LLM_JUDGES", "local").split(",") if j.strip()]
    for name in L.available():
        if name not in L.STREAMABLE or name not in judges:
            continue
        url, headers, model, timeout = L.STREAMABLE[name]()
        body = {"model": model, "temperature": 0, "max_tokens": 300,
                "messages": [{"role": "system", "content": LLM_PROMPT}, {"role": "user", "content": text}]}
        if name == "local":
            body["response_format"] = {"type": "json_object"}
        try:
            for attempt in range(3):  # free tiers rate-limit bursts (HTTP 429): short backoff, then give up
                r = httpx.post(url, headers=headers, json=body, timeout=httpx.Timeout(timeout, connect=2.0))
                if r.status_code != 429:
                    break
                import time
                time.sleep(min(float(r.headers.get("retry-after", 1.0) or 1.0), 3.0) * (attempt + 1))
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"] or ""
            m = re.search(r"\{.*\}", content, re.S)
            acts = json.loads(m.group(0)).get("actions", []) if m else []
            return [a for a in acts if isinstance(a, dict) and a.get("intent") in INTENTS]
        except Exception as e:
            log.warning("LLM judge %s failed: %s", name, e)
    return None


# ------------------------------------------------------------------ slots (code)
def split_clauses(text: str) -> list[str]:
    from . import rules

    parts = [p.strip(" ,.।") for p in _SPLIT.split(text) if p and p.strip(" ,.।")]
    if len(parts) < 2:
        return [text]
    # only split when every part looks like its own instruction (has a number or a name)
    # split only when every part carries its own amount ("सोनू 4000, विक्रम 1800"); otherwise a comma is just
    # a pause inside one instruction ("रोहन ने 500 दिए, उनके खाते से घटा दो")
    ok = all(re.search(r"\d", rules.T.normalize_numbers(rules.fix_asr(p))) for p in parts)
    return parts if ok else [text]


def slot_amount(clause: str):
    from . import rules

    a = rules._amount(rules.fix_asr(clause))
    return None if a in (None, "ambiguous") else float(a)


_NOT_NAME_WORDS = {"mein", "main", "me", "account", "amount", "khata", "khate", "total", "minus", "plus", "credit",
                   "entry", "paid", "back", "रुपये", "पैसे", "खाते", "खाता", "में", "मे", "नाम", "उधार", "बकाया",
                   "हम", "मैं", "मै", "तुम", "आप", "वो", "वह", "ये", "यह", "इसे", "उसे", "बाई", "जी", "भाई", "भैया",
                   "hum", "main", "tum", "aap", "wo", "ye", "bai", "ji", "bhai",
                   "मिला", "मिलाके", "मिलाकर", "सब", "सबका", "सबको", "पूरा", "पूरी", "कुल", "दुकान", "आज", "कल",
                   "mila", "milake", "sab", "sabka", "poora", "pura", "kul", "dukan", "aaj", "kal",
                   "कितना", "कितने", "कितनी", "केतना", "kitna", "kitne", "रख", "रखा", "रखो", "दे", "ले", "दो",
                   "ग्राहक", "ग्राहकों", "ग्राहकां", "ग्राहकन", "customer", "customers", "सभी", "सारे", "बिल", "bill",
                   "pay", "owe", "owes", "he", "she", "him", "her", "them", "they", "his", "their", "pending", "unpaid"}


_ALL_WORDS = re.compile(r"(?<![^\s,.!?।])(सब|सबका|सबके|सबको|सारे|सभी|सारों|all|every|everyone|everybody|sab|sabka|sare|sabhi)"
                        r"(?![^\s,.!?।])", re.I)
_POSTPOS = {"को", "ने", "का", "की", "के", "से", "में", "मे", "पर", "ko", "ne", "ka", "ki", "ke", "se", "mein", "par"}


def slot_person(clause: str, known: list[str], prev: str | None):
    """Customer for this clause, by code: a known customer mentioned in the clause wins; then the word before
    a postposition (रमेश को / Soham ne); only if NO name is there does a pronoun mean the previous customer."""
    from . import rules, tools as T

    raw = re.findall(r"[^\s,.!?।]+", clause)
    # speech recognition splits names ("सोहम" -> "सो हम"): also try each pair of neighbouring words joined
    singles = [w for w in raw if w.lower() not in _NOT_NAME_WORDS]
    # a split name ("सो हम"): only a SHORT first piece + a second piece that is not a postposition (राजू+ने is not a name)
    pairs = [a + b for a, b in zip(raw, raw[1:]) if len(a) <= 3 and b not in _POSTPOS and a.lower() not in _NOT_NAME_WORDS]
    cands = singles + pairs
    best = None   # pick the BEST matching customer, not the first one in the list
    for k in known:
        for w in cands:
            core = w.strip(",.!?।")
            if len(core) < 3 or core.lower() in _NOT_NAME_WORDS:   # "रख" must never match "Rekha"
                continue
            if _close_name(core, k):
                q = (core in singles, T._name_key(core) == T._name_key(k), len(core))   # a real word beats a joined pair
                if best is None or q > best[0]:
                    best = (q, k)
    if best:
        return best[1]
    name = rules._name(rules.fix_asr(clause))
    if name and name.lower() not in _NOT_NAME_WORDS and not _PRONOUN.fullmatch(name):
        return name
    if name and name in raw:
        # speech recognition split a new name ("सोहम" -> "सो हम"): the word before the postposition is a
        # non-name; join it with the short word in front of it
        i = raw.index(name)
        if i > 0 and len(raw[i - 1]) <= 3 and raw[i - 1].lower() not in _NOT_NAME_WORDS:
            return raw[i - 1] + name
    if _PRONOUN.search(clause):
        return prev or "<prev>"
    return None


def _close_name(w: str, k: str) -> bool:
    from . import tools as T
    kw, kk = T._name_key(w), T._name_key(k)
    if len(kw) >= 3 and len(kk) >= 2 and T.names_match(w, k):
        return True
    # very short names (Sonu = 'sn'): same skeleton AND same 3-letter romanised start ("सोनो" ~ Sonu)
    norm = lambda x: T._roman(x).replace("oo", "u").replace("ee", "i").replace("ph", "f").replace("z", "j")  # noqa: E731
    rw, rk = norm(w), norm(k)
    return len(kk) == 2 and kw == kk and len(rw) >= 3 and rw[:3] == rk[:3]


def _names_in(clause: str, known: list[str]) -> list[str]:
    """Names to mask: known customers mentioned + the name the postposition rule finds."""
    from . import rules
    names = [k for k in known if any(_close_name(w, k) for w in re.findall(r"[^\s,.!?।]+", clause))]
    n = rules._name(rules.fix_asr(clause))
    if n and n.lower() not in _NOT_NAME_WORDS:
        names.append(n)
    return names


def same_person(a, b) -> bool:
    from . import tools as T

    return T.names_match(a, b)


# ------------------------------------------------------------------ verification helpers
def said_numbers(text: str) -> set:
    from . import rules, tools as T
    t = T.normalize_numbers(rules.fix_asr(text)).replace(",", "")
    nums = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", t)}
    if re.search(r"(?<!\S)(आधा|आधी|aadha|adha|half)(?!\S)", t, re.I):
        nums.add(0.5)
    if re.search(r"(?<!\S)(डेढ़|dedh)(?!\S)", t, re.I):
        nums.add(1.5)
    small = {"एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पाँच": 5, "पांच": 5, "छह": 6, "सात": 7, "आठ": 8, "नौ": 9, "दस": 10,
             "ek": 1, "do": 2, "teen": 3, "char": 4, "paanch": 5, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    for w in re.findall(r"[^\s,.!?।]+", t.lower()):
        if w in small:
            nums.add(float(small[w]))
    return nums


def said_person(text: str, person: str | None) -> bool:
    from . import tools as T
    if not person:
        return False
    if person == "<prev>":
        return bool(_PRONOUN.search(text))
    words = [w for w in re.findall(r"[^\s,.!?।]+", text) if w.lower() not in _NOT_NAME_WORDS]
    return any(T.names_match(w, person) for w in words if len(T._name_key(w)) >= 2 or len(T._roman(w)) >= 3)


_CONFLICTS = {frozenset(p) for p in (("credit", "payment"), ("undo", "no"), ("yes", "no"), ("undo", "payment"))}


def _scores(se: dict, le: dict, cu: dict | None = None) -> list:
    ps, pl = _probs(se, T_SEM), _probs(le, T_LEX)
    pc = _probs(cu, T_CUE) if cu is not None else None
    wc = W_CUE if pc is not None else 0.0
    tot = W_EMB + W_LEX + wc
    sc = {it: (W_EMB * ps[it] + W_LEX * pl[it] + (wc * pc[it] if pc else 0.0)) / tot for it in INTENTS}
    return sorted(sc.items(), key=lambda x: -x[1])


# ------------------------------------------------------------------ main entry
def understand(text: str, known: list[str] | None = None, prev: str | None = None,
               use_llm: bool = True, embed_model: str | None = None) -> dict:
    known = known or []
    llm_acts = judge_llm(text) if use_llm else None
    if llm_acts:
        return _understand_llm(text, llm_acts, known, prev, embed_model)
    return _understand_offline(text, known, prev, embed_model)


def _understand_llm(text, llm_acts, known, prev, embed_model):
    """LLM proposes; semantic+lexical judges verify the intent; code verifies every slot was actually SAID."""
    clauses = split_clauses(text)
    if len(clauses) != len(llm_acts):
        clauses = [text] * len(llm_acts)
    masked = [mask(c, _names_in(c, known) + [a.get("person") or "" for a in llm_acts]) for c in clauses]
    sem, lex, cue = judge_semantic(masked, embed_model), judge_lexical(masked), judge_cues(clauses)
    nums = said_numbers(text)
    actions = []
    for c, se, le, cu, la in zip(clauses, sem, lex, cue, llm_acts):
        intent = la["intent"]
        ranked = _scores(se, le, cu)
        top = [i for i, _ in ranked[:2]]
        # the judges may rank the LLM's intent second, but never accept it over a CONFLICTING first choice
        # (credit vs payment, undo vs no, yes vs no): that is exactly the mistake that hurts
        conflict = frozenset((ranked[0][0], intent)) in _CONFLICTS
        intent_ok = ranked[0][0] == intent or (intent in top and dict(ranked)[intent] >= 0.5 and not conflict)
        act = {"intent": intent, "clause": c, "score": round(dict(ranked).get(intent, 0), 3),
               "judges_top": ranked[0][0], "sources": {}}
        slots_ok, missing = True, False
        if intent in NEEDS_AMOUNT:
            from decimal import Decimal
            qty, rate, amt = la.get("qty"), la.get("rate"), la.get("amount")
            if isinstance(qty, (int, float)) and isinstance(rate, (int, float)) and qty and rate:
                act["amount"] = float(Decimal(str(qty)) * Decimal(str(rate)))       # code multiplies
                slots_ok &= float(rate) in nums and (float(qty) in nums or float(qty) == 1.0)
            elif isinstance(amt, (int, float)):
                act["amount"] = float(amt)
                slots_ok &= float(amt) in nums                                        # never an invented number
                if isinstance(qty, (int, float)) and qty and qty != 1:
                    slots_ok = False   # "2 packet, 20 rupees" - 20 each or 20 total? ask, don't guess
            else:
                code_amt = slot_amount(c)
                act["amount"] = code_amt
                missing = code_amt is None
        if intent in NEEDS_PERSON:
            p = la.get("person")
            if p == "<prev>" or (not p and _PRONOUN.search(c)):
                p = prev or "<prev>"
                slots_ok &= bool(_PRONOUN.search(text))
            elif p:
                slots_ok &= said_person(text, p)
                stored = next((k for k in known if T_names_match(k, p)), None)       # existing customer's spelling
                if stored:
                    p = stored
                else:  # new customer: keep the spelling the user actually said (रमेश, not Ramesh) for the voice
                    spoken = next((w for w in re.findall(r"[^\s,.!?।]+", text)
                                   if w.lower() not in _NOT_NAME_WORDS and T_names_match(w, p)), None)
                    p = spoken or p
            else:
                p = slot_person(c, known, prev)
                missing = missing or not p
            act["person"] = p
        if intent in NEEDS_AMOUNT and len(set(re.findall(r"\d+(?:\.\d+)?", rules_fix(c)))) > 1 \
                and not (isinstance(la.get("qty"), (int, float)) and isinstance(la.get("rate"), (int, float))):
            slots_ok = False        # two numbers but no clear quantity x rate: read it back
        direction_said = intent not in NEEDS_AMOUNT or cu.get(intent, 0) > 0
        if intent not in LEDGER:
            act["decision"] = "pass"
        elif missing:
            act["decision"] = "ask"
        else:
            # money only moves on its own when the direction was actually SAID ("सोनू 4000" alone: ask)
            act["decision"] = "execute" if (intent_ok and slots_ok and direction_said) else "confirm"
        act["verified"] = {"intent": intent_ok, "slots": slots_ok}
        actions.append(act)
    return {"actions": actions, "clauses": clauses, "llm": llm_acts, "mode": "llm+verify"}


def T_names_match(a, b):
    from . import tools as T
    return T.names_match(a, b)


def _understand_offline(text, known, prev, embed_model):
    """No LLM: semantic + lexical vote for the intent, code for the slots."""
    clauses = split_clauses(text)
    masked = [mask(c, _names_in(c, known)) for c in clauses]
    sem, lex, cue = judge_semantic(masked, embed_model), judge_lexical(masked), judge_cues(clauses)
    actions = []
    for c, se, le, cu in zip(clauses, sem, lex, cue):
        ranked = _scores(se, le, cu)
        (best, s1), (_, s2) = ranked[0], ranked[1]
        sc = dict(ranked)
        if best in ("balance", "total") and ranked[1][0] in ("balance", "total"):
            # Judges often can't tell "how much does Ramesh owe" from "how much do ALL owe" - and don't have to:
            # when exactly those two compete, measure the margin against every OTHER intent, and let a KNOWN
            # customer in the sentence (or a pronoun) pick 'balance'. Needs a big margin; otherwise unchanged.
            others = max(v for k, v in sc.items() if k not in ("balance", "total"))
            if s1 >= 0.30 and s1 - others >= 0.20:
                s2 = others
                words = re.findall(r"[^\s,.!?।]+", c)
                known_named = any(_close_name(w, k) for k in known for w in words
                                  if len(w) >= 3 and w.lower() not in _NOT_NAME_WORDS)
                if known_named or _PRONOUN.search(c):
                    best = "balance"
        if s1 < TAU_MIN:   # nobody is confident it is a ledger instruction at all -> it isn't one
            best = "other"
        act = {"intent": best, "clause": c, "score": round(s1, 3), "margin": round(s1 - s2, 3)}
        if best in NEEDS_AMOUNT:
            act["amount"] = slot_amount(c)
        if best in NEEDS_PERSON:
            act["person"] = slot_person(c, known, prev)
        if best == "total" and any(_close_name(w, k) for k in known for w in re.findall(r"[^\s,.!?।]+", c)
                                   if len(w) >= 3 and w.lower() not in _NOT_NAME_WORDS) \
                and not _ALL_WORDS.search(c):
            best = act["intent"] = "balance"      # "Arjun ka total unpaid amount": Arjun's total, not the shop's
            act["person"] = slot_person(c, known, prev)
        if best == "balance" and not act.get("person") and cu.get("total", 0) > 0:
            best = act["intent"] = "total"   # "सबका कितना बाकी है": a question about EVERYONE, nobody named
        if best not in LEDGER:
            act["decision"] = "pass"
        elif (best in NEEDS_PERSON and not act.get("person")) or (best in NEEDS_AMOUNT and act.get("amount") is None):
            act["decision"] = "ask"
        else:
            need = MARGIN_READ_ONLY if best in ("balance", "total", "summary", "remind") else MARGIN
            act["decision"] = "execute" if s1 - s2 >= need else "confirm"   # calibrated margin (TAU_MIN gates above)
            if best in NEEDS_AMOUNT and not cu.get(best, 0) > 0:
                act["decision"] = "confirm"   # direction (credit/payment) was never said: read back, don't guess
            if best in NEEDS_AMOUNT and len(set(re.findall(r"\d+(?:\.\d+)?", rules_fix(c)))) > 1:
                act["decision"] = "confirm"   # two numbers ("4 इकाई 40 रुपये"): quantity x rate? total? read it back
            if best in NEEDS_AMOUNT and _COUNT_NO_RATE.search(rules_fix(c)) and not _RATE.search(rules_fix(c)):
                act["decision"] = "confirm"   # "2 packet biscuit, 20 rupees": each or total? read back, don't guess
        actions.append(act)
    return {"actions": actions, "clauses": clauses, "llm": None, "mode": "offline-vote"}


_UNITS = r"(?:किलो|kilo|kg|लीटर|litre|liter|पैकेट|packet|दर्जन|dozen|पीस|piece|pcs|बोरी|टुकड़ा|tukda|बोतल|bottle)"
_COUNT_NO_RATE = re.compile(rf"(\d+(?:\.\d+)?|एक|दो|तीन|चार|पाँच|पांच|आधा|आधी|do|teen|char)\s*{_UNITS}", re.I)
_RATE = re.compile(rf"(प्रति|per|हर|each|/\s*{_UNITS}|रुपये\s*{_UNITS}|rupaye\s*{_UNITS}|के\s*भाव|bhav|रेट|rate)", re.I)


def rules_fix(t: str) -> str:
    from . import rules, tools as T
    return T.normalize_numbers(rules.fix_asr(t))
