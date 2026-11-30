"""Offline khata brain: no AI model, no keys.

Used when no LLM is reachable (Docker on a laptop without keys/GPU), and as a safety net.
Understands the common shop-counter sentences in Hindi (Devanagari), Hinglish and English, runs the
SAME tools as the LLM path (app/tools.py), and answers from fixed templates.

    parse("रमेश को पाँच सौ उधार लिख दो")  -> ("ledger_add", {"person": "रमेश", "kind": "credit", "amount": 500})
    reply("ledger_add", args, result, "hi-IN") -> "रमेश के 500 रुपये उधार लिख दिए। कुल बाकी 500 रुपये।"
"""
import re
from decimal import Decimal

from . import tools as T

# ------------------------------------------------------------------ vocabulary
POSTPOS = {"को", "ने", "का", "की", "के", "से", "में", "ko", "ne", "ka", "ki", "ke", "se", "mein", "me"}
HONORIFIC = {"जी", "भाई", "भैया", "दीदी", "बहन", "साहब", "बाई", "bai", "बाबू", "babu", "ji", "bhai", "bhaiya", "didi", "behen", "sahab", "sir"}
NOT_NAMES = {
    "आज", "कल", "सब", "कुल", "मुझे", "मेरा", "मेरे", "उस", "इस", "उन", "किस", "किसी", "दुकान", "खाते", "खाता", "पैसे",
    "रुपये", "रुपए", "उधार", "हिसाब", "aaj", "kal", "sab", "kul", "mujhe", "mera", "mere", "us", "is", "kis",
    "dukaan", "dukan", "khate", "khata", "paise", "rupaye", "rupees", "udhaar", "udhar", "hisaab", "total",
    "the", "a", "an", "my", "me", "today", "yesterday", "it", "how", "much", "what", "rs", "inr",
}
PAY = re.compile(r"(हटा|घटा|कम कर|काट|ghata|hata|kam kar|kaat|minus|deduct|subtract|remove|"
                 r"लौटा|लोटा|लौटाए|लौटाये|लौटाया|जमा|वापस|वापिस|चुका|चुकाए|मिले|मिल गए|भर दिए|lauta|lota|lautaye|"
                 r"lautaya|jama|wapas|wapis|chuka|chukaye|mile|bhar diye|"
                 r"paid|returned|gave back|received|repaid|deposit)", re.I)
CREDIT = re.compile(r"(उधार|उधारी|लिख|लिया|ले गया|ले गए|ले गई|डाल|जोड़|जोड|सामान|udhaar|udhar|likh|liya|"
                    r"le gaya|le gaye|daal|dal do|jod|saman|samaan|took|add|credit|write)", re.I)
ASK = re.compile(r"(कितना|कितने|कितनी|बताओ|बताइए|बाकी|बाक़ी|हिसाब|kitna|kitne|batao|baaki|baki|hisaab|hisab|"
                 r"how much|balance|owe|owes|due|outstanding)", re.I)
TODAY = re.compile(r"(आज|aaj|today)", re.I)
YESTERDAY = re.compile(r"(कल का|पिछले दिन|kal ka|yesterday)", re.I)
TOTAL = re.compile(r"(कुल|सब|सबका|सारे|सभी|kul|sab|sabka|saare|total|everyone|all customers)", re.I)
UNDO = re.compile(r"(गलत हो गया|गलत|हटा दो|हटाओ|मिटा|कैंसल|undo|galat|hata do|hatao|mita|cancel|remove last|delete last)", re.I)
REMIND = re.compile(r"(याद दिला|या दिला|दिलाओ|दिलाना|दिला दो|रिमाइंडर|मैसेज भेज|yaad dila|yaad|dilao|dilana|"
                    r"reminder|remind|message bhej|whatsapp|व्हाट्स|वाट्स|वॉट्स|व्हॉट्स|व्हाट्|whats ?app|watsapp|vatsap)", re.I)
HELP = re.compile(r"(क्या कर सकते|मदद|कैसे|help|what can you|kya kar sakte|madad|kaise)", re.I)


# Common speech-to-text slips on shop vocabulary (small Whisper on CPU, noisy shops). Word-level only.
ASR_FIX = {"उदार": "उधार", "उद्धार": "उधार", "उधर": "उधार", "बागी": "बाकी", "बाक़ी": "बाकी", "बाकि": "बाकी",
           "कलत": "गलत", "गल्त": "गलत", "सो": "सौ", "सोका": "सौ का", "सौका": "सौ का", "सालिख": "सौ लिख",
           "लोटा": "लौटा", "लौटादिए": "लौटा दिए", "दीदो": "दे दो", "देदो": "दे दो", "न्या": "नया", "नय": "नया", "नेया": "नया", "नयाँ": "नया", "आदा": "आधा", "बिकाया": "बकाया", "हता": "हटा", "हटाव": "हटाओ", "गटाव": "घटाओ", "गटाओ": "घटाओ", "घटाव": "घटाओ", "खाती": "खाते", "खातिमे": "खाते में", "खातेमे": "खाते में", "मी": "में", "पुरा": "पूरा", "तेरहा": "तेरह", "जोडो": "जोड़ो", "जोड़ओ": "जोड़ो", "बकाय": "बकाया", "बकाया।": "बकाया", "आद्धा": "आधा", "गी": "घी", "चहे": "छह", "छे": "छह",
           "छः": "छह", "चह": "छह",
           "लिख हो": "लिख दो", "डो": "दो",
           "हजार": "हज़ार", "हैजार": "हज़ार", "हैज़ार": "हज़ार", "हज्जार": "हज़ार", "आथ": "आठ", "साथ सौ": "सात सौ",
           "पांच": "पाँच", "दोसौ": "दो सौ", "तीनसौ": "तीन सौ", "हां": "हाँ", "हा": "हाँ", "जामा": "जमा", "हिसाभ": "हिसाब", "रूपये": "रुपये"}


def _fix_word(w: str) -> str:
    core = w.strip(",.!?।")
    if core in ASR_FIX:
        return w.replace(core, ASR_FIX[core])
    # short words starting with हाँ/हां are a yes ("हाँग", "हांजी")
    if len(core) <= 5 and (core.startswith("हाँ") or core.startswith("हां")):
        return "हाँ"
    return w


def fix_asr(text: str) -> str:
    t = " ".join(_fix_word(w) for w in text.split())
    for a, b in (("लिख हो", "लिख दो"), ("तो सौ", "दो सौ"), ("तो सो", "दो सौ"), ("जोड़ ओ", "जोड़ो")):  # multi-word slips
        t = t.replace(a, b)
    return t


def _words(text: str) -> list[str]:
    return re.findall(r"[^\s,.!?।॥\"'()]+", text)


_SMALL = {"एक": "1", "दो": "2", "तीन": "3", "चार": "4", "पाँच": "5", "पांच": "5", "छह": "6", "छः": "6", "सात": "7",
          "आठ": "8", "नौ": "9", "दस": "10", "आधा": "0.5", "ek": "1", "do": "2", "teen": "3", "char": "4", "chaar": "4",
          "paanch": "5", "panch": "5", "chhe": "6", "saat": "7", "aath": "8", "nau": "9", "das": "10", "aadha": "0.5",
          "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "half": "0.5"}
_UNIT = r"(?:किलो|kilo|kg|लीटर|litre|liter|पैकेट|packet|दर्जन|dozen|पीस|piece|pcs)"


def _amount(text: str):
    """Rupee amount: qty x rate ("2 kilo ... 50 rupaye kilo"), else the number next to ₹/rupaye,
    else the only number."""
    t = T.normalize_numbers(text).replace(",", "")
    # small number words are left alone by normalize_numbers ("likh do"); before a unit they are quantities
    t = re.sub(rf"(?<!\S)({'|'.join(_SMALL)})\s+(?={_UNIT})", lambda m: _SMALL[m.group(1).lower()] + " ", t, flags=re.I)
    qr = re.search(rf"(\d+(?:\.\d+)?)\s*{_UNIT}.*?(\d+(?:\.\d+)?)\s*(?:₹|रुपये|रुपए|rupaye|rupees|rs)?\s*"
                   rf"(?:प्रति|per|ek|एक|/)?\s*{_UNIT}", t, re.I)
    if qr:
        return Decimal(qr.group(1)) * Decimal(qr.group(2))
    near = re.search(r"(?:₹|rs\.?|inr)\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(?:₹|रुपये|रुपए|रुपया|रूपये|rupaye|rupay|"
                     r"rupees|rupee|rs\b|rs\.)", t, re.I)
    if near:
        return Decimal(near.group(1) or near.group(2))
    nums = re.findall(r"\d+(?:\.\d+)?", t)
    if len(nums) == 1:
        return Decimal(nums[0])
    return None if not nums else "ambiguous"


def _name(text: str):
    """Customer name: the word before a Hindi postposition (को/ने/का/से...), or after to/for/remind in English."""
    w = _words(T.normalize_numbers(text))
    low = [x.lower() for x in w]
    for i, x in enumerate(low):
        if x in POSTPOS and i > 0:
            j = i - 1
            while j >= 0 and low[j] in HONORIFIC:
                j -= 1
            if j >= 0 and low[j] not in NOT_NAMES and not re.fullmatch(r"\d+(\.\d+)?", low[j]):
                return w[j]
    # English names are Capitalised in speech-to-text output; lower-case words after "to/for" ("to pay") are not names
    m = re.search(r"\b(?:to|for|remind|from|does|of)\s+([A-Z][a-z]+)", text)
    if m and m.group(1).lower() not in NOT_NAMES:
        return m.group(1)
    m = re.search(r"\b([A-Z][a-z]+)\s+(?:paid|owes|took|returned|has|gave)\b", text)
    if m and m.group(1).lower() not in NOT_NAMES:
        return m.group(1)
    return None


def _has_post(text: str, *posts: str) -> bool:
    low = [x.lower() for x in _words(text)]
    return any(p in low for p in posts)


# ------------------------------------------------------------------ parse
def parse(text: str):
    """-> (tool_name, args) | ("ask", {"missing": "amount"|"name"|"which_amount"}) | ("help", {}) | None"""
    t = fix_asr(text.strip())
    if not t:
        return None
    name, amount = _name(t), _amount(t)

    if REMIND.search(t) and name:
        return "payment_reminder", {"person": name}
    if UNDO.search(t) and not amount:
        return "ledger_undo", ({"person": name} if name else {})
    if ASK.search(t) and amount is None:
        if name:
            return "ledger_balance", {"person": name}
        if TODAY.search(t) or YESTERDAY.search(t):
            return "ledger_summary", {"day": "yesterday" if YESTERDAY.search(t) else "today"}
        if TOTAL.search(t) or ASK.search(t):
            return "ledger_balance", {}
    if amount is None and (TODAY.search(t) and (CREDIT.search(t) or ASK.search(t))):
        return "ledger_summary", {"day": "today"}

    gave = re.search(r"(दिए|दिये|दिया|दे दिए|दे गया|दे गए|diye|diya|de diye|de gaya|de gaye|gave)", t, re.I)
    is_pay = (bool(PAY.search(t)) or (gave and not CREDIT.search(t))) and (_has_post(t, "ने", "ne", "से", "se") or re.search(r"\b(paid|returned|repaid)\b", t, re.I))
    is_credit = bool(CREDIT.search(t)) or _has_post(t, "को", "ko") or re.search(r"\b(add|to)\b", t, re.I)
    if (is_pay or is_credit) and (name or amount is not None):
        if amount == "ambiguous":
            return "ask", {"missing": "which_amount", "person": name}
        if amount is None:
            return "ask", {"missing": "amount", "person": name}
        if not name:
            return "ask", {"missing": "name", "amount": amount}
        return "ledger_add", {"person": name, "kind": "payment" if is_pay else "credit", "amount": float(amount)}
    if HELP.search(t):
        return "help", {}
    return None


# ------------------------------------------------------------------ replies
def _r(x) -> str:
    d = Decimal(str(x))
    return str(int(d)) if d == d.to_integral() else f"{d:.2f}"


def reply(tool: str, args: dict, res: dict, lang: str) -> str:
    en = lang == "en-IN"
    p = res.get("person") or args.get("person") or ""
    if tool == "help" or tool is None:
        return ("I keep your shop's credit book. Say, for example: add 500 to Ramesh, Ramesh paid 200, "
                "how much does Ramesh owe, or today's total." if en else
                "मैं आपका उधार खाता संभालता हूँ। बोलिए, जैसे: रमेश को पाँच सौ उधार लिख दो, सुरेश ने दो सौ लौटाए, "
                "या रमेश का कितना बाकी है।")
    if tool == "ask":
        miss = args.get("missing")
        if miss == "name":
            return f"Whose account should {_r(args['amount'])} rupees go to?" if en else \
                f"{_r(args['amount'])} रुपये किसके नाम लिखूँ?"
        if miss == "which_amount":
            return "Please say the amount once more, just the total." if en else "कुल कितने रुपये? एक बार फिर बताइए।"
        return f"How much for {p}?" if (en and p) else ("How much?" if en else (f"{p} के कितने रुपये?" if p else "कितने रुपये?"))

    if res.get("needs_confirmation") and tool in ("ledger_balance", "payment_reminder"):
        heard, cands = res.get("heard_name") or args.get("person", ""), res.get("candidates") or []
        return (f"No account for {heard}. Did you mean {' or '.join(cands)}?" if en else
                f"{heard} नाम का कोई खाता नहीं मिला। क्या आपका मतलब {' या '.join(cands)} से है?")
    if res.get("needs_confirmation"):
        pend = res.get("pending", {})
        amt, kind = _r(pend.get("amount", 0)), pend.get("kind")
        cands = res.get("candidates") or []
        if cands:
            return (f"Is this {' or '.join(cands)}, or a new customer {p}? {amt} rupees." if en else
                    f"{' या '.join(cands)}, या नए ग्राहक {pend.get('person', p)}? {amt} रुपये।")
        if "no_account_payment" in (res.get("reasons") or []):
            who = pend.get("person", p)
            return (f"There is no account for {who}; nothing was deducted. Open a new account with an advance of "
                    f"{amt} rupees? Say yes or no." if en else
                    f"{who} नाम का कोई खाता नहीं है, कुछ नहीं घटाया। क्या नया खाता खोलकर {amt} रुपये एडवांस जमा करूँ? "
                    f"हाँ या ना बोलिए।")
        new = "new_customer" in (res.get("reasons") or [])
        if en:
            return (f"{'New customer ' if new else ''}{pend.get('person', p)}, {amt} rupees "
                    f"{'credit' if kind == 'credit' else 'payment'}. Correct? Say yes or no.")
        return (f"{'नए ग्राहक ' if new else ''}{pend.get('person', p)}, {amt} रुपये "
                f"{'उधार' if kind == 'credit' else 'जमा'}। सही है? हाँ या ना बोलिए।")

    if not res.get("ok"):
        err = res.get("error", "")
        if "no account" in err:
            return f"No account found for {args.get('person', '')}." if en else f"{args.get('person', '')} नाम का कोई खाता नहीं मिला।"
        if "nothing is waiting" in err:
            return "There is nothing waiting for confirmation." if en else "अभी कुछ भी पुष्टि के लिए बाकी नहीं है।"
        if "empty" in err:
            return "The book is empty." if en else "खाता अभी खाली है।"
        return "Sorry, that did not work. Please say it again." if en else "माफ़ कीजिए, नहीं हो पाया। एक बार फिर बोलिए।"

    if tool in ("ledger_add", "ledger_confirm"):
        if res.get("cancelled"):
            return "OK, not recorded." if en else "ठीक है, नहीं लिखा।"
        amt, bal = _r(res["amount"]), Decimal(str(res["balance_due"]))
        if res.get("recorded") == "payment":
            if en:
                tail = f"Now {_r(bal)} rupees due." if bal > 0 else ("Nothing due now." if bal == 0 else f"Advance of {_r(-bal)} rupees.")
                return f"Received {amt} rupees from {p}. {tail}"
            tail = f"अब बाकी {_r(bal)} रुपये।" if bal > 0 else ("अब कुछ बाकी नहीं।" if bal == 0 else f"{_r(-bal)} रुपये एडवांस जमा हैं।")
            return f"{p} से {amt} रुपये मिले। {tail}"
        return (f"Added {amt} rupees credit for {p}. Total due {_r(bal)} rupees." if en else
                f"{p} के {amt} रुपये उधार लिख दिए। कुल बाकी {_r(bal)} रुपये।")
    if tool == "ledger_balance":
        if "total_outstanding" in res:
            return (f"Total due {_r(res['total_outstanding'])} rupees from {res['customers_owing']} customers." if en else
                    f"कुल {_r(res['total_outstanding'])} रुपये बाकी हैं, {res['customers_owing']} "
                    f"{'ग्राहक' if res['customers_owing'] == 1 else 'ग्राहकों'} पर।")
        bal = Decimal(str(res["balance_due"]))
        if bal <= 0:
            return f"{p} owes nothing." if en else f"{p} का कुछ बाकी नहीं है।"
        return f"{p} owes {_r(bal)} rupees." if en else f"{p} का {_r(bal)} रुपये बाकी है।"
    if tool == "ledger_summary":
        day = ("today" if res.get("day") == "today" else "yesterday") if en else ("आज" if res.get("day") == "today" else "कल")
        return (f"{day.capitalize()}: {_r(res['udhaar_given'])} rupees given on credit, "
                f"{_r(res['payments_received'])} rupees received." if en else
                f"{day} {_r(res['udhaar_given'])} रुपये उधार गया और {_r(res['payments_received'])} रुपये जमा हुए।")
    if tool == "ledger_undo":
        rm = res.get("removed", {})
        return (f"Removed the last entry of {_r(rm.get('amount', 0))} rupees for {p}." if en else
                f"{p} की आखिरी एंट्री, {_r(rm.get('amount', 0))} रुपये, हटा दी।")
    if tool == "payment_reminder":
        bal = Decimal(str(res.get("balance_due", 0)))
        if bal <= 0:
            return f"{p} owes nothing, so no reminder needed." if en else f"{p} का कुछ बाकी नहीं है, याद दिलाने की ज़रूरत नहीं।"
        return (f"WhatsApp message for {p} is ready: {_r(bal)} rupees due. Tap the button to send." if en else
                f"{p} के लिए व्हाट्सऐप मैसेज तैयार है, {_r(bal)} रुपये बाकी। भेजने के लिए बटन दबाइए।")
    return "Done." if en else "हो गया।"
