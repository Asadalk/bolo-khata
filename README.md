# 🎙️ Bolo Khata: a voice credit book for kirana shops

**Theme: Livelihoods and small business.** India's kirana shops run on *udhaar* (credit), but most shopkeepers still
write it in a paper notebook, later, from memory, after the rush. Entries get missed, pages get lost, and
"kitna baaki hai?" turns into an argument. Bolo Khata replaces the notebook with **one spoken sentence**:

> 🧑 "Ramesh ko paanch sau ka udhaar likh do."
> 🤖 "नए ग्राहक रमेश, ₹500 उधार। सही है?" (New customer Ramesh, ₹500 credit. Correct?)
> 🧑 "Haan."
> 🤖 "रमेश के ₹500 उधार लिख दिए। कुल बाकी ₹500।" (₹500 credit recorded for Ramesh. Total due ₹500.)

The shopkeeper never types. Hands stay on the scale and the cash; the book stays correct.

---

## ▶️ Run it (one command, no keys needed)

```bash
git clone https://github.com/Asadalk/bolo-khata.git && cd bolo-khata
docker compose up --build
```
Open **http://localhost:8000**, tap ▶️, allow the microphone, and speak.

- **No secret keys are needed.** Without keys the app runs in **offline mode**: on-device speech recognition
  (Whisper), an on-device khata engine (rules, no AI model), and an on-device voice (Kokoro). A banner says which
  keys are missing.
- The first build downloads about 1.5 GB (PyTorch CPU + the speech models are baked into the image), so the **first build takes 10-15 minutes** (it is a one-time download; later starts take seconds).
- **Port 8000 already in use?** Run `PORT=8010 docker compose up --build` and open http://localhost:8010 instead.
  After that, the app starts in seconds and works without internet.
- Optional keys (Sarvam, Groq, Gemini) go in a `.env` file next to `docker-compose.yml`. See [`.env.example`](.env.example).
- **Use Google Chrome (or Edge).** We strongly recommend Chrome: Firefox on Linux has no good Hindi voice of its own and can read replies in a garbled robotic voice. Chrome plays the on-device Hindi voice correctly.
- The microphone needs `localhost` or HTTPS (browser rule). `http://localhost:8000` works.

---

## 🗣️ What you can say

The app understands Hindi, Hinglish and English, and replies in the language you spoke.

| You say | Bolo Khata does |
|---|---|
| "रमेश को पाँच सौ उधार लिख दो" / "Ramesh ko 500 likh do" / "Add 500 to Ramesh" | records credit (asks first if Ramesh is new) |
| "सुरेश ने दो सौ लौटा दिए" / "Suresh paid 200" | records a payment, says the new balance |
| "गीता को आधा किलो घी छह सौ रुपये किलो" | quantity × rate: **₹300**, worked out in code |
| "रमेश का कितना बाकी है?" / "How much does Ramesh owe?" | reads out the balance |
| "आज कितना उधार गया?" | today's credit given and payments received |
| "कुल कितना बाकी है?" | total due across all customers |
| "गलत हो गया, हटा दो" | undoes the last entry |
| "रमेश को याद दिलाओ" | prepares a polite **WhatsApp payment reminder**, one tap to send |
| 📷 photo of a product + "रमेश के खाते में डाल दो" | reads the **MRP** from the pack and adds it to Ramesh's khata |

Hands-free: after the first tap the app keeps listening, notices when you stop talking, and **stops talking the
moment you interrupt it**.

---

## 🛡️ When things go wrong (designed for noisy shops)

| Problem | What Bolo Khata does |
|---|---|
| **Misheard name or amount** | A new customer, or any amount above ₹2000, is **read back and confirmed** ("…सही है? हाँ या ना") before anything is saved. "नहीं" cancels. |
| **Similar names** (Ramesh / Rakesh) | Asks "रमेश, या नए ग्राहक राकेश?" instead of silently creating a duplicate account. |
| **Missing information** | "पाँच सौ लिख दो" → "किसके नाम?" (whose name?); "रमेश को लिख दो" → "कितने रुपये?" (how much?). Nothing is saved until both are known. |
| **Unclear answer to a confirmation** ("हो हो हो") | The same question is asked again, word for word. Nothing is saved on a guess. |
| **Deducting from an account that doesn't exist** | "अमन नाम का कोई खाता नहीं है, कुछ नहीं घटाया" (no account, nothing deducted). It offers to open one with an advance, and only does so after a "हाँ". |
| **AI says "saved" or invents a number** | An honesty guard in code: a reply that claims an action no tool performed, or quotes an amount nobody said, is replaced before it is spoken. |
| **Wrong entry** | "गलत हो गया, हटा दो" removes the last entry and says what was removed. |
| **Mixed languages / scripts** | Hinglish and Devanagari are the same customer: "Ramesh", "रमेश" and "Ramesh ji" are one account. |
| **Speech-to-text slips** | Shop-vocabulary corrections (उदार→उधार, बागी→बाकी, "दो सो"→200) and a vocabulary prompt for the speech model. |
| **Very short answers** ("हाँ") | Kept in the previous turn's language, so a one-word yes isn't mistaken for another language. |
| **Noise / no speech** | A voice detector ignores short noises; unclear audio gets "थोड़ा दोबारा बोलिए" instead of a guess. |
| **Cloud service slow or down** | Every network call has a timeout; cloud speech-to-text races on-device Whisper; if every AI provider fails, the offline judges answer. |
| **Money maths** | **All arithmetic is done in code** (Python `Decimal`), never by an AI model. AI models never claim "saved" unless the save really happened. |

---

## 🧠 How it understands (and why it can't lie about money)

**Models understand, code decides, code calculates.** No model is allowed to save anything or to say a number:

1. The sentence is split into clauses ("रमेश से 300 हटाओ **और** राजू में 300 जोड़ो" → two instructions).
2. Independent **judges** vote on each clause:
   - **semantic** – multilingual sentence embeddings (`multilingual-e5-small`) compared with ~660 example sentences
     in 12 regional styles (Bhojpuri, Haryanvi, Marwari, Bambaiya, Dakhni, Hinglish, English, …);
   - **lexical** – character n-grams, robust to spelling;
   - **grammar cues** – direction from the postposition and verb (को/में + जोड़ = credit, ने + दिए / से + हटा = payment);
   - **LLM** (when a large local model is available) – fills a JSON form (intent, name, amount); it may copy numbers
     that were said, never compute. Code checks the name and amount were **actually said**, and the other judges must agree.
   Customer names and amounts are masked before judging, so judges decide on the *shape* of the sentence, not on who.
3. **Code decides:** execute only if the judges agree with enough margin, the direction (credit/payment) was said,
   and nothing is ambiguous ("2 packet, 20 rupees" → each or total? it asks). New customers, similar names
   (Ramesh/Rakesh), missing accounts and amounts over ₹2000 are always read back first.
4. **Tools compute** (Python `Decimal`), and the reply is a **template filled with the tool's numbers**.

Measured on held-out shopkeeper sentences (`nlu/eval.py`; "wrong" = the system *executed* something the user did not mean):

| | correct | wrong action executed |
|---|---|---|
| keyword rules (our first version) | 64% | 8.5% |
| **offline judges** (no keys, laptop CPU) | **92%** | **0.7%** |
| offline judges, real speech-recognition noise | 86% | 0.9% |
| **judges + large local LLM** | **95%** | **0.0%** |

**Long conversations, 14 dialect styles** (`nlu/RESULTS.md`): 56 conversations x 100+ messages (5,600+ messages) against a
ground-truth ledger simulator. Offline keyless mode on a *fresh* suite we never tuned on: **51% exactly right, 25% asked
"सही है?" first (safe), 14% not understood (safe, user repeats), 0 genuine wrong ledger changes.** About a quarter of
messages in regional dialects are not handled perfectly yet, which is why anything risky is read back before saving.

Things we tried and dropped because they measured worse: small LLMs (1.5B–4B) as judges (up to 16% wrong actions),
a cloud LLM as judge (18% wrong), training the judges on noisy transcripts (lower accuracy).

---

## 🧱 How it works

```mermaid
flowchart LR
  Mic["📱 Phone mic"] --> VAD["Voice detector (in browser)"]
  VAD --> STT["Speech-to-text<br/>Sarvam ⟷ on-device Whisper"]
  STT --> Route{"Pending yes/no?<br/>Ledger sentence?"}
  Route -->|offline / no keys| Rules["Khata rules engine"]
  Route -->|keys / local LLM| LLM["LLM with tool calls"]
  Rules --> Tools["Ledger tools<br/>(code does the maths)"]
  LLM --> Tools
  Tools --> Reply["Reply text"]
  Reply --> TTS["Voice: Kokoro on-device<br/>→ Sarvam → phone voice"]
  TTS --> Speaker["🔊"]
  Cam["📷 Camera"] --> OCR["IndicPhotoOCR (optional)"] --> Price["MRP extractor (code)"] --> Tools
```

- **Every turn streams:** the reply is spoken sentence by sentence while the rest is still being generated.
- **Code decides, not the AI:** answering "haan/nahi" to a pending entry, and forcing a tool call for ledger sentences,
  are handled in code, so the AI model can't skip the save or invent one.
- **Each phone gets its own khata** (stored per device), so many people can try the demo at once.

| Part | On-device (default, free) | Cloud / GPU (optional) |
|---|---|---|
| Speech-to-text | Whisper-small + a Hindi fine-tune of Whisper-small (CPU, int8) | Sarvam Saarika, Whisper large-v3 on GPU |
| Understanding | 3 voting judges: sentence embeddings, character n-grams, grammar cues | + a large LLM as a 4th judge (fills a JSON form only; verified by the others) |
| Voice | Kokoro-82M (Hindi + English) | Sarvam Bulbul (11 Indian languages) |
| Camera | n/a | IndicPhotoOCR 2.0 (YOLO11n detector + EfficientNetV2-L script ID + PARSeq) |

**If a service gets costly or stops working,** the khata keeps working on-device: speech-to-text, the khata engine and
the voice all have an offline path. Cloud services only improve accuracy and language coverage.

---

## 📷 Optional: camera OCR service

Reading MRPs uses [IndicPhotoOCR](https://github.com/Bhashini-IITJ/IndicPhotoOCR) as a separate service, because its
models are large (about 4.5 GB) and run best on a GPU. Without it, the camera button shows "OCR not available" and
everything else works.

```bash
# separate environment, then:
pip install -e <IndicPhotoOCR checkout>      # plus its requirements
scripts/ocr_weights.sh all                   # downloads detector + script-ID + recogniser weights into models/ocr
scripts/ocr.sh start                         # serves on 127.0.0.1:8795; set OCR_URL if elsewhere
```

---

## 🧪 Tests

```bash
python scripts/test_khata_flow.py http://localhost:8000   # 11-turn spoken shopkeeper conversation
python scripts/test_integrated.py  http://localhost:8000   # grounded facts, tools, small talk
python scripts/eval_tools.py                               # tool choice / arguments / numbers
python scripts/eval_grounding.py --no-llm                  # helpline lookup
python nlu/eval.py --split test --systems old,offline      # understanding: accuracy and wrong-action rate
python scripts/test_brain.py http://localhost:8000          # multi-commands, pronouns, dialect, traps
python nlu/run_convs.py --mode offline --run forced        # 100+-message dialect conversations (see nlu/RESULTS.md)
```
The tests synthesise spoken Hindi with Kokoro and send it through the real `/api/turn_stream` endpoint.

---

## 📁 Layout

```
app/        main.py (API) · khata.py (turn: understand -> decide -> tools -> reply) · nlu.py (judges + vote)
            rules.py (reply templates, number/amount parsing) · tools.py (ledger, confirmations, reminders)
            stt.py · llm.py · tts.py · knowledge.py (verified helplines) · vision.py, routes_vision.py (camera)
web/        index.html (hands-free voice UI + khata panel) · camera.js · vendor/ (Silero VAD, ONNX runtime)
knowledge/  curated, source-linked helpline / portal data
vision/     OCR microservice (optional)
scripts/    model download, tests, helper scripts
```

## Licences and credits

Our code was written during the hackathon. It builds on open models and libraries:
[faster-whisper](https://github.com/SYSTRAN/faster-whisper),
[whisper-hindi-small](https://huggingface.co/vasista22/whisper-hindi-small) (Apache-2.0, Speech Lab IIT Madras),
[multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) (MIT),
[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0),
[Silero VAD](https://github.com/snakers4/silero-vad) via [vad-web](https://github.com/ricky0123/vad),
[IndicPhotoOCR](https://github.com/Bhashini-IITJ/IndicPhotoOCR) (optional; its YOLO detector uses
[Ultralytics](https://github.com/ultralytics/ultralytics), **AGPL-3.0**), and
[Sarvam AI](https://www.sarvam.ai) APIs when a key is provided.
