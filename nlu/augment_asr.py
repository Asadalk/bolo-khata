"""Speech-noise augmentation: what the offline speech model REALLY writes for each sentence.

Each sentence is spoken (Kokoro, Hindi or English voice by script) and transcribed by Whisper-small int8 with the
app's vocabulary prompt - the exact speech path of the keyless Docker mode. The noisy transcript keeps the label.

  python nlu/augment_asr.py bank   -> nlu/data/bank_asr.jsonl   (extra exemplars for the offline judges)
  python nlu/augment_asr.py eval   -> nlu/data/eval_asr.jsonl   (realistic noisy test set, same labels)
"""
import base64
import io
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import tts  # noqa: E402
from app.config import env  # noqa: E402

DATA = ROOT / "nlu" / "data"
PROMPT = ("रमेश को पाँच सौ रुपये उधार लिख दो। सुरेश ने दो सौ रुपये लौटा दिए, जमा कर लो। "
          "कितना बाकी है? हिसाब, खाता, हज़ार, गलत हो गया, हाँ, नहीं।")


def main(kind):
    from faster_whisper import WhisperModel

    src = [DATA / "bank.jsonl"] if kind == "bank" else [DATA / "eval.jsonl", DATA / "hand.jsonl"]
    rows = [json.loads(l) for f in src for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    whisper = WhisperModel(env("AUG_MODEL", "small"), device="cuda" if env("AUG_DEVICE", "cuda") == "cuda" else "cpu",
                           compute_type="int8_float16" if env("AUG_DEVICE", "cuda") == "cuda" else "int8",
                           download_root=str(ROOT / "models" / "whisper"))
    out, skipped, t0 = [], 0, time.time()
    for i, r in enumerate(rows):
        text = r["text"]
        deva = len(re.findall(r"[ऀ-ॿ]", text)) > len(re.findall(r"[A-Za-z]", text))
        lang = "hi-IN" if deva else "en-IN"
        if not deva and not re.search(r"\b(the|is|to|and|paid|add|please|how|much|owe|account)\b", text, re.I):
            skipped += 1  # Romanised Hinglish: no voice reads it naturally, skip rather than add junk
            continue
        try:
            wav = base64.b64decode(tts._kokoro_tts(text, lang)["audio_b64"])
            segs, _ = whisper.transcribe(io.BytesIO(wav), vad_filter=True, language=lang[:2], initial_prompt=PROMPT)
            heard = " ".join(s.text.strip() for s in segs).strip()
        except Exception as e:
            print("skip", e, flush=True)
            continue
        if heard:
            out.append({**r, "text": heard, "clean_text": text, "style": (r.get("style") or "") + "+asr"})
        if i % 50 == 0:
            print(f"{kind}: {i}/{len(rows)} ({time.time() - t0:.0f}s)  e.g. {text!r} -> {heard!r}", flush=True)
    path = DATA / (env("AUG_OUT") or f"{kind}_asr.jsonl")
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
    print(f"wrote {path} {len(out)} rows (skipped Roman Hinglish: {skipped})")


if __name__ == "__main__":
    main(sys.argv[1])
