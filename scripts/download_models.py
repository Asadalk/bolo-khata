"""Download the offline models into the image at build time, so the app works on first start
with no keys and no internet: Whisper small (speech-to-text, CPU int8) and Kokoro-82M (Hindi + English voice).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf"))

from huggingface_hub import snapshot_download  # noqa: E402

model = os.environ.get("LOCAL_WHISPER_MODEL", "small")
print(f"Whisper {model} ...", flush=True)
from faster_whisper import WhisperModel  # noqa: E402

WhisperModel(model, device="cpu", compute_type="int8",
             download_root=os.environ.get("WHISPER_DIR", str(ROOT / "models" / "whisper")))

print("Kokoro-82M ...", flush=True)
snapshot_download("hexgrad/Kokoro-82M", allow_patterns=["config.json", "kokoro-v1_0.pth",
                                                         "voices/hf_alpha.pt", "voices/bf_emma.pt"])
# one tiny synthesis per language also caches the phonemizer resources
from app import tts  # noqa: E402

for text, lang in (("नमस्ते", "hi-IN"), ("Hello", "en-IN")):
    assert tts._kokoro_tts(text, lang)["audio_b64"], lang
print("models ready", flush=True)
