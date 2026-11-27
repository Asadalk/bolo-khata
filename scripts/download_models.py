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

print("Hindi Whisper-small (vasista22/whisper-hindi-small, Apache-2.0) -> CTranslate2 int8 ...", flush=True)
hi_dir = Path(os.environ.get("WHISPER_DIR", str(ROOT / "models" / "whisper"))) / "hindi-small-ct2"
if not (hi_dir / "model.bin").exists():
    import shutil

    from huggingface_hub import hf_hub_download
    from transformers import modeling_utils

    _orig = modeling_utils.PreTrainedModel.from_pretrained.__func__

    @classmethod
    def _fp(cls, *a, **kw):  # converter passes dtype=, transformers 4.46 wants torch_dtype=
        if "dtype" in kw:
            kw["torch_dtype"] = kw.pop("dtype")
        return _orig(cls, *a, **kw)

    modeling_utils.PreTrainedModel.from_pretrained = _fp
    from ctranslate2.converters import TransformersConverter

    TransformersConverter("vasista22/whisper-hindi-small").convert(str(hi_dir), quantization="int8", force=True)
    for f in ("tokenizer.json", "preprocessor_config.json"):  # same vocabulary as stock Whisper-small
        shutil.copy(hf_hub_download("openai/whisper-small", f), hi_dir / f)
    shutil.rmtree(Path(os.environ["HF_HOME"]) / "hub" / "models--vasista22--whisper-hindi-small", ignore_errors=True)

print("Kokoro-82M ...", flush=True)
snapshot_download("hexgrad/Kokoro-82M", allow_patterns=["config.json", "kokoro-v1_0.pth",
                                                         "voices/hf_alpha.pt", "voices/bf_emma.pt"])
print("NLU embedding judge (multilingual-e5-small) ...", flush=True)
snapshot_download("intfloat/multilingual-e5-small", allow_patterns=["*.json", "*.txt", "*.safetensors",
                                                                   "sentencepiece*", "tokenizer*"])
from app import nlu  # noqa: E402

assert nlu.judge_semantic(["रमेश को पाँच सौ लिख दो"])[0], "nlu"
# one tiny synthesis per language also caches the phonemizer resources
from app import tts  # noqa: E402

for text, lang in (("नमस्ते", "hi-IN"), ("Hello", "en-IN")):
    assert tts._kokoro_tts(text, lang)["audio_b64"], lang
print("models ready", flush=True)
