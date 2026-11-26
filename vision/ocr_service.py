"""IndicPhotoOCR 2.0 as a tiny HTTP microservice (runs in ./env-ocr, isolated from ./env).

Pipeline (package defaults of IndicPhotoOCR 2.0):
  YOLO11n text detector (yolo11n_bstd_mist_1920, imgsz 1920, conf 0.25, iou 0.7)
  -> EfficientNetV2-L 12-class script identifier (never ViT)
  -> PARSeq recogniser for the identified script (English = upstream PARSeq via torch.hub)

Crops are kept in memory (the package writes temp JPEGs per word); line grouping follows the
package's detect_para (vertical overlap > 0.4) but also keeps script + confidence per word and
sorts lines top-to-bottom.

  POST /ocr     multipart field "image" -> {text, lines:[{text, script, lang, words:[...]}], ...}
  GET  /health  -> {ok, device, loaded}

Run:  scripts/ocr.sh start      (127.0.0.1:8795)
"""
import io
import os
import sys
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "models" / "ocr"
os.environ.setdefault("TORCH_HOME", str(W / "torch"))           # English PARSeq (torch.hub)
os.environ.setdefault("YOLO_CONFIG_DIR", str(W / "ultralytics"))  # keep ultralytics settings local
sys.path.insert(0, str(ROOT / "tools" / "IndicPhotoOCR"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

MAX_SIDE = int(os.getenv("OCR_MAX_SIDE", "1920"))  # = detector training size
DEVICE = os.getenv("OCR_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
MIN_CONF = float(os.getenv("OCR_MIN_CONF", "0.0"))

SCRIPT_TO_LANG = {
    "hindi": "hi-IN", "english": "en-IN", "assamese": "as-IN", "bengali": "bn-IN",
    "gujarati": "gu-IN", "kannada": "kn-IN", "malayalam": "ml-IN", "marathi": "mr-IN",
    "odia": "od-IN", "punjabi": "pa-IN", "tamil": "ta-IN", "telugu": "te-IN",
}

app = FastAPI(title="indicphotoocr-service")
_ocr = None
_lock = threading.Lock()  # one GPU pipeline, serialise requests


def _link_recogniser_weights():
    """The recogniser looks for <package>/recognition/models/<lang>.ckpt; point it at models/ocr/parseq."""
    pkg_models = ROOT / "tools" / "IndicPhotoOCR" / "IndicPhotoOCR" / "recognition" / "models"
    target = W / "parseq"
    target.mkdir(parents=True, exist_ok=True)
    if pkg_models.is_symlink() or not pkg_models.exists():
        if pkg_models.is_symlink() and pkg_models.resolve() == target.resolve():
            return
        if pkg_models.is_symlink():
            pkg_models.unlink()
        pkg_models.symlink_to(target)


def get_ocr():
    global _ocr
    if _ocr is None:
        _link_recogniser_weights()
        from IndicPhotoOCR.ocr import OCR

        _ocr = OCR(device=DEVICE, identifier_lang="auto", verbose=False,
                   detector="yolo", detector_model="yolo11n_bstd_mist_1920",
                   detector_checkpoint=str(W / "yolo11n_bstd_mist_1920.pt"),
                   identifier_type="efficientnet",
                   identifier_checkpoint=str(W / "efficientnetv2_l_script_id.pth"))
    return _ocr


def load_image(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img).convert("RGB")  # phone photos carry EXIF rotation
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    return img


def have_recogniser(script: str) -> bool:
    """Never download inside a request (a 364 MB checkpoint would block it for minutes)."""
    if script == "english":
        return (W / "torch" / "hub" / "checkpoints" / "parseq-bb5792a6.pt").exists()
    return (W / "parseq" / f"{script}.ckpt").exists()


def _recognise(ocr, script: str, crops: list[Image.Image]) -> list[tuple[str, float]]:
    rec = ocr.recogniser
    if script not in rec._model_cache:
        if not have_recogniser(script):
            print(f"no recogniser weights for {script}; skipping {len(crops)} words "
                  f"(run scripts/ocr_weights.sh all)", flush=True)
            return [("", 0.0)] * len(crops)
        if script == "english":
            rec._model_cache[script] = torch.hub.load("baudm/parseq", "parseq", pretrained=True,
                                                      verbose=False).eval().to(ocr._torch_device)
        else:
            rec._model_cache[script] = rec.load_model(ocr._torch_device, rec.ensure_model(script))
    model = rec._model_cache[script]
    tf = rec.get_transform(model.hparams.img_size)
    out = []
    for i in range(0, len(crops), 64):
        batch = torch.stack([tf(c) for c in crops[i:i + 64]]).to(ocr._torch_device)
        with torch.no_grad():
            preds, probs = model.tokenizer.decode(model(batch).softmax(-1))
        for p, pr in zip(preds, probs):
            s = pr.detach().cpu().numpy()
            # English = upstream PARSeq, trained on 94 chars; its charset_adapter filters to lowercase a-z0-9,
            # which turned "₹120.00" into "12000" (a 100x price error). Keep the raw output for English.
            txt = p if script == "english" else model.charset_adapter(p)
            out.append((txt, float(s.mean()) if len(s) else 0.0))
    return out


def _drop_nested(boxes, scores, frac: float = 0.8):
    """Detector sometimes returns a word box AND boxes for its parts ("120.00" + "120" + "00"), which NMS
    keeps because their IoU is low. Drop any box that lies >= frac inside a bigger one."""
    keep = []
    area = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
    for i, a in enumerate(boxes):
        nested = False
        for j, b in enumerate(boxes):
            if i == j or area[j] <= area[i]:
                continue
            iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
            ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
            if area[i] > 0 and iw * ih / area[i] >= frac:
                nested = True
                break
        if not nested:
            keep.append(i)
    return [boxes[i] for i in keep], [scores[i] for i in keep]


_NOT_RUPEE_SCRIPTS = {"english", "hindi", "marathi"}  # real short words there ("से 50") must stay


def _recover_rupee(words):
    """No recogniser has '₹' in its alphabet, so the script identifier routes the glyph to some Indic
    recogniser (seen: Bengali 'হ', Gurmukhi 'ਤੇ'). A small near-square glyph of such a script sitting
    just left of a number on the same line is the rupee sign."""
    for w in words:
        t = (w.get("text") or "").strip()
        if not t or w.get("script") in _NOT_RUPEE_SCRIPTS or len(t) > 3 or any(c.isdigit() for c in t):
            continue
        x1, y1, x2, y2 = w["bbox"]
        h, wd = max(1, y2 - y1), x2 - x1
        if wd > 1.3 * h:
            continue
        cy = (y1 + y2) / 2
        for o in words:
            if o is w:
                continue
            ox1, oy1, ox2, oy2 = o["bbox"]
            same_line = oy1 <= cy <= oy2
            right_after = 0 <= ox1 - x2 <= 1.5 * h
            if same_line and right_after and (o.get("text") or "")[:1].isdigit():
                w["text"], w["script"], w["conf"] = "₹", "symbol", max(w.get("conf", 0), MIN_CONF)
                break


def run_ocr(img: Image.Image) -> dict:
    ocr = get_ocr()
    t0 = time.perf_counter()
    det = ocr.detector
    bgr = np.ascontiguousarray(np.asarray(img)[:, :, ::-1])
    res = det.model.predict(bgr, device=det.device, imgsz=det.imgsz, conf=det.conf, iou=det.iou,
                            verbose=False)[0]
    boxes = res.boxes.xyxy.cpu().numpy().tolist() if res.boxes is not None and len(res.boxes) else []
    dscores = res.boxes.conf.cpu().numpy().tolist() if boxes else []
    t1 = time.perf_counter()

    W_, H_ = img.size
    boxes, dscores = _drop_nested(boxes, dscores)
    words, crops = [], []
    for (x1, y1, x2, y2), ds in zip(boxes, dscores):
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(W_, int(round(x2))), min(H_, int(round(y2)))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        words.append({"bbox": [x1, y1, x2, y2], "det": round(float(ds), 3)})
        crops.append(img.crop((x1, y1, x2, y2)))

    # script identification (EfficientNetV2-L), batched
    ident = ocr.identifier
    scripts = []
    for i in range(0, len(crops), 32):
        batch = torch.stack([ident.transform(c) for c in crops[i:i + 32]]).to(ident.device)
        with torch.no_grad():
            pr = torch.softmax(ident.model(batch), 1)
            conf, idx = pr.max(1)
        scripts += [(ident.classes[j], float(c)) for j, c in zip(idx.tolist(), conf.tolist())]
    t2 = time.perf_counter()

    by_script: dict[str, list[int]] = {}
    for k, (s, sc) in enumerate(scripts):
        words[k]["script"], words[k]["script_conf"] = s.lower(), round(sc, 3)
        by_script.setdefault(s.lower(), []).append(k)
    for s, ids in by_script.items():
        for k, (txt, c) in zip(ids, _recognise(ocr, s, [crops[k] for k in ids])):
            words[k]["text"], words[k]["conf"] = txt.replace("\u200c", "").replace("\u200d", ""), round(c, 3)
    t3 = time.perf_counter()

    _recover_rupee(words)
    words = [w for w in words if w.get("text") and w["conf"] >= MIN_CONF]
    lines = group_lines(words)
    return {
        "text": "\n".join(l["text"] for l in lines),
        "lines": lines,
        "n_words": len(words),
        "image_size": [W_, H_],
        "timings": {"detect": round(t1 - t0, 3), "script_id": round(t2 - t1, 3),
                    "recognise": round(t3 - t2, 3), "total": round(t3 - t0, 3)},
    }


def group_lines(words: list[dict]) -> list[dict]:
    """IndicPhotoOCR detect_para rule (vertical overlap / min height > 0.4), lines sorted top-down."""
    def overlap(a, b):
        ov = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        h = min(a[3] - a[1], b[3] - b[1])
        return ov / h if h > 0 else 0

    items = sorted(words, key=lambda w: (w["bbox"][1], w["bbox"][0]))
    lines = []
    while items:
        cur = items.pop(0)
        line, rest = [cur], []
        for w in items:
            (line if overlap(cur["bbox"], w["bbox"]) > 0.4 else rest).append(w)
        items = rest
        line.sort(key=lambda w: w["bbox"][0])
        votes = Counter(w["script"] for w in line if w["script"] != "symbol") or Counter(["english"])
        script = votes.most_common(1)[0][0]
        lines.append({
            "text": " ".join(w["text"] for w in line),
            "script": script,
            "lang": SCRIPT_TO_LANG.get(script, ""),
            "conf": round(sum(w["conf"] for w in line) / len(line), 3),
            "bbox": [min(w["bbox"][0] for w in line), min(w["bbox"][1] for w in line),
                     max(w["bbox"][2] for w in line), max(w["bbox"][3] for w in line)],
            "words": line,
        })
    lines.sort(key=lambda l: (l["bbox"][1] + l["bbox"][3]) / 2)
    return lines


@app.on_event("startup")
def _warm():
    def warm():
        try:
            with _lock:
                ocr = get_ocr()
                # load recognisers at boot (each ~0.1 GB VRAM) so no request pays a 3-5 s load
                pre = os.getenv("OCR_PRELOAD", "all")
                names = list(SCRIPT_TO_LANG) if pre == "all" else pre.split(",")
                for s in names:
                    if have_recogniser(s):
                        _recognise(ocr, s, [Image.new("RGB", (64, 32), "white")])
                run_ocr(Image.new("RGB", (640, 480), "white"))
            print("ocr warm", flush=True)
        except Exception as e:  # warming is best-effort
            print("ocr warmup failed:", repr(e), flush=True)
    threading.Thread(target=warm, daemon=True).start()


@app.get("/health")
def health():
    return {"ok": True, "device": DEVICE, "loaded": _ocr is not None,
            "recognisers": sorted(_ocr.recogniser._model_cache) if _ocr else []}


@app.post("/ocr")
def ocr_endpoint(image: UploadFile = File(...), max_side: int = Form(0)):
    data = image.file.read()
    if not data:
        raise HTTPException(400, "empty image")
    t0 = time.perf_counter()
    try:
        img = load_image(data)
    except Exception as e:
        raise HTTPException(400, f"cannot read image: {e}")
    if max_side and max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    with _lock:
        out = run_ocr(img)
    out["timings"]["decode"] = round(time.perf_counter() - t0 - out["timings"]["total"], 3)
    return out
