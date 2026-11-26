"""Camera->OCR->explanation test.

1. make   : render photo-like test images with known text (Hindi / English / Tamil / mixed) into
            samples/vision/imgs/ + ground truth JSON; also copies the cloned repo's sample photos.
2. ocr    : OCR every image via the OCR service (:8795) -> CER vs ground truth, latency.
3. e2e    : POST /api/vision on a test server (default :8794) with typed and spoken questions ->
            end-to-end latency, answer language check, TTS of the first chunk.

Run (from the project root):
  ./env/bin/python scripts/test_vision.py make
  scripts/ocr.sh start
  ./env/bin/python scripts/test_vision.py ocr
  ./env/bin/uvicorn scripts.test_vision:make_app --factory --host 127.0.0.1 --port 8794 &   # test app
  ./env/bin/python scripts/test_vision.py e2e --url http://127.0.0.1:8794
Results: samples/vision/results_*.json
"""
import argparse
import json
import random
import shutil
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "samples" / "vision"
IMGS = OUT / "imgs"

FONTS = {  # system fonts (read-only, /usr/share/fonts)
    "deva": "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
    "taml": "/usr/share/fonts/truetype/lohit-tamil/Lohit-Tamil.ttf",
    "latn": str(ROOT / "env" / "fonts" / "DejaVuSans.ttf"),
}

# (name, background, [(text, font, size, color)], question, expected answer lang)
CASES = [
    ("medicine_hi_en", (235, 235, 240), [
        ("PARACETAMOL TABLETS IP", "latn", 64, (20, 20, 120)),
        ("500 mg", "latn", 72, (180, 20, 20)),
        ("बुखार और दर्द के लिए", "deva", 60, (20, 20, 20)),
        ("EXP 08/2027", "latn", 56, (20, 20, 20)),
     ], "ये कौन सी दवाई है और कब एक्सपायर होगी?", "hi-IN"),
    ("bill_en", (250, 248, 240), [
        ("ELECTRICITY BILL", "latn", 70, (0, 60, 120)),
        ("Amount Payable Rs 1450", "latn", 58, (20, 20, 20)),
        ("Due Date 15 December 2026", "latn", 54, (150, 20, 20)),
        ("Units Consumed 212", "latn", 54, (20, 20, 20)),
     ], "How much do I have to pay and by when?", "en-IN"),
    ("sign_hi", (30, 90, 40), [
        ("राजीव चौक मेट्रो स्टेशन", "deva", 76, (255, 255, 255)),
        ("प्रवेश द्वार", "deva", 70, (255, 255, 255)),
        ("Rajiv Chowk Metro Station", "latn", 56, (255, 255, 255)),
     ], "ye kya likha hai?", "hi-IN"),
    ("ration_hi", (245, 240, 220), [
        ("राशन कार्ड", "deva", 80, (120, 20, 20)),
        ("नाम रामेश्वर प्रसाद", "deva", 60, (20, 20, 20)),
        ("परिवार के सदस्य 5", "deva", 60, (20, 20, 20)),
        ("कार्ड संख्या 2318", "deva", 60, (20, 20, 20)),
     ], "इस कार्ड पर किसका नाम है और कितने सदस्य हैं?", "hi-IN"),
    ("notice_ta", (240, 240, 250), [
        ("அறிவிப்பு", "taml", 76, (150, 20, 20)),
        ("நாளை மின் தடை", "taml", 64, (20, 20, 20)),
        ("காலை 9 முதல் மாலை 5 வரை", "taml", 56, (20, 20, 20)),
     ], "What does this notice say?", "en-IN"),
    ("shop_hi", (200, 40, 40), [
        ("शर्मा मेडिकल स्टोर", "deva", 78, (255, 255, 230)),
        ("24 घंटे खुला", "deva", 66, (255, 255, 230)),
     ], "यह कौन सी दुकान है?", "hi-IN"),
]


def make():
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    rnd = random.Random(7)
    IMGS.mkdir(parents=True, exist_ok=True)
    gt = {}
    for name, bg, lines, q, qlang in CASES:
        W, H = 1600, 1200
        # photo-like: lighting gradient + noise + a "card" on a darker table, slight rotation, blur
        base = Image.new("RGB", (W, H), (90, 80, 70))
        card = Image.new("RGB", (1300, 180 + 130 * len(lines)), bg)
        d = ImageDraw.Draw(card)
        y = 90
        for text, f, size, color in lines:
            font = ImageFont.truetype(FONTS[f], size, layout_engine=ImageFont.Layout.RAQM)
            w = d.textlength(text, font=font)
            d.text(((card.width - w) / 2, y), text, font=font, fill=color)
            y += 130
        card = card.rotate(rnd.uniform(-4, 4), expand=True, fillcolor=(90, 80, 70))
        base.paste(card, ((W - card.width) // 2, (H - card.height) // 2))
        grad = Image.linear_gradient("L").resize((W, H)).rotate(rnd.choice([0, 90, 180]))
        base = Image.composite(base, Image.eval(base, lambda v: int(v * 0.7)), grad.point(lambda v: 128 + v // 2))
        noise = Image.effect_noise((W, H), 18).convert("RGB")
        base = Image.blend(base, noise, 0.06).filter(ImageFilter.GaussianBlur(1.1))
        # simulate a phone photo: upscale to 12 MP and JPEG (exercises the downscale path)
        base = base.resize((4000, 3000), Image.BICUBIC)
        base.save(IMGS / f"{name}.jpg", quality=88)
        gt[name] = {"lines": [l[0] for l in lines], "question": q, "lang": qlang}
    # public sample photos shipped with the cloned repo (no ground truth)
    for p in sorted((ROOT / "tools" / "IndicPhotoOCR" / "test_images").glob("*.jpg")):
        shutil.copy(p, IMGS / f"repo_{p.name}")
        gt[f"repo_{p.stem}"] = {"lines": None, "question": "ye kya likha hai?", "lang": "hi-IN"}
    (OUT / "ground_truth.json").write_text(json.dumps(gt, ensure_ascii=False, indent=1))
    print(f"wrote {len(gt)} images to {IMGS}")


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def norm(s):
    return " ".join(s.replace("\n", " ").split()).lower()


def cer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    return lev(r, h) / max(1, len(r))


def ocr_eval(url):
    import httpx

    from app import vision

    gt = json.loads((OUT / "ground_truth.json").read_text())
    rows = []
    for name, g in gt.items():
        raw = (IMGS / f"{name}.jpg").read_bytes()
        t0 = time.perf_counter()
        small = vision.downscale(raw)
        t1 = time.perf_counter()
        r = httpx.post(f"{url}/ocr", files={"image": ("i.jpg", small, "image/jpeg")}, timeout=60).json()
        t2 = time.perf_counter()
        row = {"image": name, "ocr_text": r["text"], "scripts": [l["script"] for l in r["lines"]],
               "downscale_sec": round(t1 - t0, 3), "ocr_sec": round(t2 - t1, 3),
               "model_timings": r["timings"], "n_words": r["n_words"]}
        if g["lines"]:
            ref = " ".join(g["lines"])
            row["cer"] = round(cer(ref, r["text"]), 3)
            # order-free CER: best-matching OCR line for each GT line (robust to line ordering)
            hyp_lines = [l["text"] for l in r["lines"]] or [""]
            per = [min(cer(gl, hl) for hl in hyp_lines) for gl in g["lines"]]
            row["cer_line_matched"] = round(sum(p * len(gl) for p, gl in zip(per, g["lines"]))
                                            / sum(len(gl) for gl in g["lines"]), 3)
            row["gt"] = g["lines"]
        rows.append(row)
        print(f"{name:22s} cer={row.get('cer', '-')!s:6s} ocr={row['ocr_sec']:.2f}s "
              f"model={r['timings']['total']:.2f}s | {r['text'][:90]!r}")
    scored = [r for r in rows if "cer" in r]
    summ = {"mean_cer": round(statistics.mean(r["cer"] for r in scored), 3),
            "mean_cer_line_matched": round(statistics.mean(r["cer_line_matched"] for r in scored), 3),
            "median_ocr_sec": round(statistics.median(r["ocr_sec"] for r in rows), 3),
            "max_ocr_sec": round(max(r["ocr_sec"] for r in rows), 3)}
    print(json.dumps(summ))
    (OUT / "results_ocr.json").write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False, indent=1))


def answer_lang(text):
    from app.vision import guess_lang

    g = guess_lang(text)
    if g:
        return g
    return "en-IN" if sum(c.isascii() for c in text) > 0.9 * max(1, len(text)) else "?"


def e2e(url, key):
    import httpx

    gt = json.loads((OUT / "ground_truth.json").read_text())
    c = httpx.Client(base_url=url, params={"key": key} if key else None, timeout=120)
    rows = []
    # spoken question: synthesise it with the app's own TTS, then send as audio (STT path)
    spoken = c.post("/api/tts", json={"text": "इसमें क्या लिखा है? आसान भाषा में बताइए।", "lang": "hi-IN"}).json()
    import base64
    audio = base64.b64decode(spoken["audio_b64"]) if spoken.get("audio_b64") else None
    ext = (spoken.get("mime") or "audio/wav").split("/")[-1]
    jobs = [(n, g["question"], None) for n, g in gt.items()]
    if audio:
        jobs += [(n, "(spoken)", audio) for n in ("medicine_hi_en", "sign_hi")]
    for name, q, aud in jobs:
        files = {"image": ("photo.jpg", (IMGS / f"{name}.jpg").read_bytes(), "image/jpeg")}
        if aud:
            files["audio"] = (f"q.{ext}", aud, spoken.get("mime", "audio/wav"))
        data = {"question": "" if aud else q, "history": "[]"}
        t0 = time.perf_counter()
        r = c.post("/api/vision", files=files, data=data)
        t1 = time.perf_counter()
        if r.status_code != 200:
            print(name, r.status_code, r.text[:200])
            rows.append({"image": name, "error": r.text[:300]})
            continue
        j = r.json()
        t2 = time.perf_counter()
        tts = c.post("/api/tts", json={"text": j["chunks"][0], "lang": j["lang"]}).json()
        t3 = time.perf_counter()
        expect = gt[name]["lang"] if not aud else "hi-IN"
        al = answer_lang(j["answer_text"])
        rows.append({"image": name, "question": j["question"], "lang": j["lang"], "answer_lang": al,
                     "lang_ok": al == expect and j["lang"] == expect, "answer": j["answer_text"],
                     "ocr_text": j["ocr_text"], "timings": j["timings"], "client_sec": round(t1 - t0, 2),
                     "first_audio_sec": round(t1 - t0 + t3 - t2, 2), "tts_provider": tts.get("provider")})
        print(f"{name:22s} [{j['lang']}->{al}] total={t1 - t0:.2f}s ocr={j['timings']['ocr']}s "
              f"llm={j['timings']['llm']}s stt={j['timings']['stt']}s first_audio={t1 - t0 + t3 - t2:.2f}s\n"
              f"   Q: {j['question']}\n   A: {j['answer_text']}")
    ok = [r for r in rows if "error" not in r]
    summ = {"n": len(rows), "errors": len(rows) - len(ok),
            "lang_ok": f"{sum(r['lang_ok'] for r in ok)}/{len(ok)}",
            "median_total_sec": round(statistics.median(r["client_sec"] for r in ok), 2),
            "max_total_sec": round(max(r["client_sec"] for r in ok), 2),
            "median_first_audio_sec": round(statistics.median(r["first_audio_sec"] for r in ok), 2),
            "median_llm_sec": round(statistics.median(r["timings"]["llm"] for r in ok), 2),
            "median_ocr_sec": round(statistics.median(r["timings"]["ocr"] for r in ok), 2)}
    print(json.dumps(summ))
    (OUT / "results_e2e.json").write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False, indent=1))


def make_app():
    """Test server = the real app + the vision router (main.py untouched)."""
    from app.main import app
    from app.routes_vision import router

    app.include_router(router)
    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "ocr", "e2e"])
    ap.add_argument("--ocr-url", default="http://127.0.0.1:8795")
    ap.add_argument("--url", default="http://127.0.0.1:8794")
    a = ap.parse_args()
    if a.cmd == "make":
        make()
    elif a.cmd == "ocr":
        ocr_eval(a.ocr_url)
    else:
        from app.config import env
        e2e(a.url, env("DEMO_KEY"))
