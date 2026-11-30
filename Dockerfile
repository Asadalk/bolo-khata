# Bolo Khata - voice credit book for kirana shops.
# CPU-only image that starts with NO secret keys: offline speech-to-text (Whisper small), offline
# khata brain (rules), offline voice (Kokoro). Keys, if given, switch on cloud STT/LLM.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/models/hf \
    WHISPER_DIR=/app/models/whisper \
    LOCAL_WHISPER_MODEL=small \
    TOOLS_DATA_DIR=/app/data \
    STT_ORDER=sarvam,local \
    LLM_ORDER=sarvam,groq,gemini \
    TTS_ORDER=kokoro,sarvam

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt \
    && pip install https://huggingface.co/spacy/en_core_web_sm/resolve/main/en_core_web_sm-any-py3-none-any.whl

COPY app ./app
COPY knowledge ./knowledge
COPY nlu/data/bank.jsonl nlu/data/dialect_train.json ./nlu/data/
COPY scripts/download_models.py ./scripts/download_models.py
RUN TTS_DEVICE=cpu python scripts/download_models.py

COPY web ./web

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
