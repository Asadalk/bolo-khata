#!/usr/bin/env bash
# IndicPhotoOCR 2.0 microservice (./env-ocr) for /api/vision.
# usage: scripts/ocr.sh start|stop|restart|status [port]     (default 127.0.0.1:8795)
# env:   OCR_DEVICE=cpu to run without the GPU (default cuda:0)
cd "$(dirname "$0")/.."
PORT=${2:-8795}
PIDFILE=samples/ocr.pid
LOG=samples/ocr.log
stop() {
  if [ -f $PIDFILE ]; then kill "$(cat $PIDFILE)" 2>/dev/null && echo "stopped pid $(cat $PIDFILE)"; fi
  rm -f $PIDFILE
}
start() {
  if [ -f $PIDFILE ] && kill -0 "$(cat $PIDFILE)" 2>/dev/null; then echo "already running (pid $(cat $PIDFILE))"; return; fi
  [ -s models/ocr/yolo11n_bstd_mist_1920.pt ] && [ -s models/ocr/efficientnetv2_l_script_id.pth ] \
    || { echo "weights missing: run scripts/ocr_weights.sh"; exit 1; }
  nohup ./env-ocr/bin/python -m uvicorn vision.ocr_service:app --host 127.0.0.1 --port "$PORT" > $LOG 2>&1 &
  echo $! > $PIDFILE
  for _ in $(seq 1 120); do
    if curl -s "127.0.0.1:$PORT/health" | grep -q '"loaded":true'; then
      grep -q "ocr warm" $LOG && { echo "up on :$PORT (pid $(cat $PIDFILE)), models warm"; return; }
    fi
    kill -0 "$(cat $PIDFILE)" 2>/dev/null || break
    sleep 1
  done
  curl -s "127.0.0.1:$PORT/health" >/dev/null && { echo "up on :$PORT (pid $(cat $PIDFILE)), still warming"; return; }
  echo "FAILED to start:"; tail -15 $LOG; exit 1
}
case "$1" in
  start) start ;; stop) stop ;; restart) stop; sleep 2; start ;;
  status) curl -s "127.0.0.1:$PORT/health"; echo ;;
  *) echo "usage: $0 start|stop|restart|status [port]" ;;
esac
