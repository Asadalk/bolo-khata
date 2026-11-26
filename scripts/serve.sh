#!/usr/bin/env bash
# usage: scripts/serve.sh start|stop|restart [port]
cd "$(dirname "$0")/.."
PORT=${2:-8791}
PIDFILE=samples/server.pid
stop() { [ -f $PIDFILE ] && kill "$(cat $PIDFILE)" 2>/dev/null; rm -f $PIDFILE; }
start() {
  nohup ./env/bin/uvicorn app.main:app --host 127.0.0.1 --port "$PORT" > samples/server.log 2>&1 &
  echo $! > $PIDFILE
  for _ in $(seq 1 40); do curl -s "127.0.0.1:$PORT/api/health" >/dev/null && { echo "up on :$PORT (pid $(cat $PIDFILE))"; return; }; sleep 0.5; done
  echo "FAILED to start:"; tail -5 samples/server.log; exit 1
}
case "$1" in start) start ;; stop) stop ;; restart) stop; sleep 1; start ;; *) echo "usage: $0 start|stop|restart [port]" ;; esac
