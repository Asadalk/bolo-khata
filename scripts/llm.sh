#!/usr/bin/env bash
# Local LLM server (llama.cpp) on a GPU machine (any instruct GGUF with tool calling).
# usage: scripts/llm.sh start|stop
cd "$(dirname "$0")/.."
GGUF=${GGUF:?set GGUF=/path/to/model.gguf (any instruct GGUF with tool calling)}
PIDFILE=samples/llama.pid
case "$1" in
  start)
    nohup tools/llama.cpp/build/bin/llama-server -m "$GGUF" --host 127.0.0.1 --port 8792 -ngl 99 -c 8192 \
      --jinja --reasoning-budget 0 --alias qwen3.8-27b > samples/llama.log 2>&1 &
    echo $! > $PIDFILE
    until curl -s 127.0.0.1:8792/health | grep -q ok; do ps -p "$(cat $PIDFILE)" >/dev/null || { echo FAILED; tail -5 samples/llama.log; exit 1; }; sleep 2; done
    echo "LLM up on :8792" ;;
  stop) [ -f $PIDFILE ] && kill "$(cat $PIDFILE)"; rm -f $PIDFILE ;;
  *) echo "usage: $0 start|stop" ;;
esac
