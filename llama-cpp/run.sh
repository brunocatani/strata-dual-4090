#!/bin/sh
# llama-server finishes in-flight generation on SIGTERM, which can hold up
# `docker compose down` and system shutdown. The server keeps no state worth
# saving, so any stop signal kills it immediately.
/app/llama-server "$@" &
pid=$!
trap 'kill -KILL "$pid" 2>/dev/null; exit 0' TERM INT HUP
wait "$pid"
