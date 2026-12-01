#!/bin/sh
# Strata accepts a non-loopback listener only with an API key. This setup serves without one, so the API
# listens on loopback inside the container and socat publishes it on the container's port 8080.
cd /opt/strata
.venv/bin/python -m serve.server --engine strata --config /etc/strata/config.json \
    --host 127.0.0.1 --port 8095 &
srv=$!
socat TCP-LISTEN:8080,fork,reuseaddr TCP:127.0.0.1:8095 &
fwd=$!
# TERM lets the server save the learned expert placement before it exits.
trap 'kill -TERM "$srv" 2>/dev/null; wait "$srv"; kill -KILL "$fwd" 2>/dev/null; exit 0' TERM INT HUP
wait "$srv"
status=$?
kill -KILL "$fwd" 2>/dev/null
exit "$status"
