#!/usr/bin/env bash
set -euo pipefail

# 1. Bridge mounted host UNIX socket -> container loopback 127.0.0.1:8899 (for local inkspren serve).
if [[ -S "${BENCH_INKSPREN_SOCK:-/bench/run/inkspren.sock}" ]]; then
    python3 /bench/bin/uds_bridge.py container \
        --socket "${BENCH_INKSPREN_SOCK:-/bench/run/inkspren.sock}" \
        --host 127.0.0.1 \
        --port "${BENCH_INKSPREN_PORT:-8899}" &
    BRIDGE_PID=$!
    sleep 0.2
fi

# 2. If internet mode is enabled, start the anti-spoiler proxy on 127.0.0.1:8890.
#    Generate an ephemeral container-only MITM CA so the proxy can inspect full HTTPS
#    URLs + fetched page excerpts before forwarding content to the benchmarked agent.
if [[ "${BENCH_INTERNET:-0}" == "1" ]]; then
    PROXY_PORT="${BENCH_PROXY_PORT:-8890}"
    EXTRA_ARGS=()
    [[ -f /bench/run/extra_blocked_hosts.txt ]] && EXTRA_ARGS+=(--extra-hosts /bench/run/extra_blocked_hosts.txt)
    [[ -f /bench/run/extra_blocked_urls.txt ]] && EXTRA_ARGS+=(--extra-urls /bench/run/extra_blocked_urls.txt)

    if [[ "${BENCH_MITM:-1}" == "1" ]]; then
        openssl req -x509 -newkey rsa:2048 -nodes -days 2 \
            -keyout /bench/certs/mitm-ca.key \
            -out /bench/certs/mitm-ca.crt \
            -subj "/CN=inkspren-bench-mitm-ca" \
            -addext "basicConstraints=critical,CA:TRUE" \
            -addext "keyUsage=critical,keyCertSign,cRLSign" 2>/dev/null
        cat /etc/ssl/certs/ca-certificates.crt /bench/certs/mitm-ca.crt > /bench/certs/ca-bundle.crt
        export BENCH_MITM_CA_CERT=/bench/certs/mitm-ca.crt
        export SSL_CERT_FILE=/bench/certs/ca-bundle.crt
        export CURL_CA_BUNDLE=/bench/certs/ca-bundle.crt
        export REQUESTS_CA_BUNDLE=/bench/certs/ca-bundle.crt
        export NODE_EXTRA_CA_CERTS=/bench/certs/mitm-ca.crt
        EXTRA_ARGS+=(--mitm-ca-cert /bench/certs/mitm-ca.crt --mitm-ca-key /bench/certs/mitm-ca.key --cert-dir /bench/certs/hosts)
    fi

    python3 /bench/bin/anti_spoiler_proxy.py \
        --bind 127.0.0.1 \
        --port "${PROXY_PORT}" \
        --log /bench/out/proxy.jsonl \
        "${EXTRA_ARGS[@]}" &
    PROXY_PID=$!
    export BENCH_PROXY_URL="http://127.0.0.1:${PROXY_PORT}"
    export HTTP_PROXY="${BENCH_PROXY_URL}"
    export HTTPS_PROXY="${BENCH_PROXY_URL}"
    export NO_PROXY="127.0.0.1,localhost"
    sleep 0.2
fi

# 3. Render fresh minimal Polytoken config into isolated XDG_CONFIG_HOME.
python3 /bench/bin/render_config.py /bench/config/polytoken/config.yaml

# 4. Execute command (default: validate config and print available models).
if [[ $# -eq 0 ]]; then
    polytoken config validate
    exec polytoken print models
fi

exec "$@"
