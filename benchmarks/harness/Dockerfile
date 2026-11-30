FROM debian:bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        curl \
        git \
        jq \
        openssl \
        python3 \
        python3-pip \
        ripgrep \
        tmux \
        unzip \
    && rm -rf /var/lib/apt/lists/*

# Create an isolated bench user with clean empty home/config directories so
# zero user-level polytoken configs, hooks, AGENTS.md, or facets are inherited.
RUN useradd -m -d /bench/home -s /bin/bash bench \
    && mkdir -p /bench/config/polytoken /bench/work /bench/out /bench/bin /bench/run /bench/certs/hosts \
    && chown -R bench:bench /bench

COPY uds_bridge.py /bench/bin/uds_bridge.py
COPY anti_spoiler_proxy.py /bench/bin/anti_spoiler_proxy.py
COPY render_config.py /bench/bin/render_config.py
COPY entrypoint.sh /bench/bin/entrypoint.sh
RUN chmod +x /bench/bin/*.py /bench/bin/entrypoint.sh

USER bench
WORKDIR /bench/work
ENV HOME=/bench/home \
    XDG_CONFIG_HOME=/bench/config \
    XDG_DATA_HOME=/bench/home/.local/share \
    XDG_CACHE_HOME=/bench/home/.cache \
    PATH="/bench/bin:/usr/local/bin:/usr/bin:/bin"

ENTRYPOINT ["/bench/bin/entrypoint.sh"]
