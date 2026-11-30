#!/usr/bin/env python3
"""Bidirectional TCP <-> UNIX domain socket bridge.

Used so a `--network none` benchmark container can talk exclusively to a local
`inkspren serve` bound on host 127.0.0.1:<port> without any internet access.

Modes:
  host      : listen on UNIX socket, forward connections to host TCP 127.0.0.1:<port>
  container : listen on container TCP 127.0.0.1:<port>, forward to mounted UNIX socket
"""

from __future__ import annotations

import argparse
import os
import socket
import threading


def pipe(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def bridge(a: socket.socket, b: socket.socket) -> None:
    t1 = threading.Thread(target=pipe, args=(a, b), daemon=True)
    t2 = threading.Thread(target=pipe, args=(b, a), daemon=True)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    for s in (a, b):
        try:
            s.close()
        except OSError:
            pass


def run_host(sock_path: str, host: str, port: int) -> None:
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    os.chmod(sock_path, 0o666)
    srv.listen(64)
    while True:
        client, _ = srv.accept()
        try:
            upstream = socket.create_connection((host, port), timeout=15)
        except OSError:
            client.close()
            continue
        threading.Thread(target=bridge, args=(client, upstream), daemon=True).start()


def run_container(sock_path: str, host: str, port: int) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(64)
    while True:
        client, _ = srv.accept()
        upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            upstream.connect(sock_path)
        except OSError:
            client.close()
            upstream.close()
            continue
        threading.Thread(target=bridge, args=(client, upstream), daemon=True).start()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["host", "container"])
    ap.add_argument("--socket", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8899)
    args = ap.parse_args()
    if args.mode == "host":
        run_host(args.socket, args.host, args.port)
    else:
        run_container(args.socket, args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
