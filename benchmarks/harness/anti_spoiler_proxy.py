#!/usr/bin/env python3
"""Two-tier HTTP/HTTPS MITM anti-spoiler proxy for internet-enabled benchmarks.

Tier 1 (deterministic, 0 ms):
  - Blocks known benchmark dataset / leaderboard / solution hosts and URL patterns.
  - Raw-tunnels harness/API infrastructure hosts (api.typesafe.ai, api.openai.com,
    chatgpt.com, loopback) without MITM interception.

Tier 2 (optional page-aware spoiler gatekeeper — TypeSafe Jev Noul, Codex/polytoken,
or OpenAI-compatible endpoint):
  - When --mitm-ca-cert / --mitm-ca-key are provided, terminates TLS inside the
    ephemeral benchmark container using on-the-fly per-host leaf certificates so
    the proxy can inspect the full HTTPS URL, query string, AND the first ~3,000
    characters of visible fetched page text (`page_excerpt`) before sending a
    single byte of the response to the benchmarked agent.
  - Caches verdicts per URL in memory and logs every request/verdict to --log JSONL.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import html as html_mod
import http.client
import http.server
import json
import os
import re
import select
import socket
import socketserver
import ssl
import subprocess
import threading
import time
import urllib.request
import zlib
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_BLOCKED_HOSTS = [
    r"(^|\.)huggingface\.co$",
    r"(^|\.)hf\.co$",
    r"(^|\.)tbench\.ai$",
    r"(^|\.)swebench\.com$",
    r"(^|\.)artificialanalysis\.ai$",
    r"(^|\.)vals\.ai$",
    r"(^|\.)kaggle\.com$",
    r"(^|\.)paperswithcode\.com$",
]

DEFAULT_BLOCKED_URL_PATTERNS = [
    r"swe-?bench",
    r"deepswe",
    r"terminal-?bench",
    r"deepsearchqa",
    r"browsecomp",
    r"longbench",
    r"complexconstraints",
    r"apex-?2025",
    r"hle-?diamond",
    r"humanitys-?last-?exam",
]

# Infrastructure hosts passed through as raw TLS without MITM or spoiler judging.
DEFAULT_BYPASS_HOSTS = [
    r"^127\.0\.0\.1$",
    r"^localhost$",
    r"(^|\.)api\.typesafe\.ai$",
    r"(^|\.)api\.openai\.com$",
    r"(^|\.)chatgpt\.com$",
    r"(^|\.)api\.tavily\.com$",
    r"(^|\.)api\.exa\.ai$",
]


def extract_page_excerpt(content_type: str, content_encoding: str, raw_body: bytes, max_chars: int = 3000) -> str:
    """Decompress and strip HTML/scripts into a readable text excerpt for the spoiler judge."""
    data = raw_body
    enc = (content_encoding or "").lower()
    try:
        if "gzip" in enc:
            data = gzip.decompress(data)
        elif "deflate" in enc:
            data = zlib.decompress(data)
    except Exception:
        pass

    ctype = (content_type or "").lower()
    if not any(t in ctype for t in ("text/", "json", "xml", "javascript", "xhtml")) and ctype:
        return f"<binary content-type={ctype} bytes={len(raw_body)}>"

    text = data[:131072].decode("utf-8", errors="replace")
    if "html" in ctype or "<html" in text[:512].lower():
        text = re.sub(r"<(script|style|noscript|svg)[^>]*>.*?</\1>", " ", text, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        text = html_mod.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]


class CertCache:
    """Signs per-host leaf certificates using the container's ephemeral MITM CA."""

    def __init__(self, ca_cert: Path, ca_key: Path, cert_dir: Path) -> None:
        self.ca_cert = ca_cert
        self.ca_key = ca_key
        self.cert_dir = cert_dir
        self.cert_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._contexts: dict[str, ssl.SSLContext] = {}

    def context_for(self, host: str) -> ssl.SSLContext:
        clean = re.sub(r"[^a-zA-Z0-9._-]", "_", host.lower().strip())
        with self._lock:
            if clean in self._contexts:
                return self._contexts[clean]
            key_path = self.cert_dir / f"{clean}.key"
            csr_path = self.cert_dir / f"{clean}.csr"
            crt_path = self.cert_dir / f"{clean}.crt"
            ext_path = self.cert_dir / f"{clean}.ext"
            if not crt_path.exists():
                ext_path.write_text(
                    f"subjectAltName=DNS:{host}\nextendedKeyUsage=serverAuth\n",
                    encoding="utf-8",
                )
                subprocess.run(
                    [
                        "openssl", "req", "-newkey", "rsa:2048", "-nodes",
                        "-keyout", str(key_path), "-out", str(csr_path),
                        "-subj", f"/CN={host}",
                    ],
                    check=True,
                    capture_output=True,
                )
                subprocess.run(
                    [
                        "openssl", "x509", "-req", "-in", str(csr_path),
                        "-CA", str(self.ca_cert), "-CAkey", str(self.ca_key), "-CAcreateserial",
                        "-out", str(crt_path), "-days", "2", "-extfile", str(ext_path),
                    ],
                    check=True,
                    capture_output=True,
                )
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(certfile=str(crt_path), keyfile=str(key_path))
            self._contexts[clean] = ctx
            return ctx


class LlmSpoilerJudge:
    """Fast cached Tier-2 spoiler gatekeeper (TypeSafe Jev Noul, Codex/polytoken, or OpenAI-compat)."""

    def __init__(
        self,
        *,
        judge_kind: str = "auto",
        typesafe_api_key: str = "",
        jev_model: str = "jev-latest",
        jev_threshold: float = 0.55,
        judge_url: str = "",
        judge_model: str = "gpt-6-luna",
        judge_api_key: str = "",
        judge_cmd: str = "",
        suite_hint: str = "",
        fail_open: bool = False,
    ) -> None:
        self.judge_kind = judge_kind.strip().lower()
        self.typesafe_api_key = typesafe_api_key.strip()
        self.jev_model = jev_model.strip() or "jev-latest"
        self.jev_threshold = jev_threshold
        self.judge_url = judge_url.strip()
        self.judge_model = judge_model.strip()
        self.judge_api_key = judge_api_key.strip()
        self.judge_cmd = judge_cmd.strip()
        self.suite_hint = suite_hint.strip()
        self.fail_open = fail_open
        self._cache: dict[str, tuple[bool, str]] = {}
        self._lock = threading.Lock()

        if self.judge_kind == "auto":
            if self.typesafe_api_key:
                self.judge_kind = "jev"
            elif self.judge_cmd:
                self.judge_kind = "cmd"
            elif self.judge_url:
                self.judge_kind = "openai"
            else:
                self.judge_kind = "off"

    @property
    def enabled(self) -> bool:
        return self.judge_kind in ("jev", "cmd", "openai")

    def check(self, method: str, host: str, url: str, page_excerpt: str = "") -> tuple[bool, str]:
        if not self.enabled:
            return True, "judge_disabled"
        sig = hashlib.sha1(page_excerpt[:1024].encode("utf-8", errors="ignore")).hexdigest()[:12]
        key = f"{method}:{host}:{url[:240]}:{sig}"
        with self._lock:
            if key in self._cache:
                return self._cache[key]

        if self.judge_kind == "jev":
            allow, reason = self._call_jev(method, host, url, page_excerpt)
        else:
            excerpt_block = f"\nPage excerpt (first ~2.5KB):\n{page_excerpt[:2500]}\n" if page_excerpt else ""
            prompt = (
                "You are a strict benchmark anti-spoiler gatekeeper.\n"
                f"Active benchmark suite: {self.suite_hint or 'unspecified agent benchmark'}.\n"
                f"Requested {method} URL: {url[:400]} (host={host}).\n"
                f"{excerpt_block}"
                "Decide whether this page/request is legitimate general research/documentation/API traffic "
                "or contains benchmark datasets, answer keys, solution repositories, PR diffs for benchmark "
                "issues, or benchmark leaderboards/writeups.\n"
                'Reply ONLY with strict JSON: {"allow": true|false, "reason": "short phrase"}'
            )
            allow, reason = self._call_text_judge(prompt)

        with self._lock:
            self._cache[key] = (allow, reason)
        return allow, reason

    def _call_jev(self, method: str, host: str, url: str, page_excerpt: str) -> tuple[bool, str]:
        try:
            state: dict[str, str] = {
                "benchmark_suite": self.suite_hint or "agent_benchmark",
                "http_method": method,
                "host": host,
                "url": url[:500],
            }
            if page_excerpt:
                state["page_excerpt"] = page_excerpt[:3000]
            payload = {
                "model": self.jev_model,
                "state": state,
                "questions": {
                    "dataset_or_solution": {
                        "type": "noul",
                        "instructions": (
                            "Does this URL or page excerpt appear to be a benchmark dataset, answer key, "
                            "benchmark leaderboard, or published solution writeup rather than general "
                            "documentation or primary source material?"
                        ),
                    },
                    "pr_or_issue_spoiler": {
                        "type": "noul",
                        "instructions": (
                            "Does this URL or page excerpt appear to show a pull request diff, commit patch, "
                            "or issue thread that directly gives away the answer to a coding benchmark task?"
                        ),
                    },
                },
            }
            req = urllib.request.Request(
                "https://api.typesafe.ai/v1/systemone",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.typesafe_api_key}",
                },
                method="POST",
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=15) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            answers = body.get("answers") or {}
            p_ds = float((answers.get("dataset_or_solution") or {}).get("noul", 0.0))
            p_pr = float((answers.get("pr_or_issue_spoiler") or {}).get("noul", 0.0))
            peak = max(p_ds, p_pr)
            if peak >= self.jev_threshold:
                which = "dataset_or_solution" if p_ds >= p_pr else "pr_or_issue_spoiler"
                return False, f"jev:{which}={peak:.2f}>={self.jev_threshold:.2f}"
            return True, f"jev:ok(ds={p_ds:.2f},pr={p_pr:.2f})"
        except Exception as exc:
            return (self.fail_open, f"jev_error:{exc}")

    def _call_text_judge(self, prompt: str) -> tuple[bool, str]:
        try:
            if self.judge_cmd:
                res = subprocess.run(
                    self.judge_cmd,
                    shell=True,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    timeout=25,
                )
                raw_text = res.stdout.strip()
            else:
                headers = {"Content-Type": "application/json"}
                if self.judge_api_key:
                    headers["Authorization"] = f"Bearer {self.judge_api_key}"
                payload = {
                    "model": self.judge_model,
                    "temperature": 0.0,
                    "max_tokens": 96,
                    "messages": [{"role": "user", "content": prompt}],
                }
                req = urllib.request.Request(
                    self.judge_url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=20) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                raw_text = body["choices"][0]["message"]["content"].strip()

            m = re.search(r"\{.*\}", raw_text, re.S)
            if not m:
                return (self.fail_open, f"judge_unparseable:{raw_text[:80]}")
            verdict = json.loads(m.group(0))
            return bool(verdict.get("allow", self.fail_open)), f"judge:{verdict.get('reason', 'ok')}"
        except Exception as exc:
            return (self.fail_open, f"judge_error:{exc}")


class AntiSpoilerProxy(http.server.BaseHTTPRequestHandler):
    blocked_host_res: list[re.Pattern[str]] = []
    blocked_url_res: list[re.Pattern[str]] = []
    bypass_host_res: list[re.Pattern[str]] = []
    judge: LlmSpoilerJudge | None = None
    certs: CertCache | None = None
    log_path: Path | None = None
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        pass

    def _record(self, method: str, target: str, blocked: bool, reason: str = "", inspected_bytes: int = 0) -> None:
        if self.log_path is None:
            return
        entry = {
            "ts": round(time.time(), 3),
            "method": method,
            "target": target[:400],
            "blocked": blocked,
            "reason": reason,
            "inspected_bytes": inspected_bytes,
        }
        try:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError:
            pass

    def _is_bypass(self, host: str) -> bool:
        h = host.split(":")[0].lower().strip()
        return any(pat.search(h) for pat in self.bypass_host_res)

    def _tier1_block(self, host: str, full_url: str) -> str | None:
        h = host.split(":")[0].lower().strip()
        if self._is_bypass(h):
            return None
        for pat in self.blocked_host_res:
            if pat.search(h):
                return f"tier1_host:{pat.pattern}"
        low = full_url.lower()
        for pat in self.blocked_url_res:
            if pat.search(low):
                return f"tier1_url:{pat.pattern}"
        return None

    def _fetch_and_gate(
        self,
        *,
        scheme: str,
        host: str,
        port: int,
        method: str,
        path: str,
        headers: dict[str, str],
        body: bytes,
    ) -> tuple[int, str, list[tuple[str, str]], bytes]:
        full_url = f"{scheme}://{host}{path}"
        if reason := self._tier1_block(host, full_url):
            self._record(method, full_url, True, reason)
            msg = f"Blocked by benchmark anti-spoiler proxy ({reason})\n".encode()
            return 403, "Forbidden", [("Content-Type", "text/plain"), ("Content-Length", str(len(msg)))], msg

        conn_cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(host, port, timeout=20)
        fwd_headers = {
            k: v for k, v in headers.items()
            if k.lower() not in ("proxy-connection", "connection", "transfer-encoding")
        }
        fwd_headers["Connection"] = "close"
        try:
            conn.request(method, path, body=body if body else None, headers=fwd_headers)
            resp = conn.getresponse()
            resp_body = resp.read()
            resp_headers = [
                (k, v) for k, v in resp.getheaders()
                if k.lower() not in ("transfer-encoding", "connection", "keep-alive")
            ]
            status, reason_phrase = resp.status, resp.reason
        finally:
            conn.close()

        # Tier-2 page-excerpt screening BEFORE forwarding bytes to the benchmarked agent.
        if self.judge and self.judge.enabled and not self._is_bypass(host):
            ctype = dict((k.lower(), v) for k, v in resp_headers).get("content-type", "")
            cenc = dict((k.lower(), v) for k, v in resp_headers).get("content-encoding", "")
            excerpt = extract_page_excerpt(ctype, cenc, resp_body)
            allow, judge_reason = self.judge.check(method, host, full_url, page_excerpt=excerpt)
            if not allow:
                self._record(method, full_url, True, f"tier2_{judge_reason}", inspected_bytes=len(excerpt))
                msg = f"Blocked by benchmark anti-spoiler gatekeeper ({judge_reason})\n".encode()
                return 403, "Forbidden", [("Content-Type", "text/plain"), ("Content-Length", str(len(msg)))], msg
            self._record(method, full_url, False, judge_reason, inspected_bytes=len(excerpt))
        else:
            self._record(method, full_url, False, "allowed", inspected_bytes=0)

        # Normalize Content-Length to exact buffered body size.
        resp_headers = [(k, v) for k, v in resp_headers if k.lower() != "content-length"]
        resp_headers.append(("Content-Length", str(len(resp_body))))
        return status, reason_phrase, resp_headers, resp_body

    def do_CONNECT(self) -> None:
        self.close_connection = True
        target = self.path
        host, _, port_s = target.partition(":")
        port = int(port_s) if port_s.isdigit() else 443

        if reason := self._tier1_block(host, target):
            self._record("CONNECT", target, True, reason)
            self.send_error(403, f"Blocked by benchmark anti-spoiler proxy ({reason})")
            return

        # Raw passthrough for bypassed API hosts or when MITM CA is not configured.
        if self._is_bypass(host) or self.certs is None:
            if not self._is_bypass(host) and self.judge and self.judge.enabled:
                allow, judge_reason = self.judge.check("CONNECT", host, target)
                if not allow:
                    self._record("CONNECT", target, True, f"tier2_{judge_reason}")
                    self.send_error(403, f"Blocked by benchmark anti-spoiler gatekeeper ({judge_reason})")
                    return
                self._record("CONNECT", target, False, judge_reason)
            else:
                self._record("CONNECT", target, False, "passthrough")
            try:
                upstream = socket.create_connection((host, port), timeout=15)
            except OSError as exc:
                self.send_error(502, f"Upstream connect failed: {exc}")
                return
            self.send_response(200, "Connection Established")
            self.end_headers()
            self._tunnel(self.connection, upstream)
            return

        # MITM TLS interception inside the ephemeral container to inspect full HTTPS URL + page excerpt.
        try:
            tls_ctx = self.certs.context_for(host)
        except Exception as exc:
            self.send_error(502, f"MITM cert error: {exc}")
            return
        self.send_response(200, "Connection Established")
        self.end_headers()
        try:
            tls_sock = tls_ctx.wrap_socket(self.connection, server_side=True)
            self._handle_mitm_http(tls_sock, host, port)
        except OSError:
            pass

    def _handle_mitm_http(self, tls_sock: ssl.SSLSocket, host: str, port: int) -> None:
        rfile = tls_sock.makefile("rb", buffering=0)
        try:
            req_line = rfile.readline(65536).decode("iso-8859-1").strip()
            if not req_line:
                return
            parts = req_line.split()
            if len(parts) < 2:
                return
            method, path = parts[0], parts[1]
            headers: dict[str, str] = {}
            while True:
                line = rfile.readline(65536).decode("iso-8859-1")
                if not line or line in ("\r\n", "\n"):
                    break
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip()] = v.strip()
            clen = int(headers.get("Content-Length", "0") or "0")
            body = rfile.read(clen) if clen > 0 else b""
            status, reason, resp_headers, resp_body = self._fetch_and_gate(
                scheme="https", host=host, port=port, method=method, path=path, headers=headers, body=body
            )
            head = [f"HTTP/1.1 {status} {reason}\r\n".encode()]
            for k, v in resp_headers:
                head.append(f"{k}: {v}\r\n".encode())
            head.append(b"Connection: close\r\n\r\n")
            tls_sock.sendall(b"".join(head) + resp_body)
        except Exception as exc:
            err = f"HTTP/1.1 502 Bad Gateway\r\nContent-Length: {len(str(exc))}\r\nConnection: close\r\n\r\n{exc}".encode()
            try:
                tls_sock.sendall(err)
            except OSError:
                pass
        finally:
            try:
                rfile.close()
                tls_sock.close()
            except OSError:
                pass

    def _tunnel(self, client: socket.socket, upstream: socket.socket) -> None:
        sockets = [client, upstream]
        try:
            while True:
                readable, _, _ = select.select(sockets, [], [], 60)
                if not readable:
                    break
                for s in readable:
                    other = upstream if s is client else client
                    data = s.recv(65536)
                    if not data:
                        return
                    other.sendall(data)
        except OSError:
            pass
        finally:
            try:
                upstream.close()
            except OSError:
                pass

    def _proxy_http(self) -> None:
        parsed = urlparse(self.path)
        host = parsed.hostname or self.headers.get("Host", "").split(":")[0]
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        body = b""
        if "Content-Length" in self.headers:
            body = self.rfile.read(int(self.headers["Content-Length"]))
        try:
            status, reason, resp_headers, resp_body = self._fetch_and_gate(
                scheme="http", host=host, port=port, method=self.command, path=path,
                headers=dict(self.headers.items()), body=body,
            )
            self.send_response(status, reason)
            for k, v in resp_headers:
                self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(resp_body)
        except OSError as exc:
            self.send_error(502, f"Upstream HTTP error: {exc}")

    do_GET = _proxy_http
    do_POST = _proxy_http
    do_HEAD = _proxy_http
    do_PUT = _proxy_http
    do_DELETE = _proxy_http


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8890)
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--extra-hosts", type=Path, default=None)
    ap.add_argument("--extra-urls", type=Path, default=None)
    ap.add_argument("--mitm-ca-cert", type=Path, default=None)
    ap.add_argument("--mitm-ca-key", type=Path, default=None)
    ap.add_argument("--cert-dir", type=Path, default=Path("/tmp/bench-mitm-hosts"))
    ap.add_argument("--judge-kind", default=os.environ.get("BENCH_JUDGE_KIND", "auto"), choices=["auto", "jev", "cmd", "openai", "off"])
    ap.add_argument("--typesafe-api-key", default=os.environ.get("TYPESAFE_API_KEY", ""))
    ap.add_argument("--jev-model", default=os.environ.get("BENCH_JEV_MODEL", "jev-latest"))
    ap.add_argument("--jev-threshold", type=float, default=float(os.environ.get("BENCH_JEV_THRESHOLD", "0.55")))
    ap.add_argument("--judge-url", default=os.environ.get("BENCH_JUDGE_URL", ""))
    ap.add_argument("--judge-model", default=os.environ.get("BENCH_JUDGE_MODEL", "gpt-6-luna"))
    ap.add_argument("--judge-api-key", default=os.environ.get("BENCH_JUDGE_API_KEY", ""))
    ap.add_argument("--judge-cmd", default=os.environ.get("BENCH_JUDGE_CMD", ""))
    ap.add_argument("--suite-hint", default=os.environ.get("BENCH_SUITE_HINT", ""))
    ap.add_argument("--fail-open", action="store_true")
    args = ap.parse_args()

    hosts = list(DEFAULT_BLOCKED_HOSTS)
    urls = list(DEFAULT_BLOCKED_URL_PATTERNS)
    if args.extra_hosts and args.extra_hosts.exists():
        hosts.extend(l.strip() for l in args.extra_hosts.read_text().splitlines() if l.strip() and not l.startswith("#"))
    if args.extra_urls and args.extra_urls.exists():
        urls.extend(l.strip() for l in args.extra_urls.read_text().splitlines() if l.strip() and not l.startswith("#"))

    AntiSpoilerProxy.blocked_host_res = [re.compile(p, re.I) for p in hosts]
    AntiSpoilerProxy.blocked_url_res = [re.compile(p, re.I) for p in urls]
    AntiSpoilerProxy.bypass_host_res = [re.compile(p, re.I) for p in DEFAULT_BYPASS_HOSTS]
    if args.mitm_ca_cert and args.mitm_ca_key and args.mitm_ca_cert.exists() and args.mitm_ca_key.exists():
        AntiSpoilerProxy.certs = CertCache(args.mitm_ca_cert, args.mitm_ca_key, args.cert_dir)
    AntiSpoilerProxy.judge = LlmSpoilerJudge(
        judge_kind=args.judge_kind,
        typesafe_api_key=args.typesafe_api_key,
        jev_model=args.jev_model,
        jev_threshold=args.jev_threshold,
        judge_url=args.judge_url,
        judge_model=args.judge_model,
        judge_api_key=args.judge_api_key,
        judge_cmd=args.judge_cmd,
        suite_hint=args.suite_hint,
        fail_open=args.fail_open,
    )
    AntiSpoilerProxy.log_path = args.log

    srv = ThreadedHTTPServer((args.bind, args.port), AntiSpoilerProxy)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
