"""Read-only HTTP server: the page, its JSON, and /metrics. Same origin only; no CORS."""

import json
import logging
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import exporter
from .bench import render, schema

log = logging.getLogger(__name__)
INDEX = Path(__file__).parent / "web" / "index.html"
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
WILDCARD = {"0.0.0.0", "::", ""}
CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self';"
       " base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
MAX_RANGE_S = 14 * 86400


def host_of(header):
    header = (header or "").strip().lower()
    if header.startswith("["):
        return header[1:].partition("]")[0]
    return header.rsplit(":", 1)[0] if header.count(":") == 1 else header


def host_allowed(header, cfg):
    """DNS-rebinding guard: refuse a Host name we were not told about."""
    host = host_of(header)
    if host in LOOPBACK or host in cfg.allowed_hosts or "*" in cfg.allowed_hosts:
        return True
    return cfg.bind not in WILDCARD and host == cfg.bind.lower()


def make_server(cfg, collector, store):
    class Handler(BaseHTTPRequestHandler):
        server_version = "llm-monitor"
        sys_version = ""
        timeout = 10

        def do_GET(self):
            if not host_allowed(self.headers.get("Host"), cfg):
                return self.reply(403, "text/plain", "host not allowed (LLM_MONITOR_ALLOWED_HOSTS)\n")
            url = urlsplit(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/":
                return self.reply(200, "text/html; charset=utf-8", INDEX.read_bytes())
            if url.path == "/bench":
                return self.reply(200, "text/html; charset=utf-8", render.page())
            if url.path == "/api/bench":
                records, problems = schema.load([cfg.bench]) if Path(cfg.bench).exists() else ([], [])
                return self.json({"records": records, "problems": len(problems), "generated": None})
            if url.path == "/api/state":
                return self.json(collector.snapshot())
            if url.path == "/api/history":
                try:
                    range_s = min(MAX_RANGE_S, max(60, int(query.get("range", "3600"))))
                except ValueError:
                    return self.reply(400, "text/plain", "range must be seconds\n")
                return self.json(store.history(query.get("metric", ""), range_s))
            if url.path == "/metrics":
                return self.reply(200, "text/plain; version=0.0.4; charset=utf-8",
                                  exporter.render(collector.snapshot()))
            if url.path == "/healthz":
                return self.reply(200, "text/plain", "ok\n")
            return self.reply(404, "text/plain", "not found\n")

        def json(self, value):
            self.reply(200, "application/json", json.dumps(value, ensure_ascii=False, allow_nan=False))

        def reply(self, status, content_type, body):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", CSP)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt, *args):
            log.debug("%s " + fmt, self.address_string(), *args)

    class Server(ThreadingHTTPServer):
        address_family = socket.AF_INET6 if ":" in cfg.bind else socket.AF_INET

    return Server((cfg.bind, cfg.port), Handler)
