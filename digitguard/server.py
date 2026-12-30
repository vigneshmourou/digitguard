"""Local web interface for reviewing an audit by hand.

The server uses only the standard library and listens on the loopback
interface. Requests must carry a per-process token and a loopback ``Host``
header, which stops other websites open in the browser from driving it.
"""

from __future__ import annotations

import hmac
import io
import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import numpy as np

from .audit import DROP, KEEP, RELABEL, AuditReport, apply_actions, audit_dataset
from .data import NUM_CLASSES, DatasetError, DigitDataset
from .render import sample_record
from .webpage import PAGE

MAX_BODY = 64 * 1024
PAGE_SIZE = 60


class ReviewSession:
    """Holds one dataset, its audit and the reviewer's decisions."""

    def __init__(self, dataset: DigitDataset, seed: int = 0) -> None:
        self.dataset = dataset
        self.seed = seed
        self.report: AuditReport | None = None
        self.reviewed: set[int] = set()
        self.lock = threading.Lock()

    def run(self) -> dict:
        with self.lock:
            if self.report is None:
                self.report = audit_dataset(self.dataset, seed=self.seed)
                self.order = self.report.ranking()
            return self._summary()

    def _require_report(self) -> AuditReport:
        if self.report is None:
            raise ValueError("run the audit first")
        return self.report

    def _summary(self) -> dict:
        report = self._require_report()
        return {
            **report.summary(),
            "to_review": len(self.order),
            "reviewed": len(self.reviewed),
        }

    def page(self, number: int) -> dict:
        with self.lock:
            report = self._require_report()
            start = max(number, 0) * PAGE_SIZE
            chosen = self.order[start : start + PAGE_SIZE]
            return {
                "page": max(number, 0),
                "pages": -(-len(self.order) // PAGE_SIZE),
                "items": [sample_record(self.dataset, report, i) for i in chosen],
            }

    def decide(self, index: int, action: str, label: int | None) -> dict:
        with self.lock:
            report = self._require_report()
            if type(index) is not int or not 0 <= index < len(self.dataset):
                raise ValueError("index out of range")
            if action not in (KEEP, RELABEL, DROP):
                raise ValueError("unknown action")
            if action == RELABEL:
                if type(label) is not int or not 0 <= label < NUM_CLASSES:
                    raise ValueError("label must be between 0 and 9")
                report.suggested[index] = label
            report.action[index] = action
            self.reviewed.add(index)
            return self._summary()

    def export(self) -> bytes:
        with self.lock:
            report = self._require_report()
            repaired, kept = apply_actions(
                self.dataset, report.action, report.suggested
            )
            buffer = io.BytesIO()
            np.savez_compressed(
                buffer,
                images=np.round(repaired.images * 255.0).astype(np.uint8),
                labels=repaired.labels,
                source_index=kept,
            )
            return buffer.getvalue()


def make_handler(session: ReviewSession, token: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = "DigitGuard"
        sys_version = ""

        def log_message(self, *args) -> None:
            pass  # the token appears in URLs, so requests are not logged

        def _send(self, body: bytes, kind: str, status: int = 200, extra=()) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; img-src data:; connect-src 'self'; "
                "style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                "frame-ancestors 'none'",
            )
            for name, value in extra:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: dict, status: int = 200) -> None:
            self._send(json.dumps(payload).encode(), "application/json", status)

        def _allowed(self, query: dict) -> bool:
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            given = self.headers.get("X-Token") or query.get("token", [""])[0]
            return host in ("127.0.0.1", "localhost") and hmac.compare_digest(
                given.encode(), token.encode()
            )

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            if not self._allowed(query):
                return self._json({"error": "forbidden"}, 403)
            try:
                if url.path == "/":
                    return self._send(PAGE.encode(), "text/html; charset=utf-8")
                if url.path == "/api/samples":
                    number = int(query.get("page", ["0"])[0])
                    return self._json(session.page(number))
                if url.path == "/api/export":
                    name = 'attachment; filename="repaired.npz"'
                    return self._send(
                        session.export(),
                        "application/octet-stream",
                        extra=[("Content-Disposition", name)],
                    )
            except (ValueError, DatasetError) as error:
                return self._json({"error": str(error)}, 400)
            return self._json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            if not self._allowed({}):
                return self._json({"error": "forbidden"}, 403)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 <= length <= MAX_BODY:
                    return self._json({"error": "request too large"}, 413)
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("expected a JSON object")  # noqa: TRY004
                if self.path == "/api/audit":
                    return self._json(session.run())
                if self.path == "/api/decide":
                    return self._json(
                        session.decide(
                            body.get("index"), body.get("action"), body.get("label")
                        )
                    )
            except (ValueError, DatasetError) as error:
                return self._json({"error": str(error)}, 400)
            return self._json({"error": "not found"}, 404)

    return Handler


def create_server(dataset: DigitDataset, port: int = 8765, seed: int = 0):
    """Return ``(server, url)``; call ``server.serve_forever()`` to start."""
    token = secrets.token_urlsafe(24)
    handler = make_handler(ReviewSession(dataset, seed), token)
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    return server, f"http://127.0.0.1:{server.server_address[1]}/?token={token}"
