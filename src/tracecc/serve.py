"""Serve a report's directory locally, with an export endpoint for its page.

``GET`` serves the files next to the report. ``GET /export`` answers that
exports are available, so the page offers to download them directly, and
``POST /export`` takes a selection (``tracecc.export``) as JSON and returns
the export as a download. Assignments files are read only from the served
directory, and the server listens on the loopback address only.
"""

from __future__ import annotations

import json
import threading
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote

from tracecc.export import ExportError, export_selection

EXPORT_PATH = "/export"
MAX_SPEC_BYTES = 1 << 20


class _Handler(SimpleHTTPRequestHandler):
    root: Path
    db: Path | None
    lock: threading.Lock

    def do_GET(self) -> None:
        if self.path == EXPORT_PATH:
            self._reply(HTTPStatus.OK, b'{"export": true}', "application/json")
            return
        super().do_GET()

    def do_POST(self) -> None:
        if self.path != EXPORT_PATH:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_SPEC_BYTES:
            self.send_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        try:
            spec = json.loads(self.rfile.read(length))
            name = Path(str(spec.get("assignments", "")))
            if name.name != str(name) or not name.name:
                raise ExportError("the assignments file must be one next to the report")
            with self.lock:
                export = export_selection(spec, base=self.root, db=self.db)
        except (ExportError, ValueError) as error:
            self._reply(HTTPStatus.BAD_REQUEST, str(error).encode("utf-8"),
                        "text/plain; charset=utf-8")
            return
        self._reply(HTTPStatus.OK, export.content, export.media_type, {
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(export.filename)}",
            "X-Export-Rows": str(export.rows),
        })

    def _reply(
        self, status: HTTPStatus, body: bytes, media_type: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)


def report_server(report: Path, *, port: int, db: Path | None = None) -> ThreadingHTTPServer:
    """A server for the report's directory on 127.0.0.1 (``port`` 0 picks a free one)."""
    root = report.resolve().parent
    handler = type("ReportHandler", (_Handler,), {
        "root": root, "db": db, "lock": threading.Lock(),
    })
    return ThreadingHTTPServer(("127.0.0.1", port), partial(handler, directory=str(root)))
