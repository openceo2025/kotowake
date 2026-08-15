"""Run the local KOTOWAKE chat UI and its stateful JSON API.

    .venv/bin/python scripts/chat_server.py --port 8765

Open http://127.0.0.1:8765/ in a browser.  The server is intentionally local,
in-memory, and dependency-free beyond the project NLP environment.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
WEB_ROOT = ROOT / "web"
sys.path.insert(0, str(ROOT / "src"))

from kotowake.web.chat_service import ChatService  # noqa: E402


class ChatRequestHandler(BaseHTTPRequestHandler):
    service: ChatService
    web_root: Path

    server_version = "KOTOWAKEChat/0.1"

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        try:
            resolved = path.resolve()
            root = self.web_root.resolve()
            resolved.relative_to(root)
        except (FileNotFoundError, ValueError):
            self._send_json({"ok": False, "error": {"code": "not_found", "message": "ページが見つかりません。"}}, HTTPStatus.NOT_FOUND)
            return
        if not resolved.is_file():
            self._send_json({"ok": False, "error": {"code": "not_found", "message": "ページが見つかりません。"}}, HTTPStatus.NOT_FOUND)
            return
        body = resolved.read_bytes()
        content_type = mimetypes.guess_type(resolved.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8" if content_type.startswith("text/") else content_type)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
        path = urlparse(self.path).path
        if path == "/api/health":
            self._send_json(self.service.health())
            return
        if path == "/":
            path = "/index.html"
        self._send_file(self.web_root / path.lstrip("/"))

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 256 * 1024:
                raise ValueError("invalid request size")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("request must be a JSON object")
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError):
            self._send_json(
                {"ok": False, "error": {"code": "invalid_json", "message": "JSON形式のリクエストが必要です。"}},
                HTTPStatus.BAD_REQUEST,
            )
            return

        if path == "/api/chat":
            result = self.service.process(payload.get("session_id"), payload.get("message"))
            self._send_json(result, HTTPStatus.OK if result.get("ok") else HTTPStatus.BAD_REQUEST)
            return
        if path == "/api/reset":
            self._send_json(self.service.reset(payload.get("session_id")))
            return
        self._send_json({"ok": False, "error": {"code": "not_found", "message": "APIが見つかりません。"}}, HTTPStatus.NOT_FOUND)

    def log_message(self, format: str, *args: Any) -> None:
        # Keep the local terminal useful without logging message contents.
        sys.stderr.write(f"[kotowake] {self.address_string()} {format % args}\n")


def build_server(host: str, port: int, *, web_root: Path = WEB_ROOT) -> ThreadingHTTPServer:
    service = ChatService()

    class BoundHandler(ChatRequestHandler):
        pass

    BoundHandler.service = service
    BoundHandler.web_root = web_root
    return ThreadingHTTPServer((host, port), BoundHandler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--web-root", type=Path, default=WEB_ROOT)
    args = parser.parse_args(argv)
    server = build_server(args.host, args.port, web_root=args.web_root)
    print(f"KOTOWAKE chat: http://{args.host}:{args.port}/")
    print("ローカル推論のみ。終了するには Ctrl+C を押してください。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nKOTOWAKE chat stopped")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
