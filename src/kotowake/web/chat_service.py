"""Small stateful service used by the local KOTOWAKE chat UI.

The service deliberately delegates interpretation to the existing
``Conversation`` route.  It does not add an LLM, a second parser, or a hidden
answer path.  Sessions are in-memory and local-only; this is a product-shaped
prototype, not an authenticated multi-user service.
"""

from __future__ import annotations

import secrets
import threading
from dataclasses import dataclass
from typing import Any

from ..dialogue.conversation import Conversation


MAX_MESSAGE_LENGTH = 2000
MAX_SESSIONS = 128


@dataclass(frozen=True)
class ChatServiceError:
    code: str
    message: str

    def to_jsonable(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


class ChatService:
    """Manage browser sessions and return JSON-ready turn envelopes."""

    def __init__(self, *, max_sessions: int = MAX_SESSIONS) -> None:
        if max_sessions <= 0:
            raise ValueError("max_sessions must be positive")
        self._max_sessions = max_sessions
        self._sessions: dict[str, Conversation] = {}
        self._lock = threading.RLock()

    @staticmethod
    def new_session_id() -> str:
        return f"chat_{secrets.token_urlsafe(18)}"

    def _conversation(self, session_id: str | None) -> tuple[str, Conversation]:
        with self._lock:
            candidate = str(session_id or "").strip()
            if not candidate:
                candidate = self.new_session_id()
            conversation = self._sessions.get(candidate)
            if conversation is None:
                if len(self._sessions) >= self._max_sessions:
                    # The prototype has no durable account store.  Evicting
                    # the oldest insertion keeps the local demo bounded.
                    oldest = next(iter(self._sessions))
                    del self._sessions[oldest]
                conversation = Conversation()
                self._sessions[candidate] = conversation
            return candidate, conversation

    def reset(self, session_id: str | None) -> dict[str, Any]:
        with self._lock:
            if session_id:
                self._sessions.pop(str(session_id), None)
        new_id = self.new_session_id()
        with self._lock:
            self._sessions[new_id] = Conversation()
        return {"ok": True, "session_id": new_id}

    def process(self, session_id: str | None, message: Any) -> dict[str, Any]:
        text = str(message or "").strip()
        if not text:
            return {
                "ok": False,
                "error": ChatServiceError("empty_message", "問いかけを入力してください。\n例: 巡回員が消火器を点検したか？").to_jsonable(),
            }
        if len(text) > MAX_MESSAGE_LENGTH:
            return {
                "ok": False,
                "error": ChatServiceError(
                    "message_too_long",
                    f"問いかけは{MAX_MESSAGE_LENGTH}文字以内で入力してください。",
                ).to_jsonable(),
            }

        resolved_id, conversation = self._conversation(session_id)
        try:
            turn = conversation.send(text)
        except Exception:
            # Do not expose parser internals or a traceback to the browser.
            return {
                "ok": False,
                "session_id": resolved_id,
                "error": ChatServiceError(
                    "conversation_error",
                    "問いかけを処理できませんでした。文を短くして再度試してください。",
                ).to_jsonable(),
            }

        payload = turn.to_jsonable()
        return {
            "ok": True,
            "session_id": resolved_id,
            "assistant": turn.text,
            "kind": turn.kind,
            "grounded": turn.grounded,
            "turn": payload,
        }

    def health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "service": "kotowake-local-chat",
                "sessions": len(self._sessions),
                "max_message_length": MAX_MESSAGE_LENGTH,
                "inference": "rule_only",
                "storage": "in_memory",
            }


__all__ = ["ChatService", "ChatServiceError", "MAX_MESSAGE_LENGTH", "MAX_SESSIONS"]
