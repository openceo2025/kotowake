from kotowake.web.chat_service import ChatService, MAX_MESSAGE_LENGTH


def test_chat_service_returns_trace_grounded_answer_for_natural_question():
    service = ChatService()
    result = service.process(
        None,
        "巡回員が消火器を点検した。巡回員は消火器を点検したか？",
    )
    assert result["ok"] is True
    assert result["session_id"].startswith("chat_")
    assert result["kind"] == "回答"
    assert result["grounded"] is True
    assert "点検" in result["assistant"]
    assert result["turn"]["trace"]
    assert result["turn"]["jir"]


def test_chat_service_keeps_conversation_state_between_messages():
    service = ChatService()
    first = service.process(None, "監視員が報告書を提出した場合、記録を更新する。")
    second = service.process(first["session_id"], "監視員が報告書を提出した。記録を更新するか？")
    assert first["ok"] is True
    assert second["ok"] is True
    assert second["session_id"] == first["session_id"]
    assert "更新" in second["assistant"]


def test_chat_service_rejects_empty_and_oversized_messages():
    service = ChatService()
    assert service.process(None, "")["error"]["code"] == "empty_message"
    assert service.process(None, "x" * (MAX_MESSAGE_LENGTH + 1))["error"]["code"] == "message_too_long"


def test_chat_service_reset_returns_a_new_session():
    service = ChatService()
    first = service.process(None, "巡回員が消火器を点検した。巡回員は消火器を点検したか？")
    reset = service.reset(first["session_id"])
    assert reset["ok"] is True
    assert reset["session_id"] != first["session_id"]


def test_chat_static_assets_expose_the_local_api_contract():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    html = (root / "web" / "index.html").read_text(encoding="utf-8")
    javascript = (root / "web" / "app.js").read_text(encoding="utf-8")
    assert "KOTOWAKE" in html
    assert "id=\"composer\"" in html
    assert "/api/chat" in javascript
    assert "JIR" in html and "Trace" in html


def test_chat_http_server_health_and_chat_endpoint():
    import json
    import threading
    from urllib.request import Request, urlopen

    from scripts.chat_server import build_server

    server = build_server("127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urlopen(f"{base}/api/health") as response:
            health = json.loads(response.read().decode("utf-8"))
        assert health["ok"] is True
        request = Request(
            f"{base}/api/chat",
            data=json.dumps({"message": "巡回員が消火器を点検した。巡回員は消火器を点検したか？"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request) as response:
            result = json.loads(response.read().decode("utf-8"))
        assert result["ok"] is True
        assert result["kind"] == "回答"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
