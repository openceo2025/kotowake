(() => {
  "use strict";

  const els = {
    messages: document.getElementById("messages"),
    welcome: document.getElementById("welcome-block"),
    composer: document.getElementById("composer"),
    input: document.getElementById("message-input"),
    send: document.getElementById("send-button"),
    newChat: document.getElementById("new-chat"),
    clearChat: document.getElementById("clear-chat"),
    inspector: document.getElementById("inspector"),
    inspectorBody: document.getElementById("inspector-body"),
    inspectorToggle: document.getElementById("inspector-toggle"),
    grounding: document.getElementById("grounding-status"),
    jir: document.getElementById("jir-output"),
    trace: document.getElementById("trace-output"),
  };

  const SESSION_KEY = "kotowake.chat.session.v1";
  let sessionId = localStorage.getItem(SESSION_KEY) || "";
  let busy = false;

  function setSession(id) {
    sessionId = id || "";
    if (sessionId) localStorage.setItem(SESSION_KEY, sessionId);
    else localStorage.removeItem(SESSION_KEY);
  }

  function scrollToBottom() {
    requestAnimationFrame(() => { els.messages.scrollTop = els.messages.scrollHeight; });
  }

  function addMessage(role, text, meta = "") {
    if (els.welcome) els.welcome.hidden = true;
    const row = document.createElement("div");
    row.className = `message-row ${role === "user" ? "user" : "assistant"}`;
    const avatar = document.createElement("div");
    avatar.className = "message-avatar";
    avatar.textContent = role === "user" ? "YOU" : "K";
    avatar.setAttribute("aria-hidden", "true");
    const content = document.createElement("div");
    content.className = "message-content";
    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    bubble.textContent = text;
    content.appendChild(bubble);
    if (meta) {
      const detail = document.createElement("div");
      detail.className = "message-meta";
      detail.textContent = meta;
      content.appendChild(detail);
    }
    row.appendChild(avatar);
    row.appendChild(content);
    els.messages.appendChild(row);
    scrollToBottom();
    return row;
  }

  function addTyping() {
    const row = document.createElement("div");
    row.className = "message-row assistant";
    row.id = "typing-row";
    const avatar = document.createElement("div");
    avatar.className = "message-avatar";
    avatar.textContent = "K";
    const bubble = document.createElement("div");
    bubble.className = "message-bubble typing";
    bubble.innerHTML = "<span></span><span></span><span></span>";
    row.append(avatar, bubble);
    els.messages.appendChild(row);
    scrollToBottom();
  }

  function removeTyping() { document.getElementById("typing-row")?.remove(); }

  function updateInspector(turn) {
    if (!turn) return;
    els.inspector.hidden = false;
    const grounded = turn.grounded !== false;
    els.grounding.textContent = grounded ? "Trace接地済み" : "確認が必要";
    els.grounding.classList.toggle("warn", !grounded);
    els.jir.textContent = turn.jir || "このターンではJIR候補を生成していません。";
    els.trace.replaceChildren();
    const trace = Array.isArray(turn.trace) ? turn.trace : [];
    if (!trace.length) {
      const li = document.createElement("li");
      li.textContent = turn.plan ? "不足前提を確認中です。" : "このターンに表示できるTraceはありません。";
      els.trace.appendChild(li);
    } else {
      trace.forEach((item) => {
        const li = document.createElement("li");
        li.textContent = item.message || item.reason || item.atom || JSON.stringify(item);
        els.trace.appendChild(li);
      });
    }
  }

  function clearMessages() {
    els.messages.replaceChildren();
    const welcome = document.createElement("div");
    welcome.className = "welcome-block";
    welcome.id = "welcome-block";
    welcome.innerHTML = '<div class="welcome-icon" aria-hidden="true">分</div><p class="welcome-kicker">ことばを分けて、根拠を示します。</p><h3>何を確かめますか？</h3><p class="welcome-copy">事実や規則を日本語で書いてください。答えが出ないときは、必要な前提を明示します。</p>';
    els.messages.appendChild(welcome);
    els.welcome = welcome;
    els.inspector.hidden = true;
    els.input.focus();
  }

  async function resetChat() {
    try {
      const response = await fetch("/api/reset", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ session_id: sessionId }) });
      const result = await response.json();
      setSession(result.session_id);
    } catch (_) { setSession(""); }
    clearMessages();
  }

  async function submit(text) {
    const message = String(text || "").trim();
    if (!message || busy) return;
    busy = true;
    els.send.disabled = true;
    els.input.value = "";
    resizeInput();
    addMessage("user", message);
    addTyping();
    try {
      const response = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ session_id: sessionId, message }) });
      const result = await response.json();
      removeTyping();
      if (result.session_id) setSession(result.session_id);
      if (!result.ok) {
        addMessage("assistant", result.error?.message || "処理できませんでした。", "入力を確認してください");
        return;
      }
      const kindLabel = { "回答": "回答", "質問": "不足前提を確認", "確認": "確認", "受理": "受理", "エラー": "エラー" }[result.kind] || result.kind || "応答";
      addMessage("assistant", result.assistant || "応答を受け取りました。", kindLabel);
      updateInspector(result.turn);
    } catch (_) {
      removeTyping();
      addMessage("assistant", "サーバーに接続できませんでした。ローカルサーバーが起動しているか確認してください。", "接続エラー");
    } finally {
      busy = false;
      els.send.disabled = false;
      els.input.focus();
    }
  }

  function resizeInput() {
    els.input.style.height = "auto";
    els.input.style.height = `${Math.min(els.input.scrollHeight, 150)}px`;
  }

  els.composer.addEventListener("submit", (event) => { event.preventDefault(); submit(els.input.value); });
  els.input.addEventListener("input", resizeInput);
  els.input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); submit(els.input.value); }
  });
  els.newChat.addEventListener("click", resetChat);
  els.clearChat.addEventListener("click", resetChat);
  els.inspectorToggle.addEventListener("click", () => {
    const expanded = els.inspectorToggle.getAttribute("aria-expanded") === "true";
    els.inspectorToggle.setAttribute("aria-expanded", String(!expanded));
    els.inspectorToggle.textContent = expanded ? "開く" : "閉じる";
    els.inspectorBody.hidden = expanded;
  });
  document.querySelectorAll("[data-prompt]").forEach((button) => button.addEventListener("click", () => {
    els.input.value = button.dataset.prompt || "";
    resizeInput();
    els.input.focus();
  }));
  resizeInput();
})();
