const MODELS = {
  mock: ["mock-model (no API key needed)"],
  anthropic: [
    "claude-opus-4-1-20250805",
    "claude-sonnet-4-20250514",
    "claude-3-7-sonnet-20250219",
    "claude-3-5-haiku-20241022",
  ],
  openai: ["gpt-4.1", "gpt-4o", "gpt-4o-mini", "o3-mini"],
};

const providerSelect = document.getElementById("provider-select");
const modelSelect = document.getElementById("model-select");
const messagesEl = document.getElementById("messages");
const input = document.getElementById("message-input");
const sendBtn = document.getElementById("send-btn");
const interruptBtn = document.getElementById("interrupt-btn");
const statusEl = document.getElementById("status");

function populateModels() {
  modelSelect.innerHTML = "";
  for (const m of MODELS[providerSelect.value]) {
    const opt = document.createElement("option");
    opt.value = m;
    opt.textContent = m;
    modelSelect.appendChild(opt);
  }
}
providerSelect.addEventListener("change", populateModels);
populateModels();

// Session id: shareable via ?session=xyz so multiple tabs/users can join the
// same conversation (basic multiplayer demo -- see README).
const params = new URLSearchParams(location.search);
let sessionId = params.get("session");
if (!sessionId) {
  sessionId = Math.random().toString(36).slice(2, 10);
  params.set("session", sessionId);
  history.replaceState(null, "", "?" + params.toString());
}
statusEl.textContent = `session: ${sessionId}`;

const proto = location.protocol === "https:" ? "wss" : "ws";
const ws = new WebSocket(`${proto}://${location.host}/ws/${sessionId}`);

let currentTurnEl = null; // assistant message div currently being streamed
let running = false;

function setRunning(value) {
  running = value;
  sendBtn.disabled = value;
  interruptBtn.disabled = !value;
}

function addBubble(role, text, meta) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  if (meta) {
    const m = document.createElement("div");
    m.className = "meta";
    m.textContent = meta;
    div.appendChild(m);
  }
  const body = document.createElement("span");
  body.className = "body";
  body.textContent = text || "";
  div.appendChild(body);
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return div;
}

function ensureTurn(meta) {
  if (!currentTurnEl) {
    currentTurnEl = addBubble("assistant", "", meta);
  }
  return currentTurnEl;
}

function appendToBody(el, text) {
  el.querySelector(".body").textContent += text;
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function addToolCall(name, input) {
  const div = document.createElement("div");
  div.className = "tool-call";
  div.innerHTML = `<span class="tool-name">🔧 ${name}</span>`;
  const pre = document.createElement("pre");
  pre.textContent = JSON.stringify(input, null, 2);
  div.appendChild(pre);
  const result = document.createElement("pre");
  result.className = "tool-result";
  result.textContent = "(running...)";
  div.appendChild(result);
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return div;
}

const pendingToolEls = {}; // tool_use_id -> element

function renderHistoryMessage(msg) {
  if (msg.role === "user") {
    for (const block of msg.content) {
      if (block.type === "text") addBubble("user", block.text);
      if (block.type === "tool_result") {
        const el = pendingToolEls[block.tool_use_id];
        if (el) {
          el.querySelector(".tool-result").textContent = block.content;
        }
      }
    }
  } else {
    const meta = msg.model ? `${msg.provider} / ${msg.model}` : null;
    let turnEl = null;
    for (const block of msg.content) {
      if (block.type === "thinking") {
        turnEl = turnEl || addBubble("assistant", "", meta);
        const t = document.createElement("div");
        t.className = "thinking";
        t.textContent = block.thinking;
        turnEl.appendChild(t);
      } else if (block.type === "text") {
        turnEl = turnEl || addBubble("assistant", "", meta);
        appendToBody(turnEl, block.text);
      } else if (block.type === "tool_use") {
        const el = addToolCall(block.name, block.input);
        pendingToolEls[block.id] = el;
        turnEl = null;
      } else if (block.type === "interrupted") {
        turnEl = turnEl || addBubble("assistant", "", meta);
        const tag = document.createElement("div");
        tag.className = "interrupted-tag";
        tag.textContent = "interrupted";
        turnEl.appendChild(tag);
      }
    }
  }
}

ws.onmessage = (rawEvent) => {
  const msg = JSON.parse(rawEvent.data);

  switch (msg.type) {
    case "history":
      for (const m of msg.messages) renderHistoryMessage(m);
      break;

    case "user_message":
      currentTurnEl = null;
      for (const block of msg.message.content) {
        if (block.type === "text") addBubble("user", block.text);
      }
      setRunning(true);
      break;

    case "interrupt_ack":
      if (msg.interrupted) {
        const note = document.createElement("div");
        note.className = "system-note";
        note.textContent = "⏹ interrupted";
        messagesEl.appendChild(note);
        currentTurnEl = null;
      }
      break;

    case "agent_event":
      handleAgentEvent(msg.event);
      break;
  }
};

function handleAgentEvent(event) {
  const meta = event.provider ? null : null;

  switch (event.type) {
    case "block_start":
      if (event.block_type === "text" || event.block_type === "thinking") {
        ensureTurn();
      }
      if (event.block_type === "thinking") {
        const t = document.createElement("div");
        t.className = "thinking";
        t.dataset.streaming = "true";
        ensureTurn().appendChild(t);
      }
      break;

    case "text_delta":
      appendToBody(ensureTurn(), event.text);
      break;

    case "thinking_delta": {
      const turn = ensureTurn();
      let t = turn.querySelector('.thinking[data-streaming="true"]');
      if (!t) {
        t = document.createElement("div");
        t.className = "thinking";
        t.dataset.streaming = "true";
        turn.appendChild(t);
      }
      t.textContent += event.thinking;
      break;
    }

    case "block_stop":
      if (event.block.type === "tool_use") {
        const el = addToolCall(event.block.name, event.block.input);
        pendingToolEls[event.block.id] = el;
      }
      break;

    case "turn_complete":
      currentTurnEl = null;
      break;

    case "tool_execution_result": {
      const el = pendingToolEls[event.tool_use_id];
      if (el) {
        const pre = el.querySelector(".tool-result");
        pre.textContent = event.result;
        if (event.is_error) pre.style.color = "#b00020";
      }
      break;
    }

    case "loop_done":
      setRunning(false);
      break;

    case "loop_interrupted":
      setRunning(false);
      currentTurnEl = null;
      break;

    case "error": {
      const div = document.createElement("div");
      div.className = "system-note";
      div.style.color = "#b00020";
      div.textContent = `Error: ${event.message}`;
      messagesEl.appendChild(div);
      setRunning(false);
      break;
    }
  }
}

function send() {
  const text = input.value.trim();
  if (!text || running) return;
  ws.send(
    JSON.stringify({
      type: "user_message",
      text,
      provider: providerSelect.value,
      model: modelSelect.value,
    })
  );
  input.value = "";
}

sendBtn.addEventListener("click", send);
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter") send();
});
interruptBtn.addEventListener("click", () => {
  ws.send(JSON.stringify({ type: "interrupt" }));
});
