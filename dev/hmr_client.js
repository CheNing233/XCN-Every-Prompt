/**
 * Live Dev HMR Client & Floating Inspector Bar for XCN Every Prompt Dev Sandbox.
 * - Zero-reload CSS hot-swap whenever web/css stylesheets are edited
 * - Automatic reload when frontend JS or backend Python files change
 * - Renders emitted text inside XCN_DevPreview nodes on the real ComfyUI 1.43.0 canvas
 */

import { app } from "../../scripts/app.js";

let hmrDotEl = null;
let hmrTextEl = null;
let mockBtnEl = null;
let hadConnection = false;

function hotSwapCss(ts) {
  const link = document.getElementById("xcn-every-prompt-css");
  if (!link) return;
  const base = link.href.split("?")[0];
  link.href = `${base}?hmr=${ts}`;
  if (hmrTextEl) {
    hmrTextEl.textContent = "CSS 热更新 ✓";
    setTimeout(() => {
      if (hmrTextEl) hmrTextEl.textContent = "HMR 已连接";
    }, 1500);
  }
}

function connectHmr() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/xcn_dev_hmr`);

  ws.addEventListener("open", () => {
    if (hadConnection) {
      // Backend worker restarted cleanly -> reload to pick up latest Python/JS
      location.reload();
      return;
    }
    hadConnection = true;
    if (hmrDotEl) hmrDotEl.style.background = "#34d399";
    if (hmrTextEl) hmrTextEl.textContent = "HMR 已连接";
  });

  ws.addEventListener("message", (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.type === "css") {
        hotSwapCss(msg.ts || Date.now());
      } else if (msg.type === "reload") {
        location.reload();
      } else if (msg.type === "connected" && mockBtnEl) {
        updateMockButton(Boolean(msg.mock));
      }
    } catch {
      // ignore malformed messages
    }
  });

  ws.addEventListener("close", () => {
    if (hmrDotEl) hmrDotEl.style.background = "#f59e0b";
    if (hmrTextEl) hmrTextEl.textContent = "重连中...";
    setTimeout(connectHmr, 650);
  });
}

let currentMock = true;
function updateMockButton(isMock) {
  currentMock = isMock;
  if (!mockBtnEl) return;
  mockBtnEl.textContent = isMock ? "🧪 Mock 推理: 开" : "🔥 真实模型: 开";
  mockBtnEl.style.borderColor = isMock ? "rgba(96,165,250,0.45)" : "rgba(251,191,36,0.55)";
}

function mountDevBar() {
  if (document.getElementById("xcn-dev-bar")) return;
  const bar = document.createElement("div");
  bar.id = "xcn-dev-bar";
  bar.style.cssText = [
    "position: fixed",
    "left: 14px",
    "bottom: 14px",
    "z-index: 2147482000",
    "display: flex",
    "align-items: center",
    "gap: 8px",
    "padding: 6px 10px",
    "border-radius: 10px",
    "background: rgba(15, 17, 23, 0.92)",
    "border: 1px solid rgba(255, 255, 255, 0.14)",
    "box-shadow: 0 10px 28px rgba(0,0,0,0.48)",
    "font-family: Inter, Segoe UI, Microsoft YaHei, sans-serif",
    "font-size: 12px",
    "color: #e5e7eb",
    "backdrop-filter: blur(8px)",
  ].join(";");

  const badge = document.createElement("span");
  badge.style.cssText = "display:inline-flex;align-items:center;gap:6px;font-weight:600;padding-right:4px;";
  hmrDotEl = document.createElement("span");
  hmrDotEl.style.cssText = "width:8px;height:8px;border-radius:999px;background:#f59e0b;display:inline-block;";
  hmrTextEl = document.createElement("span");
  hmrTextEl.textContent = "HMR 连接中...";
  badge.append(hmrDotEl, hmrTextEl);

  const mkBtn = (label, onClick) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = label;
    b.style.cssText = [
      "height: 26px",
      "padding: 0 9px",
      "border-radius: 6px",
      "border: 1px solid rgba(255,255,255,0.14)",
      "background: #1b1f2a",
      "color: #f3f5f8",
      "font-size: 11.5px",
      "cursor: pointer",
    ].join(";");
    b.addEventListener("click", onClick);
    return b;
  };

  mockBtnEl = mkBtn("🧪 Mock 推理: 开", async () => {
    const res = await fetch("/xcn_dev/mode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mock: !currentMock }),
    }).then((r) => r.json());
    updateMockButton(Boolean(res.mock));
  });

  const seedBtn = mkBtn("🌱 注入演示词库", async () => {
    seedBtn.textContent = "注入中...";
    const res = await fetch("/xcn_dev/seed_demo", { method: "POST" }).then((r) => r.json());
    seedBtn.textContent = `✓ 已注入 (${res.imported_prompts} 新)`;
    setTimeout(() => { seedBtn.textContent = "🌱 注入演示词库"; }, 2200);
  });

  const resetBtn = mkBtn("↻ 重置演示画布", async () => {
    const wf = await fetch("/default_workflow", { cache: "no-store" }).then((r) => r.json());
    await app.loadGraphData(wf);
  });

  bar.append(badge, mockBtnEl, seedBtn, resetBtn);
  document.body.appendChild(bar);
}

app.registerExtension({
  name: "XCN.EveryPrompt.DevHMR",
  async setup() {
    mountDevBar();
    connectHmr();

    // Auto-load showcase workflow if canvas has no XCN_EveryPrompt node yet
    setTimeout(async () => {
      try {
        const nodes = app.graph?._nodes || [];
        const hasXcn = nodes.some((n) => n.type === "XCN_EveryPrompt");
        if (!hasXcn) {
          const wf = await fetch("/default_workflow", { cache: "no-store" }).then((r) => r.json());
          await app.loadGraphData(wf);
        }
      } catch (err) {
        console.warn("[XCN Dev HMR] Auto-load showcase skipped:", err);
      }
    }, 350);
  },
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "XCN_DevPreview") return;

    const origCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = origCreated?.apply(this, arguments);
      const pre = document.createElement("textarea");
      pre.readOnly = true;
      pre.style.cssText =
        "width:100%;height:100%;box-sizing:border-box;background:#0a0c11;color:#cbd5e1;" +
        "border:1px solid rgba(255,255,255,0.1);border-radius:8px;padding:8px;font-family:Consolas,monospace;" +
        "font-size:11.5px;line-height:1.45;resize:none;outline:none;";
      pre.value = "点击 Run 或节点内 → 按钮查看输出";
      this._xcnPreviewEl = pre;
      const w = this.addDOMWidget("preview_box", "textarea", pre, { serialize: false });
      w.computeSize = (width) => [Math.max(width || 300, 300), 95];
      return r;
    };

    const origExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (output) {
      const r = origExecuted?.apply(this, arguments);
      if (this._xcnPreviewEl && output?.text) {
        this._xcnPreviewEl.value = Array.isArray(output.text) ? output.text.join("\n") : String(output.text);
      }
      return r;
    };
  },
});
