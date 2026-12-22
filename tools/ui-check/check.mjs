import { execFile, spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { delimiter, join } from "node:path";

const args = process.argv.slice(2);
const argValue = (name) => {
  const index = args.indexOf(name);
  return index === -1 ? undefined : args[index + 1];
};
const base = argValue("--base");
const out = argValue("--out");
if (!base || !out || !/^http:\/\/127\.0\.0\.1:187\d\d$/.test(base)) {
  console.error("usage: node tools/ui-check/check.mjs --base <allowed-local-base> --out <dir>");
  process.exit(2);
}

const shotsDir = join(out, "shots");
mkdirSync(shotsDir, { recursive: true });
const at = new Date().toISOString();
const pages = [
  { name: "console", path: "/" },
  { name: "cards", path: "/cards" },
  { name: "engines", path: "/engines" },
  { name: "timeline", path: "/timeline" },
  { name: "requests", path: "/api-monitor" },
];
const viewports = [
  { name: "desktop", width: 1280, height: 800, mobile: false },
  { name: "phone", width: 375, height: 812, mobile: true },
];
const themes = ["dark", "light"];
const checks = [];
const shots = [];
const errors = [];
let chrome;
let socket;
let cdp;
let pageSession;
let documentStatus = 0;
let loadEventCount = 0;
let streamRequestIds = new Set();
let streamDataCount = 0;
let chromeError;
let chromeExit;

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function pressKey(key, code, keyCode, text) {
  await cdp.send("Input.dispatchKeyEvent", { type: "keyDown", key, code, windowsVirtualKeyCode: keyCode, ...(text ? { text } : {}) }, pageSession);
  await cdp.send("Input.dispatchKeyEvent", { type: "keyUp", key, code, windowsVirtualKeyCode: keyCode }, pageSession);
}
const letter = (ch) => pressKey(ch, "Key" + ch.toUpperCase(), ch.toUpperCase().charCodeAt(0), ch);

function record(name, ok, detail = "", skipped = false) {
  const item = { name, ok: Boolean(ok), detail: String(detail), skipped: Boolean(skipped) };
  checks.push(item);
  console.log(`${item.skipped ? "SKIP" : item.ok ? "PASS" : "FAIL"} ${name} - ${item.detail}`);
}

function escapeHtml(value) {
  const replacements = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  return String(value ?? "").replace(/[&<>"']/g, (character) => replacements[character]);
}

function viewExpression(name) {
  return `(() => { const v = document.getElementById("view-${name}"); return !!v && !v.hidden && v.getBoundingClientRect().height > 0; })()`;
}

function killChrome() {
  if (chrome && chrome.exitCode === null && chrome.signalCode === null) {
    try { chrome.kill("SIGKILL"); } catch {}
  }
}

async function stopChrome() {
  if (!chrome || chrome.exitCode !== null || chrome.signalCode !== null) return;
  const exited = new Promise((resolve) => chrome.once("exit", resolve));
  try { chrome.kill("SIGTERM"); } catch {}
  const timer = new Promise((resolve) => setTimeout(resolve, 3000, "timeout"));
  if (await Promise.race([exited, timer]) === "timeout") {
    try { chrome.kill("SIGKILL"); } catch {}
    await Promise.race([exited, new Promise((resolve) => setTimeout(resolve, 2000))]);
  }
}

process.on("exit", killChrome);
process.on("SIGINT", () => {
  killChrome();
  process.exit(130);
});
process.on("SIGTERM", () => {
  killChrome();
  process.exit(143);
});

function makeCdp(webSocket) {
  let nextId = 0;
  const pending = new Map();
  const listeners = new Map();
  const rejectPending = (error) => {
    for (const item of pending.values()) {
      clearTimeout(item.timer);
      item.reject(error);
    }
    pending.clear();
  };
  webSocket.addEventListener("message", (event) => {
    let message;
    try {
      message = JSON.parse(event.data);
    } catch {
      return;
    }
    if (message.id !== undefined) {
      const item = pending.get(message.id);
      if (!item) return;
      pending.delete(message.id);
      clearTimeout(item.timer);
      if (message.error) {
        item.reject(new Error(`${item.method}: ${message.error.message || JSON.stringify(message.error)}`));
      } else {
        item.resolve(message.result);
      }
      return;
    }
    const callbacks = listeners.get(message.method);
    if (!callbacks) return;
    for (const callback of [...callbacks]) {
      try {
        callback(message.params || {}, message.sessionId);
      } catch (error) {
        console.error(error?.stack || error);
      }
    }
  });
  webSocket.addEventListener("close", () => rejectPending(new Error("CDP WebSocket closed")));
  webSocket.addEventListener("error", () => rejectPending(new Error("CDP WebSocket error")));
  return {
    send(method, params = {}, sessionId) {
      return new Promise((resolve, reject) => {
        const id = ++nextId;
        const message = { id, method, params };
        if (sessionId) message.sessionId = sessionId;
        const timer = setTimeout(() => {
          pending.delete(id);
          reject(new Error(`CDP timeout: ${method}`));
        }, 20000);
        pending.set(id, { resolve, reject, timer, method });
        try {
          webSocket.send(JSON.stringify(message));
        } catch (error) {
          clearTimeout(timer);
          pending.delete(id);
          reject(error);
        }
      });
    },
    on(method, callback) {
      const callbacks = listeners.get(method) || [];
      callbacks.push(callback);
      listeners.set(method, callbacks);
      return () => {
        const current = listeners.get(method) || [];
        listeners.set(method, current.filter((item) => item !== callback));
      };
    },
  };
}

async function evaluate(expression) {
  const response = await cdp.send("Runtime.evaluate", {
    expression,
    awaitPromise: true,
    returnByValue: true,
  }, pageSession);
  if (response?.exceptionDetails) {
    const details = response.exceptionDetails;
    throw new Error(details.exception?.description || details.text || "Runtime.evaluate failed");
  }
  return response?.result?.value;
}

async function navigate(path, viewport, theme, resetStream = false) {
  errors.length = 0;
  documentStatus = 0;
  if (resetStream) {
    streamRequestIds.clear();
    streamDataCount = 0;
  }
  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width: viewport.width,
    height: viewport.height,
    deviceScaleFactor: 1,
    mobile: viewport.mobile,
  }, pageSession);
  const before = loadEventCount;
  const navigation = await cdp.send("Page.navigate", { url: base + path }, pageSession);
  if (navigation?.errorText) throw new Error(`Page.navigate ${path}: ${navigation.errorText}`);
  const deadline = Date.now() + 15000;
  while (loadEventCount === before && Date.now() < deadline) await sleep(50);
  if (loadEventCount === before) throw new Error(`Page.loadEventFired timeout for ${path}`);
  await evaluate(`(() => { const s = document.createElement("style"); s.id = "uicheck-still"; s.textContent = "*, *::before, *::after { transition: none !important; animation: none !important; }"; document.head.append(s); })()`);
  await sleep(1500);
  if (theme) {
    await evaluate(`BTTheme.set("${theme}")`);
    await sleep(400);
  }
}

async function postChat() {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 60000);
  try {
    const response = await fetch(base + "/v1/chat/completions", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "ui-alpha",
        messages: [{ role: "user", content: "hi" }],
        max_tokens: 8,
      }),
      signal: controller.signal,
    });
    await response.arrayBuffer();
    if (!response.ok) throw new Error(`chat completion answered HTTP ${response.status}`);
  } finally {
    clearTimeout(timer);
  }
}

async function dialogAnswer(timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  let last = "";
  while (Date.now() <= deadline) {
    const text = await evaluate(`(() => { const p = document.querySelector(".dlg-back pre.dlg-r"); return p && !p.hidden && p.textContent.trim() ? p.textContent.trim() : ""; })()`);
    if (text.includes("HTTP ")) return text;
    last = text;
    await sleep(200);
  }
  return last;
}

async function closeDialog() {
  await evaluate(`(() => { const b = document.querySelector('.dlg-back [data-x="cancel"]'); if (b && !document.querySelector(".dlg-back").hidden) b.click(); return true; })()`);
  await sleep(300);
}

function writeOutputs() {
  const passed = checks.filter((check) => check.ok && !check.skipped).length;
  const failed = checks.filter((check) => !check.ok && !check.skipped).length;
  const skippedCount = checks.filter((check) => check.skipped).length;
  writeFileSync(join(out, "report.json"), JSON.stringify({ base, at, checks, shots }, null, 2) + "\n");
  const orderedChecks = [...checks].sort((a, b) => Number(a.ok) - Number(b.ok));
  const rows = orderedChecks.map((check) => {
    const mark = check.skipped
      ? '<span style="color:#b58900">SKIP</span>'
      : check.ok
        ? '<span style="color:green">PASS</span>'
        : '<span style="color:red">FAIL</span>';
    return `<tr><td>${escapeHtml(check.name)}</td><td>${mark}</td><td>${escapeHtml(check.detail)}</td></tr>`;
  }).join("\n");
  const gallery = pages.map((page) => {
    const scenes = ["idle", "busy"].map((scene) => {
      const figures = [];
      for (const viewport of viewports) {
        for (const theme of themes) {
          const file = `${page.name}-${theme}-${viewport.name}-${scene}.png`;
          if (!shots.includes(file)) continue;
          const caption = `${theme} ${viewport.name} ${scene}`;
          figures.push(`<figure><img src="shots/${escapeHtml(file)}" width="320" alt="${escapeHtml(`${page.name} ${caption}`)}"><figcaption>${escapeHtml(caption)}</figcaption></figure>`);
        }
      }
      return `<h3>${escapeHtml(scene)}</h3>\n<div>${figures.join("\n")}</div>`;
    }).join("\n");
    return `<h2>${escapeHtml(page.name)}</h2>\n${scenes}`;
  }).join("\n");
  const html = `<!doctype html>
<html>
<head><meta charset="utf-8"><title>Flowtilla UI check</title></head>
<body>
<h1>Flowtilla UI check</h1>
<p>Base: ${escapeHtml(base)}</p>
<p>Time: ${escapeHtml(at)}</p>
<p>${escapeHtml(`${passed} passed, ${failed} failed, ${skippedCount} skipped`)}</p>
<table>
<thead><tr><th>Check</th><th>Result</th><th>Detail</th></tr></thead>
<tbody>
${rows}
</tbody>
</table>
${gallery}
</body>
</html>
`;
  writeFileSync(join(out, "index.html"), html);
}

const CONTRAST_SCAN = `(() => {
  const parse = (s) => { const m = s.match(/[\\d.]+/g); if (!m) return null; const v = m.map(Number); return { r: v[0], g: v[1], b: v[2], a: v.length > 3 ? v[3] : 1 }; };
  const lum = (c) => { const f = (x) => { x /= 255; return x <= 0.03928 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4); }; return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b); };
  const blend = (top, under) => ({ r: top.r * top.a + under.r * (1 - top.a), g: top.g * top.a + under.g * (1 - top.a), b: top.b * top.a + under.b * (1 - top.a), a: 1 });
  const bgOf = (el) => { const layers = []; for (let e = el; e; e = e.parentElement) { const c = parse(getComputedStyle(e).backgroundColor); if (c && c.a > 0) { layers.push(c); if (c.a >= 1) break; } } let base = { r: 255, g: 255, b: 255, a: 1 }; if (!layers.length || layers[layers.length - 1].a < 1) base = parse(getComputedStyle(document.documentElement).backgroundColor) || base; for (let i = layers.length - 1; i >= 0; i--) base = blend(layers[i], base); return base; };
  const bad = []; let n = 0; const seen = new Set();
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const t = walker.currentNode; if (!t.textContent.trim()) continue;
    const el = t.parentElement; if (!el || seen.has(el)) continue; seen.add(el);
    const r = el.getBoundingClientRect(); if (r.width === 0 || r.height === 0 || r.bottom < 0 || r.top > innerHeight) continue;
    const cs = getComputedStyle(el); if (cs.visibility === "hidden" || el.closest("[hidden], [inert], [aria-hidden=true]")) continue;
    if (el.closest("button[disabled], input[disabled], select[disabled]")) continue;
    let op = 1; for (let e = el; e; e = e.parentElement) op *= Number(getComputedStyle(e).opacity); if (op === 0) continue;
    const bg = bgOf(el); const fg = blend(parse(cs.color), bg); const seenFg = blend({ ...fg, a: op }, bg);
    const hi = Math.max(lum(seenFg), lum(bg)), lo = Math.min(lum(seenFg), lum(bg)); const ratio = (hi + 0.05) / (lo + 0.05);
    const size = parseFloat(cs.fontSize), weight = Number(cs.fontWeight) || 400; const need = size >= 24 || (size >= 18.66 && weight >= 700) ? 3 : 4.5;
    n++;
    if (ratio < need) bad.push(ratio.toFixed(2) + "<" + need + " \\"" + t.textContent.trim().slice(0, 30) + "\\" " + el.tagName.toLowerCase() + (el.className && typeof el.className === "string" ? "." + el.className.trim().split(/\\s+/).join(".") : ""));
  }
  return { n, bad };
})()`;

let failure = null;
try {
  const binary = process.env.CHROME || "google-chrome";
  chrome = spawn(binary, [
    "--headless=new",
    "--remote-debugging-port=0",
    `--user-data-dir=${join(out, "profile")}`,
    "--no-first-run",
    "--no-default-browser-check",
    "--hide-scrollbars",
    "--mute-audio",
    "about:blank",
  ], { stdio: "ignore" });
  chrome.on("error", (error) => {
    chromeError = error;
  });
  chrome.on("exit", (code, signal) => {
    chromeExit = { code, signal };
  });

  const portFile = join(out, "profile", "DevToolsActivePort");
  let webSocketUrl;
  const portDeadline = Date.now() + 15000;
  while (Date.now() < portDeadline) {
    if (chromeError) throw chromeError;
    if (chromeExit) throw new Error(`Chrome exited before DevTools was ready: ${chromeExit.code ?? chromeExit.signal}`);
    try {
      const lines = readFileSync(portFile, "utf8").split(/\r?\n/);
      if (lines.length >= 2 && lines[0].trim() && lines[1].trim()) {
        webSocketUrl = `ws://127.0.0.1:${lines[0].trim()}${lines[1].trim()}`;
        break;
      }
    } catch {}
    await sleep(100);
  }
  if (!webSocketUrl) throw new Error("Chrome DevTools port was not published within 15 s");

  socket = new WebSocket(webSocketUrl);
  cdp = makeCdp(socket);
  await new Promise((resolve, reject) => {
    socket.addEventListener("open", resolve, { once: true });
    socket.addEventListener("error", () => reject(new Error("Could not connect to Chrome DevTools")), { once: true });
    socket.addEventListener("close", () => reject(new Error("Chrome DevTools socket closed before opening")), { once: true });
  });

  const created = await cdp.send("Target.createTarget", { url: "about:blank" });
  const attached = await cdp.send("Target.attachToTarget", { targetId: created.targetId, flatten: true });
  pageSession = attached.sessionId;

  cdp.on("Page.loadEventFired", (_params, sessionId) => {
    if (sessionId === pageSession) loadEventCount += 1;
  });
  cdp.on("Page.frameNavigated", (params, sessionId) => {
    if (sessionId === pageSession && !params.frame.parentId) errors.length = 0;   // a new document: the old page's errors are not this one's
  });
  cdp.on("Runtime.consoleAPICalled", (params, sessionId) => {
    if (sessionId !== pageSession || (params.type !== "error" && params.type !== "assert")) return;
    const text = (params.args || []).map((argument) => {
      return argument.value !== undefined ? String(argument.value) : (argument.description || "");
    }).join(" ");
    errors.push(text);
  });
  cdp.on("Runtime.exceptionThrown", (params, sessionId) => {
    if (sessionId !== pageSession) return;
    const details = params.exceptionDetails || {};
    errors.push(details.exception?.description || details.text || "Runtime exception");
  });
  cdp.on("Log.entryAdded", (params, sessionId) => {
    if (sessionId !== pageSession) return;
    const entry = params.entry || {};
    if (entry.level === "error" && !(entry.url && entry.url.endsWith("/favicon.ico"))) {
      errors.push(entry.text || entry.url || "Log error");
    }
  });
  cdp.on("Network.responseReceived", (params, sessionId) => {
    if (sessionId === pageSession && params.type === "Document") {
      documentStatus = params.response?.status;
    }
  });
  cdp.on("Network.requestWillBeSent", (params, sessionId) => {
    if (sessionId !== pageSession) return;
    if ((params.request?.url || "").includes("api/state/stream")) {
      streamRequestIds.add(params.requestId);
    }
  });
  cdp.on("Network.dataReceived", (params, sessionId) => {
    if (sessionId === pageSession && streamRequestIds.has(params.requestId)) {
      streamDataCount += 1;
    }
  });

  for (const domain of ["Page", "Runtime", "Log", "Network"]) {
    await cdp.send(`${domain}.enable`, {}, pageSession);
  }

  async function runMatrix(scene) {
    for (const viewport of viewports) {
      for (const theme of themes) {
        for (const page of pages) {
          await navigate(page.path, viewport, theme);
          const scan = await evaluate(CONTRAST_SCAN);
          record(`contrast ${page.name} ${theme} ${viewport.name} ${scene}`, scan.bad.length === 0, scan.bad.length ? scan.bad.slice(0, 3).join(" | ") : `${scan.n} text elements at AA`);
          const viewVisible = await evaluate(viewExpression(page.name));
          const appliedTheme = await evaluate("document.documentElement.dataset.theme");
          const loadFailures = [];
          if (documentStatus !== 200) loadFailures.push(`document status=${documentStatus}`);
          if (!viewVisible) loadFailures.push(`view-${page.name} is not visible`);
          if (appliedTheme !== theme) loadFailures.push(`applied theme=${appliedTheme}`);
          record(
            `load ${page.name} ${theme} ${viewport.name} ${scene}`,
            loadFailures.length === 0,
            loadFailures.length ? loadFailures.join("; ") : `status=200 view=${page.name} visible theme=${theme}`,
          );
          record(
            `console ${page.name} ${theme} ${viewport.name} ${scene}`,
            errors.length === 0,
            errors.join(" | ").slice(0, 400),
          );

          if (viewport.name === "phone") {
            const phoneState = await evaluate(`(() => {
              const n = document.querySelector(".top .nav");
              const r = n ? n.getBoundingClientRect() : null;
              return {
                overflow: document.documentElement.scrollWidth <= ${viewport.width},
                nav: !!n && getComputedStyle(n).position === "fixed" && Math.abs(innerHeight - r.bottom) <= 1,
                scrollWidth: document.documentElement.scrollWidth,
                innerWidth
              };
            })()`);
            const phoneFailures = [];
            if (!phoneState.overflow) {
              phoneFailures.push(`horizontal overflow: scrollWidth=${phoneState.scrollWidth}, width=${viewport.width}`);
            }
            if (!phoneState.nav) phoneFailures.push("nav is not fixed at the bottom");
            record(
              `phone ${page.name} ${theme} ${scene}`,
              phoneFailures.length === 0,
              phoneFailures.length ? phoneFailures.join("; ") : "no overflow; nav fixed at the bottom",
            );
          }

          if (page.name === "console") {
            const problem = await evaluate(`(() => { const v = document.getElementById("view-console"); const h = document.getElementById("ov-head"); if (!v || !h) return "no totals block"; const shown = [...v.children].filter((c) => c.getClientRects().length > 0 && getComputedStyle(c).display !== "none"); const r = h.getBoundingClientRect(); const need = ["decode", "prefill", "busy", "queue"].filter((k) => !h.querySelector('b[data-t="' + k + '"]')); const bad = []; if (shown[0] !== h) bad.push("first=" + (shown[0] ? (shown[0].id || shown[0].className) : "none")); if (!(r.height > 0 && r.top >= 0 && r.top < innerHeight / 3)) bad.push("top=" + Math.round(r.top) + " height=" + Math.round(r.height)); if (need.length) bad.push("missing " + need.join(",")); if (!/tok\\/s/.test(h.textContent)) bad.push("no tok/s"); return bad.join("; "); })()`);
            record(`totals first ${theme} ${viewport.name} ${scene}`, problem === "", problem || "the totals block is first and visible");
          }

          if (page.name === "console") {
            const x = await evaluate(`(() => { const vis = (e) => !!e && e.getClientRects().length > 0 && getComputedStyle(e).display !== "none" && getComputedStyle(e).visibility !== "hidden" && e.getBoundingClientRect().height > 0; return { exp: vis(document.querySelector("#view-console .col.exp")), saver: vis(document.getElementById("ss")) }; })()`);
            record(`no experts ${theme} ${viewport.name} ${scene}`, !x.exp && !x.saver, `experts shown=${x.exp}; saver shown=${x.saver}`);
          }

          if (viewport.name === "phone") {
            const clear = await evaluate(`(() => { const v = document.getElementById("view-${page.name}"); const f = document.getElementById("foot-${page.name}"); if (!v || !f) return true; return f.getBoundingClientRect().top >= v.getBoundingClientRect().bottom - 1; })()`);
            record(`footer clear ${page.name} ${theme} ${scene}`, clear, clear ? "the footer sits after the view" : "the footer covers the view");
          }

          if (viewport.name === "phone" && page.name === "console") {
            const head = await evaluate(`(() => { const top = document.querySelector(".top"); const brand = top.querySelector(".brand").getBoundingClientRect(); const items = [...top.children].filter((c) => c.getClientRects().length > 0 && getComputedStyle(c).display !== "none" && getComputedStyle(c).position !== "fixed"); const left = items.filter((c) => { const r = c.getBoundingClientRect(); return r.top < brand.bottom && r.left < brand.left - 1; }).map((c) => c.className || c.tagName); const share = top.querySelector('[data-k="share"]'); return { left, shareShown: !!share && share.getClientRects().length > 0 }; })()`);
            await evaluate('document.querySelector(".top [data-k=\\"more\\"]").click(); true');
            await sleep(300);
            const inMenu = await evaluate('!!document.querySelector(".top .pp [data-act=\\"best\\"]")');
            await evaluate('document.querySelector(".top [data-k=\\"more\\"]").click(); true');
            await sleep(200);
            record(`phone header ${theme} ${scene}`, head.left.length === 0 && !head.shareShown && inMenu, `left of wordmark=${head.left.join(",") || "none"}; share button shown=${head.shareShown}; share in menu=${inMenu}`);
          }

          const screenshot = await cdp.send("Page.captureScreenshot", { format: "png" }, pageSession);
          const file = `${page.name}-${theme}-${viewport.name}-${scene}.png`;
          writeFileSync(join(shotsDir, file), Buffer.from(screenshot.data, "base64"));
          shots.push(file);
        }
      }
    }
  }

  await runMatrix("idle");

  await navigate("/", viewports[0], "dark", true);
  await evaluate("window.__uicheck = 1");
  await evaluate(`document.querySelector('.top .nav a[href$="api-monitor"]').click()`);
  await sleep(800);
  const stateBefore = await evaluate("JSON.stringify(typeof BTBar !== 'undefined' && BTBar.snapshot ? BTBar.snapshot() : null)");
  const rowsBefore = await evaluate(`document.querySelectorAll("#rows .mon-row").length`);
  let postError = "";
  try {
    await postChat();
  } catch (error) {
    postError = error?.message || String(error);
  }
  let stateChanged = false;
  let rowAppeared = false;
  let pollError = "";
  const pollDeadline = Date.now() + 10000;
  while (Date.now() < pollDeadline && !(stateChanged && rowAppeared)) {
    try {
      stateChanged = stateChanged || (await evaluate("JSON.stringify(typeof BTBar !== 'undefined' && BTBar.snapshot ? BTBar.snapshot() : null)")) !== stateBefore;
      rowAppeared = rowAppeared || await evaluate(`[...document.querySelectorAll("#rows .mon-row")].length > ${rowsBefore} && [...document.querySelectorAll("#rows .mon-row")].some((row) => row.textContent.includes("completions"))`);
    } catch (error) {
      pollError = error?.message || String(error);
      break;
    }
    if (!(stateChanged && rowAppeared)) await sleep(250);
  }
  const marker = await evaluate("window.__uicheck === 1");
  const pathname = (await evaluate("location.pathname")) || "";
  record("live state stream", stateChanged && !postError, `state changed after a chat completion: ${stateChanged}; stream chunks: ${streamDataCount}${postError ? "; POST=" + postError : ""}`);
  const rowFailures = [];
  if (!rowAppeared) rowFailures.push(`no new chat completions row (rows before: ${rowsBefore})`);
  if (!marker) rowFailures.push("page reloaded");
  if (!pathname.endsWith("/api-monitor")) rowFailures.push(`path=${pathname}`);
  if (postError) rowFailures.push(`POST=${postError}`);
  if (pollError) rowFailures.push(`poll=${pollError}`);
  record("live requests row", rowFailures.length === 0, rowFailures.length ? rowFailures.join("; ") : `a new row without a reload (rows before: ${rowsBefore})`);

  await navigate("/", viewports[0], "dark");
  let reached = false;
  let presses = 0;
  for (let index = 0; index < 30; index += 1) {
    presses += 1;
    await cdp.send("Input.dispatchKeyEvent", {
      type: "keyDown",
      key: "Tab",
      code: "Tab",
      windowsVirtualKeyCode: 9,
    }, pageSession);
    await cdp.send("Input.dispatchKeyEvent", {
      type: "keyUp",
      key: "Tab",
      code: "Tab",
      windowsVirtualKeyCode: 9,
    }, pageSession);
    reached = await evaluate(`document.activeElement && document.activeElement.matches('.top .nav a[href$="cards"]')`);
    if (reached) break;
  }
  record("keyboard reaches nav", reached, String(presses));
  if (!reached) {
    record("keyboard opens cards", false, "skipped: Tab never reached the Cards link");
  } else {
    await evaluate("window.__uicheck = 2");
    await cdp.send("Input.dispatchKeyEvent", {
      type: "keyDown",
      key: "Enter",
      code: "Enter",
      windowsVirtualKeyCode: 13,
      text: "\r",
    }, pageSession);
    await cdp.send("Input.dispatchKeyEvent", {
      type: "keyUp",
      key: "Enter",
      code: "Enter",
      windowsVirtualKeyCode: 13,
    }, pageSession);
    await sleep(800);
    const cardsPath = await evaluate("location.pathname") || "";
    const cardsVisible = await evaluate(viewExpression("cards"));
    const keyboardMarker = await evaluate("window.__uicheck === 2");
    const keyboardFailures = [];
    if (!cardsPath.endsWith("/cards")) keyboardFailures.push(`path=${cardsPath}`);
    if (!cardsVisible) keyboardFailures.push("view-cards is not visible");
    if (!keyboardMarker) keyboardFailures.push("window.__uicheck !== 2");
    record(
      "keyboard opens cards",
      keyboardFailures.length === 0,
      keyboardFailures.length ? keyboardFailures.join("; ") : "cards opened without reload",
    );
  }

  await navigate("/", viewports[0], "dark");
  const focusFailures = [];
  let focusChecked = 0;
  for (let index = 0; index < 15; index += 1) {
    await pressKey("Tab", "Tab", 9);
    const focus = await evaluate(`(() => { const a = document.activeElement; if (!a || a === document.body || a === document.documentElement) return null; const cs = getComputedStyle(a); const ring = (cs.outlineStyle !== "none" && parseFloat(cs.outlineWidth) > 0 && !/rgba\\(.*,\\s*0\\)$/.test(cs.outlineColor) && cs.outlineColor !== "transparent") || cs.boxShadow !== "none"; return { ring, what: a.tagName.toLowerCase() + (typeof a.className === "string" && a.className ? "." + a.className.trim().split(/\\s+/)[0] : "") + " " + ((a.getAttribute("aria-label") || a.textContent || "").trim().slice(0, 20)) }; })()`);
    if (!focus) continue;
    focusChecked += 1;
    if (!focus.ring) focusFailures.push(focus);
  }
  record("focus ring", focusChecked > 0 && focusFailures.length === 0, focusFailures.length ? focusFailures.map((f) => f.what).join(" | ").slice(0, 400) : `${focusChecked} focus stops show a ring`);

  await navigate("/", viewports[0], "dark");
  await evaluate("window.__uicheck = 3");
  for (const [key, pathEnd, view] of [["c", "/cards", "cards"], ["e", "/engines", "engines"], ["t", "/timeline", "timeline"], ["r", "/api-monitor", "requests"], ["o", "/", "console"]]) {
    if (key === "o") {   // start from another page, or g o would pass by staying on "/"
      await evaluate(`document.querySelector('.top .nav a[href$="cards"]').click()`);
      await sleep(500);
    }
    await letter("g");
    await letter(key);
    await sleep(500);
    const p = await evaluate("location.pathname") || "";
    const gViewVisible = await evaluate(viewExpression(view));
    const gMarker = await evaluate("window.__uicheck === 3");
    const ok = (pathEnd === "/" ? p === "/" : p.endsWith(pathEnd)) && gViewVisible && gMarker;
    record(`g ${key} opens ${view}`, ok, `path=${p}`);
  }
  await letter("g");
  await letter("r");
  await sleep(500);
  await evaluate(`document.getElementById("search").value = ""; document.getElementById("search").focus(); true`);
  await letter("g");
  await letter("c");
  await sleep(500);
  const fieldPath = await evaluate("location.pathname") || "";
  const fieldValue = await evaluate(`document.getElementById("search").value`);
  record("g keys ignored in a field", fieldPath.endsWith("/api-monitor") && fieldValue === "gc", `path=${fieldPath}; field=${fieldValue}`);
  await evaluate(`document.getElementById("search").value = ""; document.activeElement.blur(); true`);

  await navigate("/cards", viewports[0], "dark");
  const dialogOpener = await evaluate(`(() => { const b = document.querySelector('.ctl[data-ctl="load"]'); if (!b) return false; b.dataset.uic = "opener"; b.focus(); b.click(); return true; })()`);
  if (!dialogOpener) {
    record("escape closes dialog", false, "no Load button on Cards");
  } else {
    await sleep(400);
    const opened = await evaluate(`!document.querySelector(".dlg-back").hidden`);
    await pressKey("Escape", "Escape", 27);
    await sleep(400);
    const closed = await evaluate(`document.querySelector(".dlg-back").hidden`);
    const back = await evaluate(`document.activeElement && document.activeElement.dataset.uic === "opener"`);
    record("escape closes dialog", opened && closed && back, `opened=${opened}; closed=${closed}; focus back=${back}`);
  }

  try {
    await navigate("/cards", viewports[0], "dark");
    const GATE_BODY = '{"error": {"message": "the model can be loaded or unloaded only from this machine when no API key is set; set an API key to use controls from another machine"}}';
    cdp.on("Fetch.requestPaused", (event, sessionId) => {
      if (sessionId !== pageSession) return;
      cdp.send("Fetch.fulfillRequest", {
        requestId: event.requestId,
        responseCode: 403,
        responseHeaders: [{ name: "content-type", value: "application/json" }],
        body: Buffer.from(GATE_BODY).toString("base64"),
      }, pageSession).catch((error) => console.error(`Fetch.fulfillRequest: ${error.message}`));
    });
    await cdp.send("Fetch.enable", { patterns: [{ urlPattern: "*/v1/load", requestStage: "Request" }] }, pageSession);
    const clicked = await evaluate(`(() => { const b = document.querySelector('.ctl[data-ctl="load"]'); if (!b) return false; b.click(); return true; })()`);
    if (!clicked) {
      record("controls 403 shown", false, "no Load button");
    } else {
      await sleep(300);
      await evaluate(`document.querySelector('.dlg-back [data-x="ok"]').click()`);
      const text = await dialogAnswer(6000);
      record("controls 403 shown", text.includes("HTTP 403") && text.includes("only from this machine"), text.slice(0, 300) || "no answer shown");
    }
  } catch (error) {
    record("controls 403 shown", false, (error?.message || String(error)).slice(0, 400));
  } finally {
    try {
      await cdp.send("Fetch.disable", {}, pageSession);
    } catch {}
    try {
      await closeDialog();
    } catch {}
  }

  let busyPosts = [];
  try {
    busyPosts = Array.from({ length: 12 }, () => fetch(base + "/v1/chat/completions", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ model: "ui-alpha", messages: [{ role: "user", content: "LONGREPLY" }], max_tokens: 64 }) }).then((r) => r.arrayBuffer()).catch(() => null));
    const unloadDeadline = Date.now() + 8000;
    let unloadClicked = false;
    while (Date.now() < unloadDeadline) {
      unloadClicked = await evaluate(`!!document.querySelector('.ctl[data-ctl="unload"][data-model="ui-alpha"]')`);
      if (unloadClicked) break;
      await sleep(200);
    }
    let busyNow = false;
    const busyDeadline = Date.now() + 8000;
    while (unloadClicked && Date.now() < busyDeadline) {
      busyNow = await evaluate(`(() => { const s = typeof BTBar !== "undefined" && BTBar.snapshot ? BTBar.snapshot() : null; const t = s && s.total; return !!t && ((t.busy || 0) + (t.queued || 0)) > 0; })()`);
      if (busyNow) break;
      await sleep(100);
    }
    if (!unloadClicked || !busyNow) {
      record("unload refused while busy (model_busy)", false, unloadClicked ? "the model never showed busy" : "no Unload button");
    } else {
      await evaluate(`document.querySelector('.ctl[data-ctl="unload"][data-model="ui-alpha"]').click()`);
      await sleep(300);
      await evaluate(`document.querySelector('.dlg-back [data-x="ok"]').click()`);
      const text = await dialogAnswer(6000);
      record("unload refused while busy (model_busy)", text.includes("HTTP 409") && text.includes("model_busy"), text.slice(0, 300) || "no answer shown");
    }
  } catch (error) {
    record("unload refused while busy (model_busy)", false, (error?.message || String(error)).slice(0, 400));
  } finally {
    let capTimer;
    await Promise.race([Promise.allSettled(busyPosts), new Promise((resolve) => { capTimer = setTimeout(resolve, 60000); })]);
    clearTimeout(capTimer);
    try {
      await closeDialog();
    } catch {}
  }

  const bin = process.env.LLM_STATS || (process.env.PATH || "").split(delimiter)
    .map((dir) => join(dir, "llm-stats"))
    .find((candidate) => existsSync(candidate));
  if (!bin) {
    record("totals vs llm-stats", true, "skipped: llm-stats not found (set LLM_STATS)", true);
  } else {
    try {
      await navigate("/", viewports[0], "dark");
      let wasIdle = false;
      const readyDeadline = Date.now() + 30000;
      while (Date.now() < readyDeadline) {
        const idle = await evaluate(`(() => { const b = document.querySelector('#ov-head b[data-t="busy"]'); return !!b && b.textContent.trim().startsWith("0/"); })()`);
        wasIdle = idle;
        if (idle) break;
        await sleep(250);
      }
      if (!wasIdle) throw new Error("the Overview never showed busy 0 within 30 s; not comparing live figures");
      await sleep(3000);
      const stdout = await new Promise((resolve, reject) => execFile(bin, ["--once", "--port", new URL(base).port, "--host", "127.0.0.1", "--color", "never"], { timeout: 20000 }, (error, out) => error ? reject(error) : resolve(String(out))));
      writeFileSync(join(out, "llm-stats.txt"), stdout);
      const page = await evaluate(`({ head: ["busy", "queue", "ready"].map((k) => { const b = document.querySelector('#ov-head b[data-t="' + k + '"]'); return b ? b.textContent.trim() : ""; }), rows: [...document.querySelectorAll("#ov-table table.ovt tr.ovr")].map((tr) => [...tr.cells].map((c) => c.textContent.trim())) })`);
      const header = stdout.split("\n").find((l) => l.startsWith("Router :"));
      const tokens = header ? header.trim().split(/\s+/) : [];
      const tokenAfter = (name) => {
        const index = tokens.indexOf(name);
        return index === -1 ? "" : tokens[index + 1] || "";
      };
      const statsHead = ["busy", "queue", "ready"].map(tokenAfter);
      const rows = stdout.split("\n").filter((l) => /^\[.\] /.test(l)).map((line) => {
        const rest = line.slice(24);
        const figures = rest.slice(21).trim().split(/\s+/);
        return {
          name: line.slice(4, 23).trim(),
          state: rest.slice(2, 10).trim(),
          "mode-gpu": rest.slice(11, 21).trim(),
          busy: figures[0] || "",
          prefill: figures[1] || "",
          gen: figures[2] || "",
          cache: figures[3] || "",
          reqs: figures[4] || "",
        };
      });
      const diffs = [];
      const headerFields = ["busy", "queue", "ready"];
      for (let i = 0; i < headerFields.length; i++) {
        const pageValue = page.head[i] ?? "";
        const statsValue = statsHead[i] ?? "";
        if (pageValue !== statsValue) diffs.push(`header ${headerFields[i]}: page=${pageValue} llm-stats=${statsValue}`);
      }
      const pageRows = page.rows;
      const cut19 = (name) => (name.length <= 19 ? name : name.slice(0, 18) + "~");
      const pageByName = new Map(pageRows.map((cells) => [cut19(cells[1]), cells]));
      const statsByName = new Map(rows.map((row) => [row.name, row]));
      for (const row of rows) {
        if (!pageByName.has(row.name)) diffs.push(`missing ${row.name} in page`);
      }
      for (const cells of pageRows) {
        if (!statsByName.has(cut19(cells[1]))) diffs.push(`missing ${cut19(cells[1])} in llm-stats`);
      }
      const modelFields = ["state", "mode-gpu", "busy", "prefill", "gen", "cache", "reqs"];
      for (const row of rows) {
        const cells = pageByName.get(row.name);
        if (!cells) continue;
        for (let i = 0; i < modelFields.length; i++) {
          const field = modelFields[i];
          const pageValue = cells[i + 2] ?? "";
          const statsValue = row[field] ?? "";
          if (pageValue !== statsValue) diffs.push(`${row.name} ${field}: page=${pageValue} llm-stats=${statsValue}`);
        }
      }
      record("totals vs llm-stats", diffs.length === 0, diffs.length ? diffs.join(" | ").slice(0, 400) : `header and ${rows.length} model rows match`);
    } catch (error) {
      record("totals vs llm-stats", false, (error?.message || String(error)).slice(0, 400));
    }
  }

  let pumping = true;
  let pumps = [];
  try {
    const loadResults = [];
    const loadStatuses = [];
    for (const model of ["ui-alpha", "ui-beta"]) {
      const r = await fetch(base + "/v1/load", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ model }),
      });
      const body = await r.text();
      loadStatuses.push(r.status);
      loadResults.push(`${model}=${r.status}`);
    }
    record("busy scene loads", loadStatuses.every((status) => status === 200), loadResults.join(" "));

    const pumpOne = async (model) => {
      while (pumping) {
        await fetch(base + "/v1/chat/completions", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ model, messages: [{ role: "user", content: "LONGREPLY" }], max_tokens: 64 }),
        }).then((r) => r.arrayBuffer()).catch(() => null);
      }
    };
    pumps = ["ui-alpha", "ui-alpha", "ui-beta", "ui-beta"].map(pumpOne);
    await sleep(3000);

    await navigate("/", viewports[0], "dark");
    let decodeText = "";
    let decodePositive = false;
    const decodeDeadline = Date.now() + 10000;
    while (Date.now() < decodeDeadline) {
      const decodeState = await evaluate(`(() => { const el = document.querySelector('#ov-head b[data-t="decode"]'); const text = (el || {}).textContent || "0"; return { text, positive: parseFloat((document.querySelector('#ov-head b[data-t="decode"]') || {}).textContent || "0") > 0 }; })()`);
      decodeText = decodeState.text;
      decodePositive = decodeState.positive;
      if (decodePositive) break;
      await sleep(250);
    }
    record("busy totals show decode", decodePositive, decodeText);

    await runMatrix("busy");
  } catch (error) {
    record("busy scene", false, (error?.message || String(error)).slice(0, 400));
  } finally {
    pumping = false;
    let pumpTimer;
    await Promise.race([Promise.allSettled(pumps), new Promise((resolve) => { pumpTimer = setTimeout(resolve, 60000); })]); clearTimeout(pumpTimer);
  }
} catch (error) {
  failure = error;
  record("harness error", false, (error?.message || String(error)).slice(0, 400));
  console.error(error?.stack || error);
} finally {
  await stopChrome();
  try {
    writeOutputs();
  } catch (error) {
    if (!failure) failure = error;
    console.error(error?.stack || error);
  }
  if (socket) {
    try {
      socket.close();
    } catch {}
  }
}

const exitCode = failure || checks.some((check) => !check.ok) ? 1 : 0;
process.exitCode = exitCode;
