import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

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

function record(name, ok, detail = "") {
  const item = { name, ok: Boolean(ok), detail: String(detail) };
  checks.push(item);
  console.log(`${item.ok ? "PASS" : "FAIL"} ${name} - ${item.detail}`);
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

function writeOutputs() {
  const passed = checks.filter((check) => check.ok).length;
  const failed = checks.length - passed;
  writeFileSync(join(out, "report.json"), JSON.stringify({ base, at, checks, shots }, null, 2) + "\n");
  const orderedChecks = [...checks].sort((a, b) => Number(a.ok) - Number(b.ok));
  const rows = orderedChecks.map((check) => {
    const mark = check.ok
      ? '<span style="color:green">PASS</span>'
      : '<span style="color:red">FAIL</span>';
    return `<tr><td>${escapeHtml(check.name)}</td><td>${mark}</td><td>${escapeHtml(check.detail)}</td></tr>`;
  }).join("\n");
  const gallery = pages.map((page) => {
    const figures = [];
    for (const viewport of viewports) {
      for (const theme of themes) {
        const file = `${page.name}-${theme}-${viewport.name}.png`;
        if (!shots.includes(file)) continue;
        const caption = `${theme} ${viewport.name}`;
        figures.push(`<figure><img src="shots/${escapeHtml(file)}" width="320" alt="${escapeHtml(`${page.name} ${caption}`)}"><figcaption>${escapeHtml(caption)}</figcaption></figure>`);
      }
    }
    return `<h2>${escapeHtml(page.name)}</h2>\n<div>${figures.join("\n")}</div>`;
  }).join("\n");
  const html = `<!doctype html>
<html>
<head><meta charset="utf-8"><title>Flowtilla UI check</title></head>
<body>
<h1>Flowtilla UI check</h1>
<p>Base: ${escapeHtml(base)}</p>
<p>Time: ${escapeHtml(at)}</p>
<p>${escapeHtml(`${passed} passed, ${failed} failed`)}</p>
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

  for (const viewport of viewports) {
    for (const theme of themes) {
      for (const page of pages) {
        await navigate(page.path, viewport, theme);
        const viewVisible = await evaluate(viewExpression(page.name));
        const appliedTheme = await evaluate("document.documentElement.dataset.theme");
        const loadFailures = [];
        if (documentStatus !== 200) loadFailures.push(`document status=${documentStatus}`);
        if (!viewVisible) loadFailures.push(`view-${page.name} is not visible`);
        if (appliedTheme !== theme) loadFailures.push(`applied theme=${appliedTheme}`);
        record(
          `load ${page.name} ${theme} ${viewport.name}`,
          loadFailures.length === 0,
          loadFailures.length ? loadFailures.join("; ") : `status=200 view=${page.name} visible theme=${theme}`,
        );
        record(
          `console ${page.name} ${theme} ${viewport.name}`,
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
            `phone ${page.name} ${theme}`,
            phoneFailures.length === 0,
            phoneFailures.length ? phoneFailures.join("; ") : "no overflow; nav fixed at the bottom",
          );
        }

        const screenshot = await cdp.send("Page.captureScreenshot", { format: "png" }, pageSession);
        const file = `${page.name}-${theme}-${viewport.name}.png`;
        writeFileSync(join(shotsDir, file), Buffer.from(screenshot.data, "base64"));
        shots.push(file);
      }
    }
  }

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
