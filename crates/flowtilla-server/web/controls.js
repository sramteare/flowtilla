"use strict";
/* The page's controls (P7.6, docs/web-ui-design.md section 5): one confirm dialog for every control. The dialog names the action and
   its effect, Cancel has the focus and Escape cancels; Confirm sends the calls one after another and the dialog then shows each
   call's own answer verbatim (the status code and the body's message), a refusal included. Nothing on the page changes here: the
   state stream and /v1/cards show what took. */
const BTControls = (() => {
  const t = (k, p) => BTI18N.t(k, p);
  const esc = (s) => BTConsoleKit.esc(s);
  let opener = null;

  const allowed = () => {
    const key = BTLock.key();
    const host = location.hostname;
    const ok = (typeof key === "string" && key.length > 0) ||
      host === "127.0.0.1" || host === "localhost" || host === "::1" || host === "[::1]" ||
      /^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(host);
    return { ok, why: ok ? "" : t("ctl.needsKey") };
  };

  const button = (act, data, label) => {
    const state = allowed();
    let html = `<button type="button" class="ctl" data-ctl="${act}"`;
    for (const name of Object.keys(data)) {
      html += ` data-${name}="${esc(data[name])}"`;
    }
    html += state.ok ? "" : ` disabled title="${esc(state.why)}"`;
    html += `>${esc(label)}</button>`;
    return html;
  };

  const post = async (path, body) => {
    const key = BTLock.key();
    try {
      const response = await fetch(path, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(key ? { Authorization: `Bearer ${key}` } : {})
        },
        body: JSON.stringify(body)
      });
      const reply = await response.text();
      const trimmed = reply.trim();
      try {
        const parsed = JSON.parse(trimmed);
        if (parsed && typeof parsed === "object" && parsed.error &&
            typeof parsed.error === "object" && !Array.isArray(parsed.error)) {
          const error = parsed.error;
          return {
            status: response.status,
            text: `${error.type ? error.type + ": " : ""}${error.message || ""}`
          };
        }
      } catch (_) {
      }
      return { status: response.status, text: trimmed };
    } catch (err) {
      return { status: 0, text: String(err.message || err) };
    }
  };

  let backdrop = null;
  let titleElement = null;
  let effectElement = null;
  let resultElement = null;
  let cancelButton = null;
  let okButton = null;
  let open = false;
  let busy = false;
  let listening = false;
  let runId = 0;
  let pendingCalls = [];

  const close = () => {
    backdrop.hidden = true;
    open = false;
    if (listening) {
      document.removeEventListener("keydown", onKeydown);
      listening = false;
    }
    if (opener && opener.isConnected && typeof opener.focus === "function") opener.focus();
    opener = null;
  };

  const onKeydown = (event) => {
    if (event.key === "Escape" && open && !busy) {
      event.preventDefault();
      close();
    }
  };

  const ensureDialog = () => {
    if (backdrop) return;
    const template = document.createElement("template");
    template.innerHTML = `<div class="dlg-back" hidden><div class="dlg" role="dialog" aria-modal="true" aria-labelledby="dlg-t"><h2 id="dlg-t"></h2><p class="dlg-e"></p><pre class="dlg-r" hidden></pre><div class="dlg-b"><button type="button" class="btn q" data-x="cancel"></button><button type="button" class="btn" data-x="ok"></button></div></div></div>`;
    backdrop = template.content.firstElementChild;
    titleElement = backdrop.querySelector("h2");
    effectElement = backdrop.querySelector(".dlg-e");
    resultElement = backdrop.querySelector(".dlg-r");
    cancelButton = backdrop.querySelector('[data-x="cancel"]');
    okButton = backdrop.querySelector('[data-x="ok"]');
    document.body.appendChild(backdrop);

    cancelButton.addEventListener("click", () => close());
    okButton.addEventListener("click", () => {
      if (open && !busy && !okButton.hidden) run(pendingCalls);
    });
    backdrop.addEventListener("click", (event) => {
      if (event.target === backdrop && !busy) close();
    });
  };

  const run = async (calls) => {
    if (!open || busy || calls.length === 0) return;
    const id = runId;
    const lines = [];
    busy = true;
    cancelButton.disabled = true;
    okButton.disabled = true;
    resultElement.hidden = false;
    resultElement.textContent = t("ctl.working");

    for (const call of calls) {
      const r = await post(call.path, call.body);
      if (id === runId && open) {
        lines.push(`${call.label}: ${r.status === 0 ? t("ctl.noAnswer") : "HTTP " + r.status} ${r.text}`);
        resultElement.textContent = lines.join("\n");
      }
    }

    if (id !== runId) return;
    busy = false;
    if (!open) return;
    okButton.hidden = true;
    cancelButton.textContent = t("ctl.close");
    cancelButton.disabled = false;
    cancelButton.focus();
  };

  const ask = ({ title, effect, calls }) => {
    opener = document.activeElement;
    ensureDialog();
    runId += 1;
    pendingCalls = calls;
    open = true;
    busy = false;
    titleElement.textContent = title;
    effectElement.textContent = effect;
    resultElement.hidden = true;
    resultElement.textContent = "";
    cancelButton.textContent = t("ctl.cancel");
    cancelButton.disabled = false;
    okButton.textContent = t("ctl.confirm");
    okButton.hidden = calls.length === 0;
    okButton.disabled = calls.length === 0;
    backdrop.hidden = false;
    if (!listening) {
      document.addEventListener("keydown", onKeydown);
      listening = true;
    }
    cancelButton.focus();
  };

  return { allowed, button, post, ask };
})();
