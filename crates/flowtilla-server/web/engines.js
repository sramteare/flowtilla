"use strict";

(globalThis.BTViews ??= {}).engines = (() => {
  const $ = s => BTConsoleKit.$(s);
  const esc = s => BTConsoleKit.esc(s);
  const html = (el, markup) => BTConsoleKit.html(el, markup);
  const num = v => BTConsoleKit.num(v);
  const t = (k, p) => BTI18N.t(k, p);

  const blocks = Object.create(null);
  let lastM = null, timer = null, inflight = false, signals = [], seenIds = "";

  function modelsNow() {
    const M = lastM || {};
    return Array.isArray(M.models) ? M.models : [];
  }

  function pruneBlocks(models) {
    const ids = new Set();
    for (const m of models) {
      if (m && m.id != null) ids.add(String(m.id));
    }
    for (const id of Object.keys(blocks)) {
      if (!ids.has(id)) delete blocks[id];
    }
  }

  async function request(url, headers) {
    const response = await fetch(url, { method: "GET", headers });
    if (!response || response.ok === false) throw new Error("request failed");
    const body = await response.json();
    if (!body || typeof body !== "object" || Array.isArray(body)) return null;
    return body;
  }

  function fetchAll() {
    if (inflight) return;
    inflight = true;
    let pending;
    try {
      const key = BTLock.key();
      const headers = {};
      if (key) headers.Authorization = `Bearer ${key}`;
      const models = modelsNow();
      pruneBlocks(models);
      const ids = [];
      for (const m of models) {
        if (!m || m.id == null) continue;
        const id = String(m.id);
        if (!ids.includes(id)) ids.push(id);
      }
      const requests = ids.map(id =>
        request(`metrics?model=${encodeURIComponent(id)}`, headers).then(body => {
          if (body && body.engine && typeof body.engine === "object" && !Array.isArray(body.engine)) {
            blocks[id] = body.engine;
          } else {
            delete blocks[id];
          }
        }).catch(() => {
          delete blocks[id];
        })
      );
      requests.push(request("v1/rollback_signals", headers).then(body => {
        if (body && Array.isArray(body.rollback_signals)) {
          signals = body.rollback_signals;
        } else {
          signals = [];
        }
      }).catch(() => {
        signals = [];
      }));
      pending = Promise.allSettled(requests);
    } catch (_) {
      inflight = false;
      draw();
      return;
    }
    Promise.resolve(pending)
      .catch(() => {})
      .finally(() => {
        inflight = false;
        pruneBlocks(modelsNow());
        draw();
      });
  }

  function start() {
    if (timer !== null) return;
    fetchAll();
    timer = setInterval(fetchAll, 5000);
  }

  function stop() {
    if (timer !== null) {
      clearInterval(timer);
      timer = null;
    }
  }

  function state(M) {
    lastM = M;
    const models = M && Array.isArray(M.models) ? M.models : [];
    const ids = models
      .filter(m => m && m.id != null)
      .map(m => String(m.id))
      .sort()
      .join(",");
    if (ids !== seenIds) {
      seenIds = ids;
      fetchAll();
    }
    draw();
  }

  function unlocked() { fetchAll(); }

  function engineCell(e) {
    if (!e) return '<td class="dim">-</td>';
    // the block names no backend: engine_bin, wire_profile and not_understood are written only for Basalt engines
    const word = typeof e.backend === "string" && e.backend ? e.backend
      : (typeof e.engine_bin === "string" || (e.wire_profile && typeof e.wire_profile === "object") || (e.not_understood && typeof e.not_understood === "object")) ? "basalt" : "";
    return word ? `<td>${esc(word)}</td>` : '<td class="dim">-</td>';
  }

  function versionCell(e) {
    const wp = e && e.wire_profile;
    const hasVersion = !!(wp && wp.version);
    const text = wp && wp.version ? wp.version : "-";
    let out = `<td${hasVersion ? "" : ' class="dim"'}>${esc(text)}`;
    if (wp && wp.unverified) out += ` <span class="warn">${esc(t("eng.unverified"))}</span>`;
    if (wp && wp.fallback) out += ` <span class="dim">${esc(t("eng.fallback"))}</span>`;
    return out + "</td>";
  }

  function wireCell(e) {
    const wp = e && e.wire_profile;
    let out = wp && wp.protocol ? esc(wp.protocol) : '<span class="dim">-</span>';
    if (wp && wp.pmatch_turn) out += " · turn";
    if (wp && wp.media_cache) out += " · media cache";
    return out;
  }

  function binaryCell(e) {
    if (!e || typeof e.engine_bin !== "string") return '<span class="dim">-</span>';
    const base = e.engine_bin.split("/").pop();
    let out = `<span title="${esc(e.engine_bin)}">${esc(base)}</span>`;
    if (e.flags_checked === false) out += ` <span class="warn">${esc(t("eng.unchecked"))}</span>`;
    return out;
  }

  function nuCell(e) {
    const nu = e && e.not_understood;
    if (!nu || typeof nu !== "object" || Array.isArray(nu)) return '<td class="dim">-</td>';
    let total = 0;
    const entries = [];
    for (const [key, value] of Object.entries(nu)) {
      if (!num(value)) continue;
      total += value;
      if (value > 0) entries.push(`${key}: ${value}`);
    }
    if (total > 0) {
      return `<td><span class="warn">${total}</span> <span class="dim">(${esc(entries.join(", "))})</span></td>`;
    }
    return "<td>0</td>";
  }

  function rollbackCell(name) {
    const own = (Array.isArray(signals) ? signals : []).filter(s => s && s.model === name);
    if (!own.length) return '<td class="dim">-</td>';
    const content = own.map(s =>
      `<span class="warn" title="${esc(s.detail || "")}">${esc(s.reason)}</span>`
    ).join(", ");
    return `<td>${content}</td>`;
  }

  function draw() {
    const table = $("#en-table"), banner = $("#en-banner");
    if (!table || !banner) return;
    const M = lastM || {};
    const models = Array.isArray(M.models) ? M.models : [];
    BTOverview.tags(models);
    pruneBlocks(models);
    if (!models.length) {
      html(table, `<p class="dim">${esc(t("eng.none"))}</p>`);
      html(banner, "");
      return;
    }
    const keys = ["", "eng.model", "eng.state", "eng.engine", "eng.version", "eng.wire", "eng.binary", "eng.notUnderstood", "eng.rollback", "eng.canary"];
    const head = keys.map(k => `<th>${k ? esc(t(k)) : ""}</th>`).join("");
    const rows = models.map(m => {
      const id = m && m.id != null ? String(m.id) : "";
      const e = blocks[id];
      const status = m && m.status && m.status.value;
      return `<tr><td>${BTOverview.chip(id)}</td><td>${esc(id)}</td><td>${esc(status || "-")}</td>${engineCell(e)}${versionCell(e)}<td class="mono">${wireCell(e)}</td><td class="mono">${binaryCell(e)}</td>${nuCell(e)}${rollbackCell(id)}<td class="dim">-</td></tr>`;
    }).join("");
    html(table, `<table class="ent"><thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table>`);
    const list = Array.isArray(signals) ? signals : [];
    html(banner, list.map(s => {
      if (!s || typeof s !== "object") return "";
      const detail = s.detail ? ` · ${esc(s.detail)}` : "";
      return `<div><b>${esc(t("eng.rollbackNow"))}</b>: ${esc(s.model)} · <span class="warn">${esc(s.reason)}</span>${detail}</div>`;
    }).join(""));
  }

  return { start, stop, state, unlocked };
})();
