"use strict";

(globalThis.BTViews ??= {}).cards = (() => {
  const $ = s => BTConsoleKit.$(s);
  const esc = s => BTConsoleKit.esc(s);
  const html = (el, markup) => BTConsoleKit.html(el, markup);
  const num = v => BTConsoleKit.num(v);
  const t = (k, p) => BTI18N.t(k, p);

  let answer = null, lastM = null, timer = null, inflight = false, bound = false;

  function fetchCards() {
    if (inflight) return;
    inflight = true;
    const key = BTLock.key();
    const headers = {};
    if (key) headers.Authorization = `Bearer ${key}`;
    let request;
    try {
      request = fetch("v1/cards", { method: "GET", headers });
    } catch (_) {
      inflight = false;
      draw();
      return;
    }
    Promise.resolve(request)
      .then(response => {
        if (response && response.ok === false) throw new Error("request failed");
        return response.json();
      })
      .then(data => {
        if (!data || typeof data !== "object" || !Array.isArray(data.cards)) return;
        answer = data;
      })
      .catch(() => {})
      .finally(() => {
        inflight = false;
        draw();
      });
  }

  function start() {
    if (!bound) {
      const view = document.getElementById("view-cards");
      if (view) {
        view.addEventListener("click", event => {
          const el = event.target.closest("[data-ctl]");
          if (!el || el.disabled) return;
          const model = el.dataset.model;
          if (el.dataset.ctl === "unload") {
            const info = residentsOf(lastM || {}).get(model);
            BTControls.ask({ title: t("ctl.titleUnload", { model }), effect: t("ctl.unloadEffect", { model, cards: info && info.cards.length ? info.cards.join(",") : "-", n: info ? info.busy : 0 }), calls: [{ path: "v1/unload", body: { model }, label: model }] });
          } else if (el.dataset.ctl === "load") {
            BTControls.ask({ title: t("ctl.titleLoad", { model }), effect: t("ctl.loadEffect", { model }), calls: [{ path: "v1/load", body: { model }, label: model }] });
          } else if (el.dataset.ctl === "answer") {
            (async () => {
              let ids = [];
              try {
                const key = BTLock.key();
                const headers = {};
                if (key) headers.Authorization = `Bearer ${key}`;
                const response = await fetch("api/monitor", { method: "GET", headers });
                if (response && response.ok === false) throw new Error("request failed");
                const data = await response.json();
                const requests = data && Array.isArray(data.requests) ? data.requests : [];
                ids = requests
                  .filter(r => r && r.model === model && (r.state === "generating" || r.state === "queued") && r.id != null)
                  .map(r => String(r.id));
              } catch (_) {}
              BTControls.ask({ title: t("ctl.titleAnswer", { model }), effect: ids.length ? t("ctl.answerEffect", { n: ids.length, model }) : t("ctl.noRunning", { model }), calls: ids.map(id => ({ path: "v1/answer_now", body: { request_id: id }, label: id })) });
            })();
          } else if (el.dataset.ctl === "vram") {
            const input = document.getElementById("cd-vram");
            if (input && input.validity && input.validity.badInput) {
              BTControls.ask({ title: t("ctl.titleVram"), effect: t("ctl.vramBad"), calls: [] });
              return;
            }
            const raw = input ? input.value : "";
            const v = typeof raw === "string" ? raw.trim() : "";
            const body = { reserve_mib: v === "" ? null : Number(v) };
            BTControls.ask({ title: t("ctl.titleVram"), effect: t("ctl.vramEffect", { v: v === "" ? t("ctl.vramStart") : `${v} MiB` }), calls: [{ path: "v1/vram", body, label: "VRAM" }] });
          } else if (el.dataset.ctl === "cache") {
            BTControls.ask({ title: t("ctl.titleCache"), effect: t("ctl.cacheEffect"), calls: [{ path: "v1/cache/clear", body: {}, label: "cache" }] });
          }
        });
        bound = true;
      }
    }
    if (timer !== null) return;
    fetchCards();
    timer = setInterval(fetchCards, 2000);
  }

  function stop() {
    if (timer !== null) {
      clearInterval(timer);
      timer = null;
    }
  }

  function state(M) {
    lastM = M;
    draw();
  }

  function unlocked() { fetchCards(); }

  const gib = mib => (mib / 1024).toFixed(1);

  function residentsOf(M) {
    const out = new Map();
    const slots = M && Array.isArray(M.slots) ? M.slots : [];
    const cardSources = new Set();
    for (const slot of slots) {
      if (!slot || typeof slot.resident !== "string" || !slot.resident) continue;
      let info = out.get(slot.resident);
      if (!info) {
        info = { cards: [], mode: "", busy: 0, total: 0 };
        out.set(slot.resident, info);
      }
      if (!cardSources.has(slot.resident) && Array.isArray(slot.cards) && slot.cards.every(Number.isInteger)) {
        info.cards = slot.cards.slice();
        cardSources.add(slot.resident);
      }
      if (typeof slot.gpu_mode === "string") info.mode = slot.gpu_mode;
      if (slot.is_processing) info.busy += 1;
      info.total += 1;
    }
    return out;
  }

  function residentLine(name, info, rows, cls, style) {
    const over = rows.some(row => row && Array.isArray(row.over_budget) && row.over_budget.includes(name));
    const usage = rows
      .flatMap(row => row && Array.isArray(row.usage) ? row.usage : [])
      .filter(u => u && u.model === name)
      .reduce((best, u) => {
        if (!best) return u;
        if (num(u.used_mib) && (!num(best.used_mib) || u.used_mib > best.used_mib)) return u;
        return best;
      }, null);
    let use = "";
    if (usage) {
      if (num(usage.used_mib) && num(usage.budget_mib)) {
        use = ` <span class="us">${esc(t("cards.used", { used: gib(usage.used_mib), budget: gib(usage.budget_mib) }))}</span>`;
      } else if (num(usage.used_mib)) {
        use = ` <span class="us">${esc(t("cards.usedOnly", { used: gib(usage.used_mib) }))}</span>`;
      }
    }
    const attr = style ? ` style="${style}"` : "";
    return `<div class="${cls}${over ? " over" : ""}"${attr}>${BTOverview.chip(name)} <span class="nm">${esc(name)}</span>${info && info.mode ? ` <span class="md">${esc(info.mode)}${info.cards.length > 1 ? ` ${esc(info.cards.join(","))}` : ""}</span>` : ""}${info ? ` <span class="slt">${esc(t("cards.slots", { busy: info.busy, total: info.total }))}</span>` : ""}${use}${over ? ` <span class="ob">${esc(t("cards.overBudget"))}</span>` : ""} <span class="ctls">${BTControls.button("unload", { model: name }, t("ctl.unload"))}${info && info.busy > 0 ? " " + BTControls.button("answer", { model: name }, t("ctl.answerNow")) : ""}</span></div>`;
  }

  function draw() {
    const grid = $("#cd-grid"), rest = $("#cd-rest");
    if (!grid || !rest) return;
    const M = lastM || {};
    BTOverview.tags(M.models);
    const rows = answer && Array.isArray(answer.cards) ? answer.cards : [];
    const hw = M.hardware && Array.isArray(M.hardware.gpus) ? M.hardware.gpus : [];
    const st = M.hardware_static && Array.isArray(M.hardware_static.gpus) ? M.hardware_static.gpus : [];
    const res = residentsOf(M);
    const ids = [];
    for (const row of rows) {
      if (row && Number.isInteger(row.card) && !ids.includes(row.card)) ids.push(row.card);
    }
    for (const g of hw) {
      if (g && Number.isInteger(g.index) && !ids.includes(g.index)) ids.push(g.index);
    }
    ids.sort((a, b) => a - b);

    if (!ids.length) {
      html(grid, "");
      html(rest, `<p>${esc(t("cards.none"))}</p>`);
      return;
    }
    grid.style.gridTemplateColumns = `repeat(${ids.length}, minmax(0, 1fr))`;
    let boxes = "", bands = "";
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i];
      const row = rows.find(r => r && r.card === id) || null;
      const g = hw.find(x => x && x.index === id) || null;
      const s = st.find(x => x && x.index === id) || null;
      const name = s && typeof s.name === "string" ? s.name : "";
      const util = g && num(g.util) ? ` <span>${Math.round(g.util)}%</span>` : "";
      const temp = g && num(g.temp) ? ` <span>${Math.round(g.temp)} °C</span>` : "";
      const gen = g && (num(g.pcie_gen_max) ? g.pcie_gen_max : g.pcie_gen);
      const pcie = g && num(gen) && num(g.pcie_width) ? ` <span>Gen${gen} x${g.pcie_width}</span>` : "";
      let box = `<div class="cdb" style="grid-column:${i + 1};grid-row:1">`;
      box += `<div class="cdh"><b>GPU${id}</b><span class="cdn">${esc(name)}</span>${util}${temp}${pcie}</div>`;
      if (g && num(g.mem_used) && num(g.mem_total) && g.mem_total > 0) {
        const free = row && num(row.free_mib) ? ` · ${esc(t("cards.free", { gib: gib(row.free_mib) }))}` : "";
        box += `<div class="vbar"><i style="width:${(Math.min(1, g.mem_used / g.mem_total) * 100).toFixed(1)}%"></i></div>`;
        box += `<div class="vtx">${esc(t("cards.vram"))} ${gib(g.mem_used / 1048576)} / ${gib(g.mem_total / 1048576)} GiB${free}</div>`;
      } else if (row && num(row.free_mib)) {
        box += `<div class="vtx">${esc(t("cards.free", { gib: gib(row.free_mib) }))}</div>`;
      }
      box += `<div class="cdm">${esc(t("cards.reservedBy"))}: ${row && row.reserved_by ? esc(row.reserved_by) : "-"}${row && row.last_error ? ` · <span class="warn">${esc(t("cards.lastError"))}: ${esc(row.last_error)}</span>` : ""}</div>`;
      const names = [], seen = new Set();
      const addName = name => {
        if (typeof name === "string" && name && !seen.has(name)) {
          seen.add(name);
          names.push(name);
        }
      };
      if (row && Array.isArray(row.residents)) {
        for (const name of row.residents) addName(name);
      }
      for (const [name, info] of res) {
        if (info.cards.includes(id)) addName(name);
      }
      for (const name of names) {
        const info = res.get(name);
        if (info && info.cards.length > 1) continue;
        box += residentLine(name, info, [row], "cdr");
      }
      box += "</div>";
      boxes += box;
    }
    for (const [name, info] of res) {
      if (info.cards.length < 2) continue;
      const known = info.cards.filter(id => ids.includes(id));
      if (!known.length) continue;
      const positions = known.map(id => ids.indexOf(id));
      const first = Math.min(...positions), last = Math.max(...positions);
      const knownRows = known.map(id => rows.find(r => r && r.card === id) || null);
      bands += residentLine(name, info, knownRows, "cds", `grid-column:${first + 1} / ${last + 2};grid-row:auto`);
    }
    html(grid, boxes + bands);

    const models = M && Array.isArray(M.models) ? M.models : [];
    const notLoaded = models.filter(m => m && m.id != null && (!m.status || (m.status.value !== "loaded" && m.status.value !== "loading")));
    let out = "";
    if (notLoaded.length) {
      const list = notLoaded.map(m => `${BTOverview.chip(m.id)} ${esc(m.id)} ${BTControls.button("load", { model: String(m.id) }, t("ctl.load"))}`).join("  ");
      out += `<div>${esc(t("cards.notLoaded"))}: ${list}</div>`;
    }
    const places = answer && Array.isArray(answer.places) ? answer.places : [];
    const errors = answer && answer.place_errors && typeof answer.place_errors === "object" && !Array.isArray(answer.place_errors) ? answer.place_errors : null;
    if (places.length || (errors && Object.keys(errors).length)) {
      out += `<h3>${esc(t("cards.waiting"))}</h3>`;
      for (const p of places) {
        if (!p || typeof p !== "object") continue;
        const parts = [esc(p.holder)];
        if (num(p.cards)) parts.push(esc(t("cards.needs", { n: p.cards })));
        if (num(p.waited_s)) parts.push(esc(t("cards.waited", { s: Math.round(p.waited_s) })));
        if (num(p.wait_left_s)) parts.push(esc(t("cards.left", { s: Math.round(p.wait_left_s) })));
        out += `<div>${parts.join(" · ")}</div>`;
      }
      if (errors) {
        for (const [holder, reason] of Object.entries(errors)) {
          out += `<div class="warn">${esc(holder)}: ${esc(reason)}</div>`;
        }
      }
    }
    html(rest, out);
    const ctl = $("#cd-ctl");
    if (ctl) html(ctl, `<label>${esc(t("ctl.vram"))} <input id="cd-vram" type="number" min="0" step="256" inputmode="numeric" placeholder="${esc(t("ctl.vramStart"))}"></label> ${BTControls.button("vram", {}, t("ctl.set"))} ${BTControls.button("cache", {}, t("ctl.cacheClear"))}`);
  }

  return { start, stop, state, unlocked };
})();
