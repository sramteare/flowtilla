"use strict";

(globalThis.BTViews ??= {}).timeline = (() => {
  const $ = s => BTConsoleKit.$(s);
  const esc = s => BTConsoleKit.esc(s);
  const html = (el, markup) => BTConsoleKit.html(el, markup);
  const num = v => BTConsoleKit.num(v);
  const t = (k, p) => BTI18N.t(k, p);

  let events = null, enabled = null, lastM = null, timer = null, inflight = false, fModel = "", fKind = "";
  let filtersBound = false;
  let filterSignature = null;
  let modelTags = new Map();

  function fetchEvents() {
    if (inflight) return;
    inflight = true;
    const key = BTLock.key();
    const headers = {};
    if (key) headers.Authorization = `Bearer ${key}`;
    let request;
    try {
      request = fetch("api/events?limit=500", { method: "GET", headers });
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
      .then(answer => {
        if (!answer || typeof answer !== "object" || !Array.isArray(answer.events)) return;
        enabled = answer.enabled === true;
        events = answer.events;
      })
      .catch(() => {})
      .finally(() => {
        inflight = false;
        draw();
      });
  }

  function start() {
    if (timer !== null) return;
    fetchEvents();
    timer = setInterval(fetchEvents, 5000);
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

  function sourceEvents() {
    return Array.isArray(events) ? events : [];
  }

  function parseCards(value) {
    if (typeof value !== "string") return [];
    const cards = [];
    const parts = value.split(",");
    for (const part of parts) {
      const text = part.trim();
      if (!/^\d+$/.test(text)) return [];
      cards.push(parseInt(text, 10));
    }
    return cards;
  }

  function dataRows() {
    const source = sourceEvents();
    const ops = BTOverview.swapOps(source);
    const notes = [];
    source.forEach(e => {
      if (!e || e.event !== "note") return;
      const at = Date.parse(e.timestamp) / 1000;
      if (!Number.isFinite(at) || typeof e.kind !== "string" || typeof e.model !== "string") return;
      const forModel = e.for_model;
      notes.push({
        at,
        kind: e.kind,
        model: e.model,
        cards: parseCards(e.cards),
        for: typeof forModel === "string" && forModel.length > 0 && forModel !== "-" ? forModel : null,
        message: e.message,
        note: true
      });
    });
    const rows = ops.concat(notes).sort((a, b) => b.at - a.at);
    if (lastM && lastM.swap) {
      rows.unshift({
        now: true,
        from: lastM.swap.from,
        to: lastM.swap.to,
        phase: lastM.swap.phase,
        elapsed_s: lastM.swap.elapsed_s,
        waiting: lastM.swap.waiting
      });
    }
    return { ops, rows };
  }

  function modelIds() {
    const models = lastM && Array.isArray(lastM.models) ? lastM.models : [];
    return models.map(model => {
      const id = model && typeof model === "object" ? model.id : model;
      return id == null ? "" : String(id);
    }).filter(id => id !== "");
  }

  function optionList(values, selected, allKey) {
    return values.map((value, index) => {
      const label = index === 0 ? t(allKey) : value;
      return `<option value="${esc(value)}"${value === selected ? " selected" : ""}>${esc(label)}</option>`;
    }).join("");
  }

  function drawFilters() {
    const box = $("#tl-filters");
    if (!box) return;
    const { rows } = dataRows();
    const models = ["", ...modelIds()];
    if (fModel && lastM && !models.includes(fModel)) fModel = "";
    const kinds = Array.from(new Set(rows.map(row => row.kind).filter(kind => typeof kind === "string"))).sort();
    const kindValues = ["", ...kinds];
    const signature = JSON.stringify([models, kindValues]);
    if (signature !== filterSignature) {
      html(box, `<select id="tl-fmodel">${optionList(models, fModel, "tl.allModels")}</select><select id="tl-fkind">${optionList(kindValues, fKind, "tl.allKinds")}</select>`);
      filterSignature = signature;
    }
    if (!filtersBound) {
      box.addEventListener("change", () => {
        const modelSelect = box.querySelector("#tl-fmodel");
        const kindSelect = box.querySelector("#tl-fkind");
        fModel = modelSelect ? modelSelect.value : "";
        fKind = kindSelect ? kindSelect.value : "";
        draw();
      });
      filtersBound = true;
    }
    const modelSelect = box.querySelector ? box.querySelector("#tl-fmodel") : null;
    const kindSelect = box.querySelector ? box.querySelector("#tl-fkind") : null;
    if (modelSelect) modelSelect.value = fModel;
    if (kindSelect) kindSelect.value = fKind;
  }

  function clock(at) {
    const date = new Date(at * 1000);
    const two = value => String(value).padStart(2, "0");
    return `${two(date.getHours())}:${two(date.getMinutes())}:${two(date.getSeconds())}`;
  }

  function cardsText(cards) {
    if (Array.isArray(cards)) return cards.join(",");
    return cards == null ? "" : String(cards);
  }

  function rowMarkup(row, ops, now) {
    const isNow = row.now === true;
    const isNote = row.note === true;
    const kind = isNow ? "now" : String(row.kind == null ? "" : row.kind);
    const failed = !isNow && !isNote && !row.running && row.result !== "ok";
    const className = `tlr k-${esc(kind)}${failed ? " fail" : ""}${isNote ? " note" : ""}`;
    const time = isNow ? esc(t("tl.now")) : clock(row.at);
    let inner = `<span class="t">${time}</span>`;
    if (isNow) {
      inner += `${BTOverview.chip(row.from)}→${BTOverview.chip(row.to)} ${esc(row.phase)} ${Number(row.elapsed_s).toFixed(1)}s`;
      if (row.waiting > 0) inner += `, ${esc(row.waiting)}`;
    } else {
      inner += BTOverview.chip(row.model);
      if (isNote) {
        inner += `<span class="kd">${esc(row.kind)}</span>`;
        if (Array.isArray(row.cards) && row.cards.length > 0) inner += `<span class="cd">${esc(cardsText(row.cards))}</span>`;
        if (row.for) inner += ` ${esc(t("ov.for"))} ${BTOverview.chip(row.for)}`;
        inner += `<span class="msg">${esc(row.message)}</span>`;
      } else {
        const cards = cardsText(row.cards);
        let replaced = null;
        if (row.kind === "load") {
          const index = ops.indexOf(row);
          if (index >= 0) replaced = BTOverview.replaceOf(ops.slice(index));
        }
        if (replaced) {
          inner += `<span class="kd">${esc(t("tl.replace"))}</span><span class="cd">${esc(cardsText(replaced.cards))}→${esc(cards)}</span>`;
        } else {
          inner += `<span class="kd">${esc(row.kind)}</span>`;
          const arrow = ["unload", "evict", "park", "sleep"].includes(row.kind) ? "" : "→";
          inner += `<span class="cd">${arrow}${esc(cards)}</span>`;
        }
        if (row.for) inner += ` ${esc(t("ov.for"))} ${BTOverview.chip(row.for)}`;
        if (num(row.duration_s)) inner += `<span class="du">${row.duration_s.toFixed(1)}s</span>`;
        if (row.running) {
          inner += `${esc(t(row.kind === "unload" ? "ov.st.unloading" : "ov.st.loading"))} ${(now - row.at).toFixed(1)}s ${esc(t("ov.soFar"))}`;
        }
        if (failed) inner += `<span class="rs">${esc(t("ov.opFailed"))}</span>`;
      }
    }
    return `<div class="${className}">${inner}</div>`;
  }

  function drawList() {
    const note = $("#tl-note");
    const list = $("#tl-list");
    if (!note && !list) return;
    if (enabled === false) {
      if (note) html(note, esc(t("tl.disabled")));
      if (list) html(list, "");
      return;
    }
    const { ops, rows } = dataRows();
    if (rows.length === 0) {
      if (note) html(note, esc(t("tl.none")));
      if (list) html(list, "");
      return;
    }
    if (note) html(note, "");
    const now = Date.now() / 1000;
    const visible = rows.filter(row => {
      if (fModel) {
        const matches = row.model === fModel || row.for === fModel ||
          (row.now && (row.from === fModel || row.to === fModel));
        if (!matches) return false;
      }
      if (fKind && !row.now && row.kind !== fKind) return false;
      return true;
    }).slice(0, 300);
    if (list) html(list, visible.map(row => rowMarkup(row, ops, now)).join(""));
  }

  function drawLanes() {
    const lanes = $("#tl-lanes");
    if (!lanes) return;
    const ops = BTOverview.swapOps(sourceEvents());
    const now = Date.now() / 1000;
    const from = now - 3600;
    const cardSet = new Set();
    ops.forEach(op => {
      if (!op || !Array.isArray(op.cards)) return;
      op.cards.forEach(card => {
        if (Number.isInteger(card)) cardSet.add(card);
      });
    });
    const cards = Array.from(cardSet).sort((a, b) => a - b);
    const open = new Map();
    const segments = [];
    ops.slice().reverse().forEach(op => {
      if (!op || !Array.isArray(op.cards)) return;
      if (op.kind === "load" && op.result === "ok" && !op.running) {
        const duration = num(op.duration_s) ? op.duration_s : 0;
        op.cards.forEach(card => {
          if (!Number.isInteger(card)) return;
          const previous = open.get(card);
          if (previous && previous.model !== op.model) {
            segments.push({ card, model: previous.model, from: previous.from, to: op.at });
          }
          open.set(card, { model: op.model, from: op.at + duration });
        });
      } else if (["unload", "evict", "park"].includes(op.kind)) {
        op.cards.forEach(card => {
          if (!Number.isInteger(card)) return;
          const current = open.get(card);
          if (current && current.model === op.model) {
            segments.push({ card, model: current.model, from: current.from, to: op.at });
            open.delete(card);
          }
        });
      }
    });
    open.forEach((value, card) => {
      segments.push({ card, model: value.model, from: value.from, to: now });
    });
    let markup = "";
    cards.forEach(card => {
      let track = "";
      segments.forEach(segment => {
        if (segment.card !== card) return;
        if (fModel && segment.model !== fModel) return;
        const start = Math.max(from, segment.from);
        const end = Math.min(now, segment.to);
        if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) return;
        const left = ((start - from) / 3600 * 100).toFixed(1);
        const width = ((end - start) / 3600 * 100).toFixed(1);
        const idx = modelTags.get(segment.model)?.idx ?? 0;
        track += `<i class="tg tg${idx % 4}" style="left:${left}%;width:${width}%" title="${esc(segment.model)}"></i>`;
      });
      markup += `<div class="lane"><span class="ln">GPU${card}</span><span class="track">${track}</span></div>`;
    });
    markup += `<div class="lane axis"><span class="ln"></span><span class="track"><span class="w">${esc(t("tl.window"))}</span></span></div>`;
    html(lanes, markup);
  }

  function draw() {
    modelTags = lastM ? BTOverview.tags(lastM.models) : new Map();
    drawFilters();
    drawList();
    drawLanes();
  }

  return { start, stop, state };
})();
