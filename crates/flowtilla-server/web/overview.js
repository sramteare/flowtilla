"use strict";

const BTOverview = (() => {
  const $ = s => BTConsoleKit.$(s);
  const clamp = (v, a, b) => BTConsoleKit.clamp(v, a, b);
  const num = v => BTConsoleKit.num(v);
  const fmt = v => BTConsoleKit.fmt(v);
  const esc = s => BTConsoleKit.esc(s);
  const html = (el, markup) => BTConsoleKit.html(el, markup);
  const kt = v => BTConsoleKit.kt(v);
  const t = (k, p) => BTI18N.t(k, p);

  let lastM = null;
  let currentTags = new Map();
  let blocks = Object.create(null);
  let cardsData = null;
  let events = null;
  let timer = null;
  let running = false;
  let pinned = null;
  let pinBound = false;

  function tags(models) {
    const list = Array.isArray(models) ? models : [];
    const used = new Set();
    const map = new Map();
    list.forEach((model, idx) => {
      const id = model && model.id != null ? String(model.id) : "";
      let letter = null;
      const letters = id.match(/[a-z]/gi) || [];
      for (const ch of letters) {
        const candidate = ch.toUpperCase();
        if (!used.has(candidate)) {
          letter = candidate;
          break;
        }
      }
      if (letter === null) {
        for (let d = 0; d < 10; d += 1) {
          const candidate = String(d);
          if (!used.has(candidate)) {
            letter = candidate;
            break;
          }
        }
      }
      if (letter !== null) used.add(letter);
      map.set(id, { letter, idx });
    });
    currentTags = map;
    return map;
  }

  function chip(id) {
    const value = id == null ? "" : String(id);
    const entry = currentTags.get(value);
    if (entry && entry.letter !== null) {
      return `<b class="tg tg${entry.idx % 4}">${esc(entry.letter)}</b>`;
    }
    const cut = value.length > 12 ? `${value.slice(0, 12)}~` : value;
    return esc(cut);
  }

  function array(value) {
    return Array.isArray(value) ? value : [];
  }

  function object(value) {
    return value && typeof value === "object" ? value : {};
  }

  function label(key, params) {
    return esc(t(key, params));
  }

  function modelRows(M) {
    const models = array(M && M.models).filter(model => model && model.id != null);
    const slots = array(M && M.slots);
    const tagged = slots.some(slot => slot && typeof slot.resident === "string");
    const loadedIds = array(M && M.loaded_models).map(String);
    const soleLoaded = loadedIds.length === 1 ? loadedIds[0] : (models.filter(m => m.status && m.status.value === "loaded").length === 1 ? String(models.find(m => m.status && m.status.value === "loaded").id) : null);
    const entries = models.map((model, index) => {
      const id = String(model.id);
      const own = tagged ? slots.filter(slot => slot && slot.resident === id) : (id === soleLoaded ? slots.filter(Boolean) : []);
      let lowest = Infinity;
      for (const slot of own) {
        if (!Array.isArray(slot.cards)) continue;
        for (const card of slot.cards) {
          if (num(card) && card < lowest) lowest = card;
        }
      }
      return { model, id, index, slots: own, loaded: own.length > 0, lowest };
    });
    const loaded = entries.filter(entry => entry.loaded).sort((a, b) => {
      if (a.lowest !== b.lowest) return a.lowest - b.lowest;
      return a.index - b.index;
    });
    return loaded.concat(entries.filter(entry => !entry.loaded));
  }

  function isExpertRow(entry) {
    const block = blocks[entry.id];
    const engine = block && block.engine;
    return !!(entry.loaded && engine && num(engine.expert_total) && engine.expert_total > 0);
  }

  function expertsSource(M) {
    const candidates = modelRows(M).filter(isExpertRow);
    if (pinned !== null && !candidates.some(entry => entry.id === pinned)) pinned = null;
    if (candidates.length === 0) return null;
    // a single loaded model: the state frame's own map (once a second) is fresher than the 2 s block
    if (pinned === null && modelRows(M).filter(entry => entry.loaded).length <= 1) return null;
    const busy = entry => entry.slots.filter(slot => slot.is_processing).length;
    const newest = entry => {
      const block = blocks[entry.id];
      const requests = block && Array.isArray(block.requests) ? block.requests : [];
      const first = requests[0];
      return first && num(first.time) ? first.time : 0;
    };
    let selected;
    if (pinned !== null) {
      selected = candidates.find(entry => entry.id === pinned);
    } else {
      selected = candidates[0];
      for (const candidate of candidates.slice(1)) {
        const candidateBusy = busy(candidate);
        const selectedBusy = busy(selected);
        if (candidateBusy > selectedBusy || (candidateBusy === selectedBusy && newest(candidate) > newest(selected))) {
          selected = candidate;
        }
      }
    }
    const block = blocks[selected.id];
    return { id: selected.id, engine: block.engine, experts_map: block.experts_map ?? null, requests: Array.isArray(block.requests) ? block.requests : [] };
  }

  function rowState(entry, M) {
    const swap = M && M.swap && typeof M.swap === "object" ? M.swap : null;
    const phase = swap && typeof swap.phase === "string" ? swap.phase : "";
    const status = entry.model.status && typeof entry.model.status === "object" ? entry.model.status : {};
    if (swap && swap.to === entry.id && phase.startsWith("load")) return "loading";
    if (swap && swap.from === entry.id && phase.startsWith("unload")) return "unloading";
    if (status.value === "failed") return "failed";
    if (!entry.loaded) return status.value === "loading" ? "loading" : "unloaded";
    if (entry.model.asleep) return "asleep";
    if (entry.slots.some(slot => slot.state === "prefill")) return "prefill";
    if (entry.slots.some(slot => slot.is_processing)) return "decode";
    return "idle";
  }

  function modeText(entry) {
    if (!entry.loaded) return "-";
    const first = entry.slots[0];
    if (!first) return "-";
    const gpu = first.gpu_mode == null ? "-" : esc(first.gpu_mode);
    const cards = Array.isArray(first.cards) ? first.cards.map(card => esc(card)).join(",") : "";
    return cards ? `${gpu} ${cards}` : gpu;
  }

  function totalsFor(id) {
    const block = blocks[id];
    return block && typeof block === "object" && block.totals && typeof block.totals === "object" ? block.totals : null;
  }

  function averagePrefill(totals) {
    if (!totals || !num(totals.prompt) || !num(totals.prompt_ms)) return null;
    const divisor = totals.prompt_ms / 1000;
    if (!(divisor > 0)) return null;
    const reused = num(totals.reused) ? totals.reused : 0;
    return (totals.prompt - reused) / divisor;
  }

  function averageGen(totals) {
    if (!totals || !num(totals.written) || !num(totals.decode_ms)) return null;
    const divisor = totals.decode_ms / 1000;
    if (!(divisor > 0)) return null;
    return totals.written / divisor;
  }

  function rateText(value) {
    return num(value) ? `${kt(Math.round(value))}/s` : "-";
  }

  function rateCell(value, average) {
    if (!num(value)) return "-";
    const text = `${kt(Math.round(value))}/s`;
    return average ? `<span class="avg" title="${label("ov.avgTitle")}">${esc(text)}</span>` : esc(text);
  }

  function modelRates(entry, M) {
    if (!entry.loaded) return { prefill: "-", gen: "-" };   // as llm-stats: a not-loaded model dashes its figures
    const busy = entry.slots.some(slot => slot.is_processing);
    let prefill = null;
    let gen = null;
    let average = false;
    if (busy) {
      const live = M && M.live && typeof M.live === "object" ? M.live : null;
      let source = null;
      if (live) {
        if (Array.isArray(live.models)) {
          source = live.models.find(item => item && item.model === entry.id) || null;
        } else {
          source = live;
        }
      }
      prefill = source && num(source.prefill_tok_s_mean) ? source.prefill_tok_s_mean : null;
      gen = source && num(source.tok_s) ? source.tok_s : null;
    } else {
      const totals = totalsFor(entry.id);
      prefill = averagePrefill(totals);
      gen = averageGen(totals);
      average = true;
    }
    return {
      prefill: rateCell(prefill, average),
      gen: rateCell(gen, average)
    };
  }

  function modelCache(entry) {
    if (!entry.loaded) return "-";
    const totals = totalsFor(entry.id);
    if (!totals || !num(totals.prompt) || !(totals.prompt > 0)) return "-";
    const reused = num(totals.reused) ? totals.reused : 0;
    return `${Math.round(reused / totals.prompt * 100)}%`;
  }

  function modelRequests(entry) {
    const totals = totalsFor(entry.id);
    return totals && num(totals.requests) ? esc(fmt(totals.requests)) : "-";
  }

  function drawHead(M) {
    const el = $("#ov-head");
    if (!el) return;
    const total = object(M && M.total);
    const startup = M && M.startup && typeof M.startup === "object" ? M.startup : null;
    const busy = num(total.busy) ? total.busy : 0;
    const slots = num(total.slots) ? total.slots : 0;
    const queued = num(total.queued) ? total.queued : 0;
    const decode = num(total.decode_tok_s) ? total.decode_tok_s : 0;
    const prefill = num(total.prefill_tok_s) ? total.prefill_tok_s : 0;
    // the grand totals over every loaded model on every card (design note 2.1), 0 when idle
    const rate = value => (value <= 0 ? "0" : value >= 1000 ? kt(Math.round(value)) : value.toFixed(1));
    let markup = `<div class="tot"><span class="k">${label("static.main.decode")}</span><b data-t="decode">${rate(decode)}</b><small>tok/s</small></div>`
      + `<div class="tot"><span class="k">${label("static.main.prefill")}</span><b data-t="prefill">${rate(prefill)}</b><small>tok/s</small></div>`
      + `<div class="facts"><span>${label("ov.busy")} <b data-t="busy">${busy}/${slots}</b></span><span>${label("ov.queue")} <b data-t="queue">${queued}</b></span>`;
    if (startup) {
      const checked = num(startup.checked) ? startup.checked : 0;
      const readyTotal = num(startup.total) ? startup.total : 0;
      const failed = Array.isArray(startup.failed) ? startup.failed.length : 0;
      markup += `<span>${label("ov.ready")} <b data-t="ready">${checked}/${readyTotal}</b>${failed ? ` (${label("ov.failed", { n: failed })})` : ""}</span>`;
    }
    markup += `</div>`;
    html(el, markup);
  }

  function drawTable(M) {
    const el = $("#ov-table");
    if (!el) return;
    const heads = ["", "ov.model", "ov.state", "ov.mode", "ov.busyCol", "ov.prefill", "ov.gen", "ov.cache", "ov.reqs"];
    let markup = `<table class="ovt"><tr>${heads.map((key, index) => `<th>${index === 0 ? "" : label(key)}</th>`).join("")}</tr>`;
    for (const entry of modelRows(M)) {
      const state = rowState(entry, M);
      const rates = modelRates(entry, M);
      const busyCount = entry.slots.filter(slot => slot.is_processing).length;
      const busy = entry.loaded ? `${busyCount}/${entry.slots.length}` : "-";
      markup += `<tr class="ovr st-${state}${entry.id === pinned ? " pinned" : ""}">${isExpertRow(entry) ? `<td><span class="pin" role="button" tabindex="0" data-pin="${esc(entry.id)}" title="${label("ov.pinTitle")}">${chip(entry.id)}</span></td>` : `<td>${chip(entry.id)}</td>`}<td>${esc(entry.id)}</td><td><i class="dot"></i>${label(`ov.st.${state}`)}</td><td>${modeText(entry)}</td><td class="n">${busy}</td><td class="n">${rates.prefill}</td><td class="n">${rates.gen}</td><td class="n">${modelCache(entry)}</td><td class="n">${modelRequests(entry)}</td></tr>`;
    }
    const total = object(M && M.total);
    const busy = `${num(total.busy) ? total.busy : 0}/${num(total.slots) ? total.slots : 0}`;
    markup += `<tr class="ovtot"><td></td><td>${label("ov.total")}</td><td></td><td></td><td class="n">${busy}</td><td class="n">${rateText(total.prefill_tok_s)}</td><td class="n">${rateText(total.decode_tok_s)}</td><td></td><td></td></tr></table>`;
    const active = document.activeElement;
    const focusPin = active && el.contains(active) && active.hasAttribute("data-pin") ? active.getAttribute("data-pin") : null;
    html(el, markup);
    if (focusPin !== null) {
      for (const node of el.querySelectorAll("[data-pin]")) {
        if (node.getAttribute("data-pin") === focusPin) { node.focus(); break; }
      }
    }
    if (!pinBound) {
      pinBound = true;
      const onPin = event => {
        const target = event.target.closest("[data-pin]");
        if (!target) return;
        if (event.type === "keydown") {
          if (event.key !== "Enter" && event.key !== " ") return;
          event.preventDefault();
        }
        const id = target.getAttribute("data-pin");
        pinned = pinned === id ? null : id;
        draw(lastM);
      };
      el.addEventListener("click", onPin);
      el.addEventListener("keydown", onPin);
    }
  }

  function hardwareFor(M, card) {
    const hardware = M && M.hardware && typeof M.hardware === "object" ? M.hardware : null;
    const gpus = hardware ? array(hardware.gpus) : [];
    return gpus.find(gpu => gpu && gpu.index === card) || null;
  }

  // ported from llm-stats' _swap_file_ops
  function swapOps(list) {
    const ops = [];
    const open = new Map();
    let prevOp = null;
    let newestAt = -Infinity;
    for (const event of array(list)) {
      if (!event || typeof event !== "object") continue;
      if (event.event !== "start" && event.event !== "end") continue;
      if (num(event.op)) {
        if (prevOp !== null && event.op < prevOp) open.clear();
        prevOp = event.op;
      }
      const at = Date.parse(event.timestamp) / 1000;
      if (!num(at)) continue;
      newestAt = Math.max(newestAt, at);
      if (typeof event.kind !== "string" || typeof event.model !== "string") continue;
      const key = `${event.op}|${event.kind}|${event.model}|${event.replica}`;
      const forModel = typeof event.for_model === "string" && event.for_model !== "" && event.for_model !== "-" ? event.for_model : null;
      const duration = num(event.duration_s) ? event.duration_s : null;
      let cards = null;
      if (typeof event.cards === "string" && event.cards.trim() !== "") {
        const parts = event.cards.split(",").map(part => part.trim());
        const parsed = parts.map(part => Number(part));
        if (parts.every(part => /^[+-]?\d+$/.test(part)) && parsed.every(part => Number.isInteger(part))) cards = parsed;
      }
      if (event.event === "start") {
        if (cards === null) continue;
        const item = { at, kind: event.kind, model: event.model, cards, for: forModel, duration_s: null, result: null, running: true };
        if (!open.has(key)) open.set(key, []);
        open.get(key).push(item);
        continue;
      }
      const waiting = open.get(key);
      if (waiting && waiting.length) {
        const item = waiting.pop();
        item.duration_s = duration;
        item.result = event.result;
        item.running = false;
        ops.push(item);
      } else {
        if (cards === null) continue;
        ops.push({ at, kind: event.kind, model: event.model, cards, for: forModel, duration_s: duration, result: event.result, running: false });
      }
    }
    let latest = null;
    for (const starts of open.values()) {
      for (const item of starts) {
        if (latest === null || item.at > latest.at) latest = item;
      }
    }
    if (latest !== null && newestAt - latest.at <= 3600 && ops.every(op => latest.at >= op.at)) ops.push(latest);
    return ops.sort((a, b) => b.at - a.at);
  }

  // ported from llm-stats' swap_replace_of
  function replaceOf(ops) {
    if (!Array.isArray(ops) || ops.length === 0) return null;
    const current = ops[0];
    if (!current || current.kind !== "load" || current.result !== "ok" || !Array.isArray(current.cards) || current.cards.length === 0) return null;
    const model = current.model;
    const sameCards = (a, b) => Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((card, index) => card === b[index]);
    for (const prev of ops.slice(1, 6)) {
      if (!prev || prev.model !== model) continue;
      if (prev.kind === "load") return null;
      if (prev.kind === "unload" && sameCards(prev.cards, current.cards)) return null;
      if (prev.kind === "unload" && prev.result === "ok" && !sameCards(prev.cards, current.cards) && num(prev.duration_s) && num(current.duration_s)) { const gap = current.at - (prev.at + prev.duration_s); if (gap >= 0 && gap <= 120) return prev; }
    }
    return null;
  }

  function swapHistoryText() {
    const ops = swapOps(events || []);
    if (ops.length === 0) return "";
    const op = ops[0];
    const date = new Date(op.at * 1000);
    const hhmm = `${String(date.getHours()).padStart(2, "0")}:${String(date.getMinutes()).padStart(2, "0")}`;
    const cardstr = op.cards.join(",");
    let text = `${esc(hhmm)} ${chip(op.model)}`;
    if (op.running) {
      const now = Date.now() / 1000;
      if (op.kind === "unload") {
        text += ` ${esc(t("ov.st.unloading"))} ${esc(cardstr)}`;
      } else {
        text += ` ${esc(t("ov.st.loading"))} →${esc(cardstr)}`;
      }
      text += ` ${(now - op.at).toFixed(1)}s ${esc(t("ov.soFar"))}`;
      return text;
    }
    const previous = replaceOf(ops);
    if (previous !== null) {
      text += ` ${esc(previous.cards.join(","))}→${esc(cardstr)}`;
      if (previous.for) text += ` ${esc(t("ov.for"))} ${chip(previous.for)}`;
      text += ` ${(previous.duration_s + op.duration_s).toFixed(1)}s`;
      return text;
    }
    text += ` ${esc(op.kind)}`;
    if (op.kind === "unload") {
      text += ` ${esc(cardstr)}`;
    } else {
      text += ` →${esc(cardstr)}`;
    }
    if (op.for) text += ` ${esc(t("ov.for"))} ${chip(op.for)}`;
    if (num(op.duration_s)) text += ` ${op.duration_s.toFixed(1)}s`;
    if (op.result !== "ok") text += ` ${esc(t("ov.opFailed"))}`;
    return text;
  }

  function swapNowText(swap) {
    const hasFrom = typeof swap.from === "string" && swap.from.length > 0;
    const values = {
      from: hasFrom ? chip(swap.from) : "",
      to: chip(swap.to),
      phase: swap.phase == null ? "" : swap.phase,
      secs: (num(swap.elapsed_s) ? swap.elapsed_s : 0).toFixed(1)
    };
    const marks = {
      from: "__OV_SWAP_FROM__",
      to: "__OV_SWAP_TO__",
      phase: "__OV_SWAP_PHASE__",
      secs: "__OV_SWAP_SECS__"
    };
    let text = esc(t("ov.swapNow", marks));
    for (const key of Object.keys(values)) {
      text = text.split(marks[key]).join(key === "from" || key === "to" ? values[key] : esc(values[key]));
    }
    if (swap.waiting > 0) text += esc(t("ov.waiting", { n: swap.waiting }));
    return text;
  }

  function drawLines(M) {
    const el = $("#ov-lines");
    if (!el) return;
    const fetchedCards = cardsData && Array.isArray(cardsData.cards) ? cardsData.cards : null;
    const hardware = M && M.hardware && typeof M.hardware === "object" ? M.hardware : null;
    const entries = fetchedCards ? fetchedCards : hardware ? array(hardware.gpus).map(gpu => ({ card: gpu && gpu.index, residents: [] })) : [];
    let markup = "";
    for (const item of entries) {
      if (!item) continue;
      const card = item.card;
      const gpu = hardwareFor(M, card);
      const util = gpu && num(gpu.util) ? `${gpu.util}%` : "-";
      let memory = "-";
      if (gpu && num(gpu.mem_used) && num(gpu.mem_total)) {
        memory = `${Math.round(gpu.mem_used / 2 ** 30)}/${Math.round(gpu.mem_total / 2 ** 30)}G`;
      }
      const residents = array(item.residents).map(id => chip(id)).join(" ");
      markup += `<span class="gpu">GPU${esc(card)} <b>${util}</b> ${memory}${residents ? ` ${residents}` : ""}</span>`;
    }
    const swap = M && M.swap && typeof M.swap === "object" ? M.swap : null;
    let swapText;
    if (swap) {
      swapText = swapNowText(swap);
    } else {
      const history = swapHistoryText();
      swapText = history || label("ov.swapNone");
    }
    markup += `<span class="swap">${swapText}</span>`;
    html(el, markup);
  }

  function slotCache(slot) {
    if (!num(slot.reused) || !num(slot.prompt_tokens) || !(slot.prompt_tokens > 0)) return "-";
    return `${Math.round(slot.reused / slot.prompt_tokens * 100)}%`;
  }

  function drawSlots(M) {
    const el = $("#ov-slots");
    if (!el) return;
    let markup = "";
    for (const entry of modelRows(M)) {
      if (!entry.loaded) continue;
      const active = entry.slots.filter(slot => slot.is_processing);
      const idle = entry.slots.filter(slot => !slot.is_processing);
      for (const slot of active) {
        const state = slot.state === "prefill" ? label("ov.st.prefill") : label("ov.st.decode");
        const ctx = num(slot.ctx_used) ? kt(slot.ctx_used) : "-";
        const nctx = num(slot.n_ctx) ? kt(slot.n_ctx) : "-";
        const prompt = num(slot.prompt_tokens) ? kt(slot.prompt_tokens) : "-";
        const generated = num(slot.generated) ? esc(fmt(slot.generated)) : "-";
        const pct = num(slot.ctx_used) && num(slot.n_ctx) && slot.n_ctx > 0 ? clamp(slot.ctx_used / slot.n_ctx * 100, 0, 100).toFixed(1) : "0.0";
        const parts = [
          chip(entry.id),
          `s${esc(slot.id)}`,
          `<i class="dot"></i>${state}`,
          `${ctx}/${nctx}`,
          `<span class="bar"><i style="width:${pct}%"></i></span>`,
          `${prompt} ${label("ov.in")}`,
          slotCache(slot)
        ];
        if (num(slot.ttft_s)) parts.push(`${label("ov.ttft")} ${slot.ttft_s.toFixed(2)}s`);
        parts.push(`${generated} ${label("ov.out")}`);
        if (num(slot.tok_s)) parts.push(`${slot.tok_s.toFixed(1)} tok/s`);
        markup += `<div class="sl">${parts.map(part => `<span>${part}</span>`).join("")}</div>`;
      }
      if (idle.length) {
        const idleSlots = idle.map(slot => `s${slot.id == null ? "" : slot.id}`).join(" ");
        markup += `<div class="sl idle">${chip(entry.id)} ${label("ov.idleSlots", { slots: idleSlots })}</div>`;
      }
    }
    html(el, markup);
  }

  function draw(M) {
    lastM = M && typeof M === "object" ? M : {};
    tags(lastM.models);
    drawHead(lastM);
    drawTable(lastM);
    drawLines(lastM);
    drawSlots(lastM);
  }

  async function fetchJSON(url) {
    try {
      const key = BTLock.key();
      const options = key ? { headers: { Authorization: `Bearer ${key}` } } : {};
      const response = await fetch(url, options);
      if (!response || response.ok === false) return null;
      return await response.json();
    } catch (_) {
      return null;
    }
  }

  let inflight = false;

  function refresh() {
    if (inflight) return;
    inflight = true;
    const M = lastM || {};
    const ids = array(M.models).map(model => model && model.id != null ? String(model.id) : null).filter(id => id !== null);
    for (const id of Object.keys(blocks)) {
      if (!ids.includes(id)) delete blocks[id];
    }
    const jobs = ids.map(id => fetchJSON(`metrics?model=${encodeURIComponent(id)}`).then(data => {
      if (data !== null && data !== undefined) blocks[id] = data;
    }));
    jobs.push(fetchJSON("v1/cards").then(data => {
      if (data && Array.isArray(data.cards)) cardsData = data;
    }));
    jobs.push(fetchJSON("api/events?limit=50").then(data => {
      if (data && data.enabled === true && Array.isArray(data.events)) events = data.events;
    }));
    return Promise.all(jobs).then(() => {
      if (running) draw(lastM);
    }).catch(() => {}).finally(() => {
      inflight = false;
    });
  }

  function start() {
    if (running) return;
    running = true;
    timer = setInterval(refresh, 2000);
    refresh();
  }

  function stop() {
    if (timer !== null) clearInterval(timer);
    timer = null;
    running = false;
  }

  return { draw, start, stop, tags, chip, swapOps, replaceOf, expertsSource };
})();
