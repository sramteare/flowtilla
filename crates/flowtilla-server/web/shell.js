"use strict";
/* The shell: one page, several views (Console, Requests, Timeline, Cards, Engines). "/" is the Console and "/api-monitor" is Requests; the server sends this page for both, and a click on
   the top bar's nav (history.pushState) or Back/Forward (popstate) switches the view without a reload, so the top bar, the chat drawer
   (a reply mid-stream included), Share, Bench and the lock screen are made once and keep their state.
   A view (app.js, monitor.js) registers as BTViews[name] = { start, stop, state?, unlocked? }. start() runs when it is shown and stop()
   when it is hidden: its polling, streams, timers and key handlers live between the two. The one state stream belongs to the shell;
   it hands each state to the view on screen. */
const BTShell = (function () {
  const VIEWS = { console: { path: "./", title: () => "Flowtilla" }, requests: { path: "api-monitor", title: () => BTI18N.t("static.monitor.basaltRequests") }, timeline: { path: "timeline", title: () => BTI18N.t("tl.title") }, cards: { path: "cards", title: () => BTI18N.t("cards.title") }, engines: { path: "engines", title: () => BTI18N.t("eng.title") } };
  const parts = name => [document.getElementById("view-" + name), document.getElementById("foot-" + name)];
  let current = null, connect = null;

  // the view a URL path names: "/api-monitor", "/timeline", "/cards" or "/engines" with or without a trailing slash, anything else is the Console
  function viewOf(pathname) { return /(^|\/)api-monitor\/?$/.test(pathname) ? "requests" : /(^|\/)timeline\/?$/.test(pathname) ? "timeline" : /(^|\/)cards\/?$/.test(pathname) ? "cards" : /(^|\/)engines\/?$/.test(pathname) ? "engines" : "console"; }

  function show(name, focus) {
    if (name === current) return;
    const was = current && BTViews[current];
    if (was) was.stop();
    for (const other of Object.keys(VIEWS)) if (other !== name) parts(other).forEach(el => { el.hidden = true; });
    current = name;
    parts(name).forEach(el => { el.hidden = false; });     // shown first: a view measures itself in start()
    document.title = VIEWS[name].title();
    BTBar.setPage(name);
    BTViews[name].start();
    if (focus) parts(name)[0].focus({ preventScroll: true });
  }

  // a plain left click on a nav link switches in place; a modified click or a middle click opens a tab as it always did
  function onClick(e) {
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    const a = e.target.closest && e.target.closest("a[data-view]");
    if (!a || (a.target && a.target !== "_self")) return;
    e.preventDefault();
    go(a.dataset.view, a.href);
  }
  function go(name, href) {
    if (name !== current || href !== location.href) history.pushState(null, "", href);
    show(name, true);
  }

  // the page keys (design note section 3): g then o, c, t, e or r switches page in place; a key typed in a field, a dialog or the chat is left alone
  const GO = { o: "console", c: "cards", t: "timeline", e: "engines", r: "requests" };
  let gAt = 0;
  function onPageKey(e) {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.target && e.target.closest && e.target.closest("input, textarea, select, [contenteditable], #chat, dialog, [role=\"dialog\"], .scrim")) { gAt = 0; return; }
    if (document.body.classList.contains("locked") || document.querySelector(".dlg-back:not([hidden]), .scrim, #chat.open, .top .pp")) { gAt = 0; return; }   // an open dialog, card, drawer or menu owns the keys
    const now = Date.now();
    if (gAt && now - gAt < 1500) {
      gAt = 0;
      const name = GO[e.key];
      if (!name) return;
      e.preventDefault();
      e.stopImmediatePropagation();
      go(name, new URL(VIEWS[name].path, document.baseURI).href);
      return;
    }
    if (e.key === "g" && !e.shiftKey) {
      gAt = now;
      e.preventDefault();
      e.stopImmediatePropagation();
    }
  }

  // a language switch: the page title is the shell's; each view and the bar redraw themselves from their own subscriptions
  BTI18N.onChange(() => { if (current) document.title = VIEWS[current].title(); });

  function init() {
    BTBar.init(document.getElementById("top"), viewOf(location.pathname));
    BTLock.init(() => { connect(); if (BTViews[current].unlocked) BTViews[current].unlocked(); });
    connect = BTBar.follow(data => {
      const v = BTViews[current];
      if (v && v.state) v.state(data);
      if (typeof BTChat !== "undefined" && BTChat) BTChat.sync();     // the drawer names the model it sends to
    });
    document.addEventListener("click", onClick);
    window.addEventListener("keydown", onPageKey, true);   // capture: before a view's own keys (the Requests list takes c)
    window.addEventListener("popstate", () => show(viewOf(location.pathname), true));
    show(viewOf(location.pathname), false);
  }
  return { init, viewOf, show, go, current: () => current };
})();
BTShell.init();
