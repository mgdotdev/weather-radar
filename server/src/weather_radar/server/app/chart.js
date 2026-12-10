// The charts of the location page and the graph page: hand-drawn SVG sized to its box, with a readout that follows
// the pointer (or the arrow keys), a span to summarise (drag; on touch, hold then slide; Shift+arrows), a tap in
// the span to zoom to it and a double tap to zoom back out.
//
// Self-contained: everything is inside WRChart, so a page's own names never collide with it.
//   WRChart.setZone(name)                       the IANA zone the times are written in
//   WRChart.draw(host, records, days, spec)     records: [{t (epoch s), <key>: value|null, ...}] in time order;
//                                               days: [{start, end}] to mark and name; spec: see drawChart
//   WRChart.fmt, WRChart.at(formatter, epoch)   the zone's formatters, for a page's own text
(function () {
  "use strict";
  function h(tag, attrs, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") e.className = v; else if (k === "text") e.textContent = v; else e.setAttribute(k, v);
    }
    for (const c of kids.flat()) if (c !== null && c !== undefined) e.append(c);
    return e;
  }
  const fmt = {};
  function setZone(name) {
    let zone = "UTC";
    try { new Intl.DateTimeFormat("en-US", { timeZone: name }); zone = name; } catch (_) {}
    const mk = (o) => new Intl.DateTimeFormat("en-US", { timeZone: zone, ...o });
    fmt.hour = mk({ hour: "numeric" }); fmt.dow = mk({ weekday: "short" }); fmt.dowHour = mk({ weekday: "short", hour: "numeric" });
    fmt.h23 = mk({ hour: "numeric", hourCycle: "h23" }); fmt.clock = mk({ hour: "numeric", minute: "2-digit" });
    fmt.hm23 = mk({ hour: "2-digit", minute: "2-digit", hourCycle: "h23" });
    fmt.dowClock = mk({ weekday: "short", hour: "numeric", minute: "2-digit" }); fmt.date = mk({ month: "short", day: "numeric" });
    return zone;
  }
  setZone(Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC");
  const at = (f, epoch) => f.format(new Date(epoch * 1000));

  // ---- charts: hand-drawn SVG sized to the box, with a hover/keyboard readout ----
  function niceStep(range, ticks) {
    const raw = range / ticks, mag = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / mag;
    return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag;
  }
  const NS = "http://www.w3.org/2000/svg";
  function s(tag, attrs, text) {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
    if (text !== undefined) e.textContent = text;
    return e;
  }
  // A length of time in words: "5 h", "2 d 3 h".
  function lasting(sec) {
    const hrs = Math.max(1, Math.round(sec / 3600));
    return hrs < 48 ? `${hrs} h` : `${Math.floor(hrs / 24)} d${hrs % 24 ? ` ${hrs % 24} h` : ""}`;
  }
  // The wind arrow: a soft circular badge with a solid arrowhead inside, tip up (rotated to where the wind blows).
  const ARROW_SHAPES = [
    ["circle", { r: 8.5, fill: "var(--wind)", "fill-opacity": 0.15, stroke: "var(--wind)", "stroke-opacity": 0.5 }],
    ["path", { d: "M0,-5.5 L3.8,4.5 L0,2.2 L-3.8,4.5 Z", fill: "var(--wind)", "stroke-linejoin": "round" }],
  ];
  // spec: { title, unit, lines: [{ key, label, color, dash }], height (px; default 210, 180 when narrow), clock (the
  // readout names the minute, not the hour), minZoom (s; default 3 h), legendExtra (nodes after the legend),
  // timeTicks (label the times along the axis even when not zoomed in), arrows: true | falsy (wind arrows in a band over the plot), bars: [{ key, label, color }] (stacked in order, on one scale), tip(hour) -> [lines], range({a, b, hours}) -> [lines] for a dragged stretch, summary }
  const TAPS = {};                                     // chart id -> the last tap {at, x} (it outlives a redraw: a zoom rebuilds the chart)
  const ZOOM = {};                                     // chart id -> {a, b}: the stretch it is zoomed to (kept across redraws)
  const MIN_ZOOM = 3 * 3600;                           // the closest a chart zooms in, unless spec.minZoom says
  function drawChart(host, allHours, days, spec) {
    host.replaceChildren();
    const lines = spec.lines.filter((l) => allHours.some((x) => x[l.key] !== null));
    if (!allHours.length || !lines.length) { host.hidden = true; return; }
    host.hidden = false;
    const full0 = allHours[0].t, full1 = allHours[allHours.length - 1].t || full0 + 1;
    let zoom = ZOOM[host.id] || null;                  // a zoom the data no longer holds (a new forecast) is dropped
    if (zoom && (zoom.b <= full0 || zoom.a >= full1 || allHours.filter((x) => x.t >= zoom.a && x.t <= zoom.b).length < 2)) { zoom = null; delete ZOOM[host.id]; }
    const t0 = zoom ? zoom.a : full0, t1 = zoom ? zoom.b : full1;
    const hours = zoom ? allHours.filter((x) => x.t >= t0 && x.t <= t1) : allHours;       // the hours in view
    const near = allHours.filter((x) => x.t >= t0 - 3600 && x.t <= t1 + 3600);            // (and one either side, for what is drawn off the edge)
    const bars = (spec.bars || []).filter((b) => hours.some((x) => x[b.key] > 0));   // (only the ones with something to show)
    const redraw = () => drawChart(host, allHours, days, spec);
    const zoomTo = (a, b, keys) => {                         // at least MIN_ZOOM wide, kept inside the forecast
      const least = spec.minZoom || MIN_ZOOM;
      if (b - a < least) { const m = (a + b) / 2; a = m - least / 2; b = m + least / 2; }
      if (a < full0) { b += full0 - a; a = full0; }
      if (b > full1) { a -= b - full1; b = full1; }
      ZOOM[host.id] = { a: Math.max(a, full0), b }; redraw(); if (keys) refocus();
    };
    const zoomOut = (keys) => { if (ZOOM[host.id]) { delete ZOOM[host.id]; redraw(); if (keys) refocus(); } };
    const refocus = () => { const v = host.querySelector("svg"); if (v) v.focus({ preventScroll: true }); };   // (after a zoom made with the keys, they keep working; a pointer zoom must not draw a focus ring)
    const legend = h("div", { class: "legend" }, ...lines.map((l) => h("span", {}, h("i", { style: `background:${l.color}` }), l.label)),
      ...bars.map((b) => h("span", {}, h("i", { class: "bar", style: `background:${b.color}` }), b.label)), ...(spec.legendExtra || []));
    host.dataset.zoomed = zoom ? "1" : "";
    const tip = h("div", { class: "tip", role: "presentation" });
    const narrow = host.clientWidth < 420;                 // phones: less padding, a shorter plot, no clipping at 320px
    const W = Math.max(host.clientWidth - (narrow ? 16 : 24), 240), H = spec.height || (narrow ? 180 : 210), L = narrow ? 34 : 40, R = 10, T = spec.arrows ? 26 : 8, B = (zoom || (spec.timeTicks && (W - (narrow ? 34 : 40) - 10) * 60 / ((t1 - t0) || 1) * 720 >= 46)) ? 40 : 26,   // (room for a row of times when there will be one)
      pw = W - L - R, ph = H - T - B;
    const svg = s("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", tabindex: "0", "aria-label": spec.summary(hours) });
    const clipId = `clip-${host.id}`;
    const clip = s("clipPath", { id: clipId });
    clip.append(s("rect", { x: L - 1, y: T - 2, width: pw + 2, height: ph + 4 }));
    svg.append(clip);
    const px = (t) => L + ((t - t0) / ((t1 - t0) || 1)) * pw;
    // What each line is DRAWN from: the fine-step curve when the server sent one, else the hourly points (a little
    // beyond the view, clipped at its edge). The readout below still snaps to the hours.
    const trace = {};
    for (const l of lines) {
      const c = spec.curves && spec.curves[l.key];
      trace[l.key] = c && c.length > 1 ? c.filter((p) => p[0] >= t0 - 3600 && p[0] <= t1 + 3600).map((p) => ({ t: p[0], v: p[1] }))
                                       : near.filter((x) => x[l.key] !== null).map((x) => ({ t: x.t, v: x[l.key] }));
    }
    // a line's height at a time, read off its drawn curve (so the readout dot sits ON the line)
    const onLine = (l, t) => {
      const a = trace[l.key]; if (!a.length) return null;
      let i = 0; while (i < a.length - 1 && a[i + 1].t <= t) i++;
      const p = a[i], q = a[Math.min(i + 1, a.length - 1)];
      return q.t > p.t && t > p.t ? p.v + (q.v - p.v) * Math.min(1, (t - p.t) / (q.t - p.t)) : p.v;
    };
    let lo = Infinity, hi = -Infinity;                    // the value range of what is IN VIEW (so a zoom rescales the axis too)
    for (const l of lines) {
      const vs = trace[l.key].filter((p) => p.t >= t0 && p.t <= t1).map((p) => p.v);
      for (const t of [t0, t1]) { const e = onLine(l, t); if (e !== null) vs.push(e); }
      for (const v of vs) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    }
    if (spec.zero) lo = Math.min(lo, 0);
    const step = niceStep((hi - lo) || 1, 4);
    lo = Math.floor(lo / step) * step; hi = Math.ceil(hi / step) * step;
    const X = px, Y = (v) => T + ph - ((v - lo) / ((hi - lo) || 1)) * ph;
    const axis = s("g", { class: "axis" });
    for (let v = lo; v <= hi + step / 2; v += step) {
      axis.append(s("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: "currentColor", "stroke-opacity": 0.12 }));
      axis.append(s("text", { x: L - 6, y: Y(v) + 4, "text-anchor": "end" }, `${Math.round(v * 100) / 100}`));
    }
    // The times along the axis (a row above the day names): when zoomed in, where the days are too wide to say
    // where you are, and always with spec.timeTicks. As many as fit about 46 px apart; none when only one a day would.
    const perMin = pw * 60 / ((t1 - t0) || 1);
    const every = [15, 30, 60, 120, 180, 240, 360, 720, 1440].find((n) => n * perMin >= 46) || 1440;   // (minutes)
    if (zoom || (spec.timeTicks && every < 1440)) {
      // (a 15-minute grid lines up with the local clock in every zone; the marks are the LOCAL times on the step:
      // stepping by the step in UTC and testing the local hour missed them all wherever the offset isn't a multiple)
      for (let t = Math.ceil(t0 / 900) * 900; t <= t1; t += 900) {
        const [hh, mm] = fmt.hm23.format(new Date(t * 1000)).split(":").map(Number);
        if ((hh * 60 + mm) % every) continue;
        axis.append(s("line", { x1: X(t), x2: X(t), y1: T, y2: T + ph + 4, stroke: "currentColor", "stroke-opacity": 0.08 }));
        axis.append(s("text", { x: X(t), y: T + ph + 17, "text-anchor": "middle" }, at(every < 60 ? fmt.clock : fmt.hour, t)));
      }
    }
    // Day boundaries and names. A name needs about 34 px; where the days are narrower than that (a long forecast
    // in a small card), every 2nd, 3rd... day is named instead, at its middle, so the axis is never left unlabelled.
    const dayPx = pw * 86400 / ((t1 - t0) || 1), nth = Math.max(1, Math.ceil(36 / dayPx));
    days.forEach((dd, k) => {
      if (dd.start > t0 && dd.start < t1) axis.append(s("line", { x1: X(dd.start), x2: X(dd.start), y1: T, y2: T + ph, stroke: "currentColor", "stroke-opacity": 0.25, "stroke-dasharray": "2 3" }));
      const name = at(fmt.dow, dd.start + 12 * 3600);
      if (nth === 1) {
        const a = Math.max(dd.start, t0), b = Math.min(dd.end, t1);
        if (b > a && X(b) - X(a) > 34) axis.append(s("text", { x: (X(a) + X(b)) / 2, y: H - 8, "text-anchor": "middle" }, name));
      } else if (k % nth === 0) {
        const mid = dd.start + 12 * 3600, x = X(mid);
        if (mid > t0 && mid < t1 && x >= L + 14 && x <= W - R - 14) axis.append(s("text", { x, y: H - 8, "text-anchor": "middle" }, name));
      }
    });
    svg.append(axis);
    const perHourPx = pw * 3600 / ((t1 - t0) || 1);
    if (spec.arrows) {                                     // the way the wind BLOWS (up is north): the opposite of the bearing it comes from
      const every = Math.max(1, Math.ceil(23 / perHourPx));
      const top = Math.max(1, ...hours.map((x) => x.wind || 0));
      hours.forEach((x, i) => {
        if (i % every || x.from === null || x.from === undefined || x.wind === null) return;
        const bearing = (x.from + 180) % 360, size = 0.625 + 0.35 * Math.min(1, x.wind / top);       // a stronger wind, a bigger arrow
        const g = s("g", { transform: `translate(${X(x.t).toFixed(1)},${T - 13}) rotate(${bearing.toFixed(0)}) scale(${size.toFixed(2)})`, class: "arrow", "data-bearing": bearing.toFixed(0), "pointer-events": "none" });
        for (const [tag, attrs] of ARROW_SHAPES) g.append(s(tag, attrs));
        svg.append(g);
      });
    }
    if (bars.length) {                                     // stacked: each hour's bars sit on top of one another, on one scale
      const total = (x) => bars.reduce((n, b) => n + (x[b.key] > 0.004 ? x[b.key] : 0), 0);
      const peak = Math.max(0.1, ...hours.map(total)), bw = Math.max(1, perHourPx - 0.5);
      const barsG = s("g", { "clip-path": `url(#${clipId})` });
      for (const x of near) {
        let base = T + ph;
        for (const b of bars) {
          if (!(x[b.key] > 0.004)) continue;
          const bh = (x[b.key] / peak) * ph * 0.35;
          barsG.append(s("rect", { x: X(x.t) - bw / 2, y: base - bh, width: bw, height: bh, fill: b.color, opacity: 0.75 }));
          base -= bh;
        }
      }
      svg.append(barsG);
    }
    for (const l of lines) {
      let d = "", lastX = -Infinity;
      const tr = trace[l.key];
      tr.forEach((p, i) => {                       // (at most ~2 points per pixel: a minute series has thousands more)
        const x = X(p.t);
        if (i && i < tr.length - 1 && x - lastX < 0.5) return;
        d += `${i ? "L" : "M"}${x.toFixed(1)},${Y(p.v).toFixed(1)}`; lastX = x;
      });
      svg.append(s("path", { d, fill: "none", stroke: l.color, "stroke-width": 2, "stroke-linejoin": "round", "clip-path": `url(#${clipId})`, ...(l.dash ? { "stroke-dasharray": l.dash } : {}) }));
    }
    const guide = s("line", { y1: T, y2: T + ph, stroke: "currentColor", "stroke-opacity": 0.5, visibility: "hidden" });
    svg.append(guide);
    const dots = lines.map((l) => { const c = s("circle", { r: 4, fill: l.color, stroke: "#fff", "stroke-width": 1.5, visibility: "hidden" }); svg.append(c); return c; });
    let cur = -1;
    const nearest = (t) => { let best = 0; hours.forEach((x, i) => { if (Math.abs(x.t - t) < Math.abs(hours[best].t - t)) best = i; }); return best; };
    function show(i) {
      i = Math.max(0, Math.min(hours.length - 1, i)); cur = i;
      const x = hours[i];
      guide.setAttribute("x1", X(x.t)); guide.setAttribute("x2", X(x.t)); guide.setAttribute("visibility", "visible");
      lines.forEach((l, k) => { const dot = dots[k], v = x[l.key] === null ? null : onLine(l, x.t); if (v === null) { dot.setAttribute("visibility", "hidden"); return; } dot.setAttribute("cx", X(x.t)); dot.setAttribute("cy", Y(v)); dot.setAttribute("visibility", "visible"); });
      tip.replaceChildren(h("b", { text: at(spec.clock ? fmt.dowClock : fmt.dowHour, x.t) }), ...spec.tip(x).map((t) => h("div", { text: t })));
      tip.style.display = "block";
      const left = X(x.t) + 12, w = tip.offsetWidth;
      tip.style.left = `${left + w > W ? Math.max(0, X(x.t) - w - 6) : left}px`; tip.style.top = `${T + 28}px`;
    }
    // A span (drawn by pointer, or Shift+arrows) is shaded and summarised in the box. It stays until a tap outside it,
    // Escape, or leaving the chart with the keyboard. Enter zooms to it; Escape with none zooms back out.
    const selBox = s("rect", { y: T, height: ph, fill: "currentColor", "fill-opacity": 0.1, stroke: "currentColor", "stroke-opacity": 0.35, visibility: "hidden", "pointer-events": "none" });
    svg.append(selBox);
    let sel = null, drag = null, anchor = -1;
    const hide = () => { if (sel) return; guide.setAttribute("visibility", "hidden"); dots.forEach((d2) => d2.setAttribute("visibility", "hidden")); tip.style.display = "none"; cur = -1; };
    const clearSel = () => { sel = null; anchor = -1; selBox.setAttribute("visibility", "hidden"); hide(); };
    function setSel(a, b) {
      if (!spec.range) return;
      if (a > b) [a, b] = [b, a];
      sel = { a, b };
      guide.setAttribute("visibility", "hidden"); dots.forEach((d2) => d2.setAttribute("visibility", "hidden"));
      selBox.setAttribute("x", X(a)); selBox.setAttribute("width", Math.max(1, X(b) - X(a))); selBox.setAttribute("visibility", "visible");
      let inside = hours.filter((x) => x.t >= a - 1e-6 && x.t <= b + 1e-6);
      if (!inside.length) inside = [hours[nearest((a + b) / 2)]];
      const head = b - a < 1800 ? at(fmt.dowClock, a) : `${at(fmt.dowClock, a)} – ${at(fmt.dowClock, b)}`;
      tip.replaceChildren(h("b", { text: head }), h("div", { class: "sub", text: `${lasting(Math.max(b - a, 3600))}, ${inside.length} hourly reading${inside.length === 1 ? "" : "s"}` }),
        ...spec.range({ a, b, hours: inside }).filter(Boolean).map((t) => h("div", { text: t })));
      tip.style.display = "block";
      const w = tip.offsetWidth, right = X(b) + 8;
      tip.style.left = `${right + w > W ? Math.max(0, X(a) - w - 8) : right}px`; tip.style.top = `${T + 28}px`;
    }
    const timeAt = (ev) => { const r = svg.getBoundingClientRect(), x = (ev.clientX - r.left) * (W / (r.width || W)); return t0 + Math.min(1, Math.max(0, (x - L) / pw)) * (t1 - t0); };
    const pick = (ev) => show(nearest(timeAt(ev)));
    // (a drag must not select the page's text or start the browser's own drag; focus is still given, for the keys)
    svg.addEventListener("mousedown", (ev) => { ev.preventDefault(); svg.focus({ preventScroll: true }); });
    svg.addEventListener("dragstart", (ev) => ev.preventDefault());
    // Touch: sliding a finger reads out the times. To make a span, slide to where it should start, LET GO, and
    // within RETAP_MS touch again near there: that touch IS the span, from where the finger was let go to where it
    // is, and it follows the finger as it slides. (After a plain tap the second touch waits until it moves sideways,
    // since two still taps are the double tap that zooms out; a tap-and-slide then spans from the tapped point.)
    // Mouse: a drag makes a span
    // at once. A tap in the span zooms to it AT ONCE; a second tap soon after (a double tap) zooms all the way out,
    // so a double tap inside a span just flashes in and out. A tap outside lets go of the span.
    const MOVE_PX = 10, SPAN_PX = 6, DOUBLE_MS = 320, RETAP_MS = 400, RETAP_PX = 40;
    let lastRelease = null, hideTimer = null;          // (touch: where and when the finger last let go)
    svg.addEventListener("contextmenu", (ev) => ev.preventDefault());                  // (a long press must not open a menu)
    svg.addEventListener("touchmove", (ev) => { if (drag && (drag.on || drag.armed)) ev.preventDefault(); }, { passive: false });   // (nor scroll the page while spanning)
    svg.addEventListener("pointerdown", (ev) => {
      const touch = ev.pointerType !== "mouse";
      clearTimeout(hideTimer);
      const r = lastRelease;
      lastRelease = null;
      try { svg.setPointerCapture(ev.pointerId); } catch (_) {}
      if (touch && spec.range && r && ev.timeStamp - r.at < RETAP_MS && Math.abs(ev.clientX - r.x) < RETAP_PX) {
        // a quick second touch where the finger was let go: a span from there (at once after a slide)
        drag = { x: ev.clientX, t: r.t, on: false, touch, scrub: false, armed: true, after: r.kind };
        if (r.kind === "scrub") { drag.on = true; setSel(r.t, timeAt(ev)); }
        return;
      }
      drag = { x: ev.clientX, t: timeAt(ev), on: false, touch, scrub: false, armed: false };
      if (!sel) pick(ev);
    });
    svg.addEventListener("pointermove", (ev) => {
      if (!drag) { if (!sel) pick(ev); return; }
      const moved = Math.abs(ev.clientX - drag.x);
      if (drag.on) { setSel(drag.t, timeAt(ev)); return; }
      if (drag.touch) {
        if (drag.armed) { if (moved >= SPAN_PX) { drag.on = true; setSel(drag.t, timeAt(ev)); } return; }
        if (moved >= MOVE_PX) drag.scrub = true;
        if (drag.scrub) { if (sel) clearSel(); pick(ev); drag.last = timeAt(ev); }
        return;
      }
      if (moved >= 6 && spec.range) { drag.on = true; setSel(drag.t, timeAt(ev)); } else if (!sel) pick(ev);
    });
    svg.addEventListener("pointerup", (ev) => {
      const was = drag; drag = null;
      if (!was) return;
      if (was.on) { delete TAPS[host.id]; return; }                       // (a span was made)
      if (was.scrub) {                                                    // (a slide: a quick re-tap here makes a span)
        delete TAPS[host.id];
        lastRelease = { at: ev.timeStamp, x: ev.clientX, t: was.last === undefined ? was.t : was.last, kind: "scrub" };
        return;
      }
      if (was.armed && was.after !== "tap") return;                       // (re-tapped after a slide, never moved: nothing)
      if (was.touch && !was.armed) lastRelease = { at: ev.timeStamp, x: ev.clientX, t: was.t, kind: "tap" };
      const last = TAPS[host.id];
      if (last && ev.timeStamp - last.at < DOUBLE_MS && Math.abs(ev.clientX - last.x) < 24) { delete TAPS[host.id]; lastRelease = null; zoomOut(); return; }
      TAPS[host.id] = { at: ev.timeStamp, x: ev.clientX };
      if (sel && was.t >= sel.a && was.t <= sel.b) zoomTo(sel.a, sel.b);
      else if (sel) clearSel();
    });
    svg.addEventListener("pointercancel", () => { drag = null; });
    // A finger let go keeps its readout up a moment (where a re-tap would start a span); a mouse leaving hides it.
    svg.addEventListener("pointerleave", (ev) => {
      if (drag) return;
      if (ev.pointerType === "mouse") hide();
      else { clearTimeout(hideTimer); hideTimer = setTimeout(hide, RETAP_MS + 50); }
    });
    svg.addEventListener("keydown", (ev) => {
      const dir = ev.key === "ArrowRight" ? 1 : ev.key === "ArrowLeft" ? -1 : 0;
      if (dir && ev.shiftKey && spec.range) {                // Shift+arrows: grow a selection from where the reading is
        if (anchor < 0) anchor = cur < 0 ? 0 : cur;
        cur = Math.max(0, Math.min(hours.length - 1, (cur < 0 ? anchor : cur) + dir));
        setSel(hours[anchor].t, hours[cur].t); ev.preventDefault();
      } else if (dir) { const next = cur < 0 ? 0 : cur + dir; clearSel(); show(next); ev.preventDefault(); }
      else if (ev.key === "Enter" && sel) { zoomTo(sel.a, sel.b, true); ev.preventDefault(); }
      else if (ev.key === "Escape") { if (sel || cur >= 0) clearSel(); else zoomOut(true); }      // first the stretch or readout, then the zoom
    });
    svg.addEventListener("blur", clearSel);
    host.append(h("h3", { text: spec.title }), legend, svg, tip);
  }

  window.WRChart = { draw: drawChart, setZone, fmt, at, lasting };
})();
