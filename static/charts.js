/*
 * Copyright (c) 2026 arth-patel
 * Licensed under the MIT License. See the LICENSE file in the project root.
 * This notice must be kept in all copies of this file.
 */
/* Tiny dependency-free chart renderer (canvas 2D) with hover tooltips.
   No third-party library / CDN — everything runs locally and offline. */
(function () {
  const PALETTE = ["#4f7cff", "#23c4a7", "#ff8a3d", "#a78bfa", "#f25f8a",
                   "#36b37e", "#ffc24b", "#6c8cff", "#ff6b6b", "#2dd4bf"];

  function fit(canvas, wantH) {
    const ratio = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || canvas.parentNode.clientWidth || 600;
    // Cache the ORIGINAL logical height once. We overwrite canvas.height below
    // with the hi-DPI buffer size, which would otherwise grow on every redraw.
    if (canvas._logicalH === undefined) {
      canvas._logicalH = parseInt(canvas.getAttribute("height") || "260", 10);
    }
    const h = wantH || canvas._logicalH;
    canvas.style.width = "100%";
    canvas.style.height = h + "px";
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    return { ctx, w, h };
  }

  // ---- shared tooltip ----
  let tipEl = null;
  function tip() {
    if (!tipEl) {
      tipEl = document.createElement("div");
      tipEl.className = "chart-tip";
      tipEl.style.display = "none";
      document.body.appendChild(tipEl);
    }
    return tipEl;
  }
  // Text from the server (names, order ids…) is escaped before it goes into
  // tooltip HTML, so it can never run as markup or script.
  function esc(v) {
    return String(v == null ? "" : v).replace(/[&<>"']/g, (c) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }
  function billLines(bills) {
    if (!bills || !bills.length) return "";
    let html = "";
    bills.slice(0, 8).forEach((b) => {
      html += `<div class="tip-row"><span class="tip-code">${esc(b.code)}</span> · ` +
              `${esc(b.order_id)} · <b>₹${Number(b.amount).toLocaleString()}</b> · ${esc(b.category)}</div>`;
    });
    if (bills.length > 8) html += `<div class="tip-more">…+${bills.length - 8} more</div>`;
    return html;
  }
  function wire(canvas) {
    if (canvas._wired) return;
    canvas._wired = true;
    canvas.addEventListener("mousemove", (ev) => {
      const r = canvas.getBoundingClientRect();
      const x = ev.clientX - r.left, y = ev.clientY - r.top;
      const hit = (canvas._hit || []).find((hh) => hh.test(x, y));
      const t = tip();
      if (hit) {
        t.innerHTML = hit.html;
        t.style.display = "block";
        t.style.left = (ev.clientX + 14) + "px";
        t.style.top = (ev.clientY + 14) + "px";
        canvas.style.cursor = "pointer";
      } else {
        t.style.display = "none";
        canvas.style.cursor = "default";
      }
    });
    canvas.addEventListener("mouseleave", () => { tip().style.display = "none"; });
  }

  function drawBars(canvas, labels, values, opts) {
    opts = opts || {};
    const meta = opts.meta || [];
    const { ctx, w, h } = fit(canvas);
    ctx.clearRect(0, 0, w, h);
    canvas._hit = [];
    wire(canvas);
    if (!values.length) { empty(ctx, w, h); return; }

    const padL = 48, padT = 12, padR = 12;
    const plotW = w - padL - padR;
    const slot = plotW / values.length;
    // Labels: flat under the bar when they fit (one or two lines). When the
    // bars are too close for that (phone, many weeks) the labels are written
    // slanted instead, in full, so they are never cut down to "1…".
    ctx.font = "11px system-ui";
    const flat = labels.every((l) => labelLines(ctx, l, slot - 8).every((t) => !t.endsWith("…")));
    const ANG = Math.PI / 3;                                  // 60° slant
    const longest = Math.max(...labels.map((l) => ctx.measureText(String(l)).width));
    const padB = flat ? 46 : Math.min(110, Math.ceil(longest * Math.sin(ANG)) + 22);
    const every = flat ? 1 : Math.max(1, Math.ceil(15 / slot));   // skip some if bars are very thin
    const plotH = h - padT - padB;
    const max = Math.max(...values, 1);

    ctx.fillStyle = "#8a93a6"; ctx.font = "11px system-ui"; ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
      const yy = padT + plotH - (plotH * i / 4);
      ctx.strokeStyle = "#eceef3"; ctx.beginPath();
      ctx.moveTo(padL, yy); ctx.lineTo(w - padR, yy); ctx.stroke();
      ctx.fillText(Math.round(max * i / 4).toLocaleString(), padL - 6, yy + 3);
    }

    const bw = Math.min(90, slot * 0.6);
    ctx.textAlign = "center";
    values.forEach((v, i) => {
      const colX = padL + slot * i;
      const x = colX + (slot - bw) / 2;
      const bh = (v / max) * plotH;
      const yTop = padT + plotH - bh;
      ctx.fillStyle = opts.color || PALETTE[0];
      roundRect(ctx, x, yTop, bw, bh, 5); ctx.fill();
      ctx.fillStyle = "#5b6475";
      if (flat) {
        labelLines(ctx, labels[i], slot - 8).forEach((line, li) => {
          ctx.fillText(line, colX + slot / 2, h - padB + 16 + li * 14);
        });
      } else if (i % every === 0) {
        ctx.save();
        ctx.translate(colX + slot / 2 + 3, h - padB + 10);
        ctx.rotate(-ANG);
        ctx.textAlign = "right";
        ctx.fillText(fitText(ctx, labels[i], (padB - 14) / Math.sin(ANG)), 0, 4);
        ctx.restore();
      }

      // hover hit area = whole column (easy to target even for thin bars)
      const html = `<div class="tip-title">${esc((opts.titles || labels)[i])}</div>` +
                   `<div class="tip-total">Total: ₹${Number(v).toLocaleString()}</div>` +
                   billLines(meta[i]);
      canvas._hit.push({
        test: (px, py) => px >= colX && px <= colX + slot && py >= padT && py <= padT + plotH,
        html,
      });
    });
  }

  // Shorten text with "…" so it fits in maxW pixels (keeps the START of a name).
  function fitText(ctx, text, maxW) {
    text = String(text == null ? "" : text);
    if (ctx.measureText(text).width <= maxW) return text;
    let t = text;
    while (t.length > 1 && ctx.measureText(t + "…").width > maxW) t = t.slice(0, -1);
    return t + "…";
  }

  // A bar's label as one or two lines that fit in maxW pixels: the full text
  // if it fits, otherwise split at a space ("Riya Sharma" -> "Riya" / "Sharma"),
  // and only then shortened with "…" at the END (never cut from the front).
  function labelLines(ctx, text, maxW) {
    text = String(text == null ? "" : text).trim();
    if (ctx.measureText(text).width <= maxW) return [text];
    const words = text.split(/\s+/);
    if (words.length === 1) return [fitText(ctx, text, maxW)];
    let first = words[0], k = 1;
    while (k < words.length - 1 && ctx.measureText(first + " " + words[k]).width <= maxW) {
      first += " " + words[k]; k++;
    }
    return [fitText(ctx, first, maxW), fitText(ctx, words.slice(k).join(" "), maxW)];
  }

  function drawDoughnut(canvas, dataObj) {
    const entries = Object.entries(dataObj).filter(([, v]) => v > 0);
    const total = entries.reduce((s, [, v]) => s + v, 0);
    const texts = entries.map(([k, v]) => `${k} — ₹${v.toLocaleString()}`);
    const ROW = 22;

    // Work out the layout from the space we really have:
    //   wide box   -> ring on the left, list of categories on the right
    //   narrow box -> ring centred on top, list underneath (box grows to fit)
    let { ctx, w, h } = fit(canvas);
    ctx.font = "12px system-ui";
    const widest = Math.max(0, ...texts.map((t) => ctx.measureText(t).width)) + 20;
    const side = w >= h + Math.min(widest, 170) + 20;
    let cx, cy, r, lx, ly, cols = 1, colW = 0;
    if (side) {
      cx = h * 0.55; cy = h / 2; r = h * 0.38;
      lx = h + 10; ly = 24; colW = w - lx;
    } else {
      cols = w >= 2 * (widest + 16) ? 2 : 1;
      colW = w / cols;
      const ring = Math.max(120, Math.min(w - 16, 240));       // ring's full width
      const listH = Math.ceil(entries.length / cols) * ROW;
      ({ ctx, w, h } = fit(canvas, ring + 20 + listH + 6));
      ctx.font = "12px system-ui";
      r = ring / 2; cx = w / 2; cy = 6 + r;
      lx = cols === 1 ? Math.max(4, (w - widest) / 2) : 4; ly = ring + 30;
    }
    const inner = r * 0.58;

    ctx.clearRect(0, 0, w, h);
    canvas._hit = [];
    wire(canvas);
    if (!entries.length) { empty(ctx, w, h); return; }

    let start = -Math.PI / 2;
    entries.forEach(([k, v], i) => {
      const ang = (v / total) * Math.PI * 2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, r, start, start + ang);
      ctx.closePath();
      ctx.fillStyle = PALETTE[i % PALETTE.length];
      ctx.fill();

      const a0 = start, a1 = start + ang;
      const pct = ((v / total) * 100).toFixed(1);
      const html = `<div class="tip-title">${esc(k)}</div>` +
                   `<div class="tip-total">₹${Number(v).toLocaleString()} · ${pct}%</div>`;
      canvas._hit.push({
        test: (px, py) => {
          const dx = px - cx, dy = py - cy;
          const dist = Math.sqrt(dx * dx + dy * dy);
          if (dist < inner || dist > r) return false;
          let a = Math.atan2(dy, dx);
          // normalize angle into [a0, a0+2pi)
          while (a < a0) a += Math.PI * 2;
          return a >= a0 && a <= a1;
        },
        html,
      });
      start = a1;
    });
    ctx.fillStyle = "#fff"; ctx.beginPath();
    ctx.arc(cx, cy, inner, 0, Math.PI * 2); ctx.fill();

    // legend (text is shortened with "…" if it still cannot fit)
    ctx.textAlign = "left"; ctx.font = "12px system-ui";
    texts.forEach((text, i) => {
      const x = lx + (i % cols) * colW;
      const y = ly + Math.floor(i / cols) * ROW;
      ctx.fillStyle = PALETTE[i % PALETTE.length];
      roundRect(ctx, x, y - 9, 12, 12, 3); ctx.fill();
      ctx.fillStyle = "#3a4252";
      ctx.fillText(fitText(ctx, text, colW - 24 - (cols === 1 && !side ? lx : 0)), x + 20, y + 1);
    });
  }

  function roundRect(ctx, x, y, w, h, r) {
    if (h < 0) { y += h; h = -h; }
    r = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  function empty(ctx, w, h) {
    ctx.fillStyle = "#9aa3b2"; ctx.font = "13px system-ui"; ctx.textAlign = "center";
    ctx.fillText("No data yet", w / 2, h / 2);
  }

  // ---- dashboard wiring ----
  const BillDashboard = {
    init(opts) {
      this.employee = !!opts.employee;
      this.period = "monthly";
      const seg = document.getElementById("periodSeg");
      if (seg) {
        seg.querySelectorAll("button").forEach((btn) => {
          btn.addEventListener("click", () => {
            seg.querySelectorAll("button").forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            this.period = btn.dataset.period;
            this.load();
          });
        });
      }
      this.load();
      window.addEventListener("resize", () => this.render());
    },
    async load() {
      // cache-buster + no-store so edits (e.g. a changed bill date) show up
      const res = await fetch(`/api/summary?period=${this.period}&_=${Date.now()}`,
                              { cache: "no-store" });
      this.data = await res.json();
      this.render();
    },
    render() {
      if (!this.data) return;
      const d = this.data;
      const pc = document.getElementById("periodChart");
      if (pc) drawBars(pc, d.labels, d.totals, { color: "#4f7cff", meta: d.details });
      const cc = document.getElementById("catChart");
      if (cc) drawDoughnut(cc, d.by_category || {});
      const ec = document.getElementById("empChart");
      if (ec && d.by_employee) {
        const people = d.by_employee;
        drawBars(ec, people.map((p) => p.name), people.map((p) => p.total), {
          color: "#23c4a7",
          meta: people.map((p) => p.bills),
          titles: people.map((p) => p.name + " · " + p.code),   // hover: name + user code
        });
      }
    },
  };

  window.BillDashboard = BillDashboard;
})();
