// The header's mark: a pixel counter that counts the seconds in Roman numerals, spells Ω while hovered,
// and, pressed, slides open a small picture of a sheaf: the nine cells of a grid as a base, a stalk of
// possible values over each, and a section through them that obeys a rule along every row.
(function () {
  "use strict";
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ------------------------------------------------------------------ the counter
  const mark = document.getElementById("mark");
  const g = mark.getContext("2d");
  const P = 2, W = 32, ROWS = 7, GAP = 2, H = ROWS * 5 + (ROWS - 1) * GAP;
  const FONT = {  // 5-pixel-high glyphs
    I: ["1", "1", "1", "1", "1"], V: ["101", "101", "101", "101", "010"], X: ["101", "101", "010", "101", "101"],
    L: ["100", "100", "100", "100", "111"], C: ["111", "100", "100", "100", "111"], D: ["110", "101", "101", "101", "110"],
    M: ["10001", "11011", "10101", "10001", "10001"], "Ω": ["01110", "10001", "10001", "01010", "11011"],
  };
  function roman(n) {
    const v = [1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1];
    const s = ["M", "CM", "D", "CD", "C", "XC", "L", "XL", "X", "IX", "V", "IV", "I"];
    let r = "";
    v.forEach((x, i) => { while (n >= x) { r += s[i]; n -= x; } });
    return r;
  }
  const width = (t) => Array.from(t).reduce((w, ch) => w + FONT[ch][0].length + 1, -1);
  // Lay words out in justified lines, as many as fit in ROWS lines of W pixels.
  function layout(word, sp) {
    const out = [];
    let k = 1;
    for (let row = 0; row < ROWS; row++) {
      const line = [];
      let used = 0;
      for (;;) {
        const t = word(k), w = width(t);
        if (line.length && used + sp + w > W) break;
        line.push(t); used += (line.length > 1 ? sp : 0) + w; k++;
      }
      const ws = line.map(width), ink = ws.reduce((a, b) => a + b, 0), gaps = line.length - 1;
      let x = 0;
      line.forEach((t, i) => {
        out.push([t, line.length == 1 ? W - ws[i] : Math.round(x), row * (5 + GAP)]);
        x += ws[i] + (gaps ? (W - ink) / gaps : 0);
      });
    }
    return out;
  }
  function glyphs(t, x, y) {
    for (const ch of t) {
      const f = FONT[ch];
      for (let r = 0; r < 5; r++) for (let q = 0; q < f[r].length; q++) if (f[r][q] == "1") g.fillRect(x + q, y + r, 1, 1);
      x += f[0].length + 1;
    }
  }
  function paint(tokens, upto) {
    g.fillStyle = "#000"; g.fillRect(0, 0, W, H);
    g.fillStyle = "#fff";
    for (let i = 0; i < upto; i++) glyphs(...tokens[i]);
  }
  mark.width = W; mark.height = H; mark.style.width = W * P + "px"; mark.style.height = H * P + "px";
  const numerals = layout(roman, 2), omegas = layout(() => "Ω", 1);
  let n = 0, m = 0, over = false, raf = 0, pressed = 0;
  function tick() { if (over) return; if (n >= numerals.length) n = 0; paint(numerals, ++n); }
  function rush() { m = m >= omegas.length ? 1 : m + 1; paint(omegas, m); raf = requestAnimationFrame(rush); }
  if (still) paint(numerals, numerals.length);
  else { tick(); setInterval(tick, 1000); }

  // ------------------------------------------------------------------ the sheaf
  const box = document.getElementById("sheaf"), wrap = document.getElementById("sheafWrap"), s = box.getContext("2d");
  const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
  const SYM = {  // 5x7 logic symbols that light up on the stalks
    "∀": ["#...#", "#...#", "#####", ".#.#.", ".#.#.", "..#..", "..#.."],
    "⊤": ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."],
    "⊥": ["..#..", "..#..", "..#..", "..#..", "..#..", "..#..", "#####"],
    "∃": ["#####", "....#", "....#", ".####", "....#", "....#", "#####"],
    "σ": [".....", ".....", ".####", "#..#.", "#..#.", "#..#.", ".##.."],
    "Ω": [".###.", "#...#", "#...#", "#...#", ".#.#.", ".#.#.", "##.##"],
    "∧": [".....", "..#..", "..#..", ".#.#.", ".#.#.", "#...#", "#...#"],
  };
  const LEVELS = 10;  // the values a stalk holds (shades 0..9)
  let S = 0, k = 1, section = [], prev = [], t0 = 0, sym = [], frame = 0, shown = false, closing = 0;
  function setSize(px) { S = Math.round(px); k = S / 180; box.width = box.height = S; box.style.width = box.style.height = S + "px"; wrap.style.height = S + "px"; }
  function newSection() {  // a section obeying "steps evenly" along each row: a rule, made visible
    const out = [];
    for (let r = 0; r < 3; r++) {
      const step = [1, -1, 2, -2, 0][Math.floor(Math.random() * 5)];
      const lo = Math.max(0, -2 * step), hi = LEVELS - 1 - Math.max(0, 2 * step);
      const x = lo + Math.floor(Math.random() * (hi - lo + 1));
      out.push(x, x + step, x + 2 * step);
    }
    return out;
  }
  function pt(i, h) {  // cell i of the base at height h, in isometric projection
    const u = (i % 3) / 2 - 0.5, v = Math.floor(i / 3) / 2 - 0.5;
    return [S / 2 + (u - v) * 70 * k, S * 0.62 + ((u + v) * 35 - h * 9) * k];
  }
  function line(a, b) { s.moveTo(a[0], a[1]); s.lineTo(b[0], b[1]); }
  function draw(now) {
    const p = still ? 1 : Math.min(1, (now - t0) / 500), e = p * p * (3 - 2 * p);
    const cur = section.map((v, i) => prev[i] + (v - prev[i]) * e);
    s.fillStyle = "#000"; s.fillRect(0, 0, S, S);
    // the base: the nine cells of the grid
    s.strokeStyle = "rgba(255,255,255,.35)"; s.lineWidth = 1; s.beginPath();
    for (let i = 0; i < 9; i++) {
      const c = pt(i, -1);
      const d = [[-35, 0], [0, -17.5], [35, 0], [0, 17.5]].map(([dx, dy]) => [c[0] + dx * k * 0.55, c[1] + dy * k * 0.55]);
      s.moveTo(d[0][0], d[0][1]); d.forEach((q) => s.lineTo(q[0], q[1])); s.closePath();
    }
    s.stroke();
    // the stalks: every value a cell could hold
    for (let i = 0; i < 9; i++) {
      s.strokeStyle = "rgba(255,255,255,.45)"; s.beginPath(); line(pt(i, -1), pt(i, LEVELS)); s.stroke();
      s.fillStyle = "rgba(255,255,255,.5)";
      for (let h = 0; h < LEVELS; h++) { const q = pt(i, h); s.fillRect(q[0] - 1.5 * k, q[1] - 0.5 * k, 3 * k, k); }
    }
    // the section: one value over each cell, joined along the rows
    s.strokeStyle = "#fff"; s.lineWidth = Math.max(1, 1.6 * k); s.beginPath();
    for (let r = 0; r < 3; r++) for (let c = 0; c < 2; c++) line(pt(3 * r + c, cur[3 * r + c]), pt(3 * r + c + 1, cur[3 * r + c + 1]));
    s.stroke();
    s.fillStyle = "#fff";
    for (let i = 0; i < 9; i++) { const q = pt(i, cur[i]); s.beginPath(); s.arc(q[0], q[1], 2.6 * k, 0, 7); s.fill(); }
    // dither the greys to black and white
    const img = s.getImageData(0, 0, S, S), px = img.data;
    for (let j = 0; j < px.length; j += 4) {
      const x = (j / 4) % S, y = Math.floor(j / 4 / S);
      px[j] = px[j + 1] = px[j + 2] = px[j] > (BAYER[(y & 3) * 4 + (x & 3)] + 0.5) * 16 ? 255 : 0;
    }
    s.putImageData(img, 0, 0);
    // symbols at the tips of a few stalks
    const u = Math.max(1, Math.round(1.6 * k));
    sym.forEach((o) => {
      const age = now - o.born;
      if (age < 600 && Math.floor(age / 70) % 2) return;
      const q = pt(o.i, LEVELS + 1), x0 = Math.round(q[0] - 2.5 * u), y0 = Math.round(q[1] - 7 * u);
      s.fillStyle = "#000"; s.fillRect(x0 - u, y0 - u, 7 * u, 9 * u);
      s.fillStyle = "#fff";
      SYM[o.ch].forEach((row, r) => { for (let c = 0; c < 5; c++) if (row[c] == "#") s.fillRect(x0 + c * u, y0 + r * u, u, u); });
    });
  }
  function cycle(now) {
    prev = section.length ? section.slice() : newSection();
    section = newSection(); t0 = now;
    const keys = Object.keys(SYM);
    sym = sym.filter((o) => now - o.born < 1800);
    sym.push({ i: Math.floor(Math.random() * 9), ch: keys[Math.floor(Math.random() * keys.length)], born: now });
  }
  function loop(now) {
    if (!t0 || now - t0 > 1100) cycle(now);
    draw(now);
    frame = requestAnimationFrame(loop);
  }
  window.sheafPanel = {
    open() {
      clearTimeout(closing);
      if (!shown) {
        setSize(mark.getBoundingClientRect().height);
        cancelAnimationFrame(frame); t0 = 0; section = [];
        if (still) { cycle(0); prev = section; draw(1e9); } else frame = requestAnimationFrame(loop);
      }
      shown = true; wrap.style.width = S + "px"; box.style.transform = "translateX(0)";
    },
    close() {
      shown = false; wrap.style.width = "0px"; box.style.transform = "translateX(-100%)";
      closing = setTimeout(() => cancelAnimationFrame(frame), 350);
    },
  };

  // ------------------------------------------------------------------ hover and press
  mark.addEventListener("mouseenter", () => { if (!pressed && !still) { over = true; m = 0; raf = requestAnimationFrame(rush); } });
  mark.addEventListener("mouseleave", () => { if (!pressed) { over = false; cancelAnimationFrame(raf); paint(numerals, n); } });
  mark.addEventListener("pointerdown", (ev) => {
    ev.preventDefault();
    if (pressed) return;
    pressed = Date.now(); over = true; cancelAnimationFrame(raf);
    if (!still) { m = 0; raf = requestAnimationFrame(rush); }
    window.sheafPanel.open();
  });
  function release() {
    if (!pressed) return;
    const wait = Math.max(0, 1200 - (Date.now() - pressed));
    setTimeout(() => {
      pressed = 0; over = false; cancelAnimationFrame(raf); paint(numerals, n);
      setTimeout(window.sheafPanel.close, 450);
    }, wait);
  }
  addEventListener("pointerup", release);
  addEventListener("pointercancel", release);
})();
