// openraven: the demo page. Plain JavaScript, no build step.
//
// The page tells one story in four chapters. Chapter 1 shows a puzzle. Chapter 2 trains both learners:
// the transformer for real, in a child process on the server (polled through /api/job), and the rule
// learner (fitted on the server in milliseconds; its bar is slowed down so it can be seen). Chapter 3
// replays both models' answers on 24 new puzzles. Chapter 4 shows the rules the learner can state.
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const query = new URLSearchParams(location.search);
  const seed = /^\d{1,6}$/.test(query.get("seed") || "") ? +query.get("seed") : 1 + Math.floor(Math.random() * 999);
  const DPR = Math.min(2, window.devicePixelRatio || 1);
  const PX = 160;            // the side of one panel in the pictures the server sends
  const CORE_W = 10;         // watts drawn by one busy processor core: a round figure for a server core
  const BRAIN_W = 20;        // watts the human brain runs on
  const SLOW_MS = 2000;      // how long the rule learner's bar takes to fill, though its learning took milliseconds
  const fmt = (x) => x.toLocaleString("en");
  const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
  const pause = (ms) => sleep(still ? 0 : ms);

  async function api(path) {
    const r = await fetch("api/" + path, { cache: "no-store" });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.error || "the server answered " + r.status);
    return d;
  }

  // ------------------------------------------------------------------ revealing the page, line by line

  function appear(el, delay) {
    if (typeof el == "string") el = $(el);
    if (el.dataset.shown) return;
    el.dataset.shown = "1";
    setTimeout(() => el.classList.add("in"), still ? 0 : delay || 0);
  }
  function revealChapter(ch) {
    let k = 0;
    ch.querySelectorAll(".l").forEach((el) => appear(el, 90 * k++));
  }
  const chapters = Array.from(document.querySelectorAll(".chapter"));
  const ready = chapters.map(() => false);
  const enter = {};
  let current = 0;
  function hint() {
    const ch = chapters[current];
    const show = ready[current] && current < chapters.length - 1 && ch.getBoundingClientRect().bottom <= innerHeight + 40;
    $("hint").className = show ? "show" : "";
  }
  function setReady(i) { ready[i] = true; hint(); }
  addEventListener("scroll", hint, { passive: true });
  chapters.forEach((ch, i) => new IntersectionObserver((es) => es.forEach((e) => {
    if (!e.isIntersecting) return;
    current = i;
    revealChapter(ch);
    if (enter[i]) { const f = enter[i]; enter[i] = null; f(); }
    hint();
  }), { rootMargin: "-45% 0px -45% 0px" }).observe(ch));

  // ------------------------------------------------------------------ pictures

  const strips = new Map();
  function strip(id) {
    if (!strips.has(id)) strips.set(id, new Promise((ok) => {
      const im = new Image();
      im.onload = () => ok(im);
      im.onerror = () => ok(null);
      im.src = "api/strip?id=" + encodeURIComponent(id);
    }));
    return strips.get(id);
  }
  function sized(c, w, h) {
    c.width = Math.round(w * DPR); c.height = Math.round(h * DPR);
    c.style.width = w + "px"; c.style.height = h + "px";
    const g = c.getContext("2d");
    g.setTransform(DPR, 0, 0, DPR, 0, 0);
    g.imageSmoothingQuality = "high";
    return g;
  }
  function panel(g, im, i, x, y, s) {
    if (im) g.drawImage(im, i * PX, 0, PX, PX, x, y, s, s);
    else { g.fillStyle = "#fff"; g.fillRect(x, y, s, s); }
  }
  const gap = (s) => (s >= 40 ? 2 : 1);
  const side = (s) => 3 * s + 4 * gap(s);

  // The 3x3 grid; `ninth` is a candidate index, or null for the blinking question mark.
  const mysteries = new Map();
  let blinkOn = true;
  function qmark(g, x, y, s, on) {
    g.fillStyle = "#fff"; g.fillRect(x, y, s, s);
    if (!on) return;
    g.fillStyle = "#999"; g.font = Math.round(s * 0.55) + "px Georgia, serif";
    g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText("?", x + s / 2, y + s / 2);
  }
  function matrix(c, im, ninth, s) {
    const G = gap(s), W = side(s), g = sized(c, W, W);
    g.fillStyle = "#000"; g.fillRect(0, 0, W, W);
    mysteries.delete(c);
    for (let i = 0; i < 9; i++) {
      const x = G + (i % 3) * (s + G), y = G + Math.floor(i / 3) * (s + G);
      if (i == 8 && ninth == null) { mysteries.set(c, [x, y, s]); qmark(g, x, y, s, blinkOn); }
      else panel(g, im, i < 8 ? i : 8 + ninth, x, y, s);
    }
  }
  function choices(c, im, mark, s) {
    const G = 6, g = sized(c, 4 * s + 3 * G, 2 * s + G);
    for (let j = 0; j < 8; j++) {
      const x = (j % 4) * (s + G), y = Math.floor(j / 4) * (s + G), w = j === mark ? 3 : 1;
      panel(g, im, 8 + j, x, y, s);
      g.strokeStyle = "#000"; g.lineWidth = w; g.strokeRect(x + w / 2, y + w / 2, s - w, s - w);
    }
  }
  if (!still) setInterval(() => {
    blinkOn = !blinkOn;
    mysteries.forEach((o, c) => qmark(c.getContext("2d"), o[0], o[1], o[2], blinkOn));
  }, 500);
  async function thumb(p, s) {
    const c = document.createElement("canvas");
    matrix(c, await strip(p.id), p.target, s);
    return c;
  }

  const narrow = matchMedia("(max-width: 760px)").matches;
  const S1 = narrow ? 64 : 56, SC = narrow ? 40 : 36, S3 = narrow ? 44 : 50;

  // ------------------------------------------------------------------ bars, lights and joules

  const BW = narrow ? 220 : 300;
  function bar(id, frac) {
    const c = $(id), g = sized(c, BW, 12), w = Math.round(BW * Math.max(0, Math.min(1, frac)));
    g.fillStyle = "#fff"; g.fillRect(0, 0, BW, 12);
    g.fillStyle = id == "barA" ? "#551a8b" : "#0000ee"; g.fillRect(0, 0, w, 12);
  }
  function led(k, cls, text) { $("led" + k).className = "led " + cls; if (text != null) $("st" + k).textContent = text; }

  // Energy is processor time x CORE_W. Beside it, a real quantity of the same size, so that joules mean something.
  const REFS = [
    [0.981, "an apple falling one metre"],             // 0.1 kg x 9.81 m/s2 x 1 m
    [9.81, "lifting a litre of water one metre"],      // 1 kg x 9.81 m/s2 x 1 m
    [89, "a tennis serve at 200 km/h"],                // 57.7 g ball at 55.6 m/s: m v2 / 2
    [1000, "a cyclist rolling at 18 km/h"],            // 80 kg at 5 m/s: m v2 / 2
    [2060, "climbing a flight of stairs"],             // 70 kg x 9.81 m/s2 x 3 m
  ];
  function joules(cpu) {
    const j = cpu * CORE_W;
    if (j < 0.01) return j.toPrecision(1);
    if (j < 10) return String(+j.toPrecision(2));
    const p = Math.pow(10, Math.max(0, Math.floor(Math.log10(j)) - 1));
    return fmt(Math.round(j / p) * p);
  }
  function moreThan(j) { for (let i = REFS.length - 1; i >= 0; i--) if (j >= REFS[i][0]) return "more than " + REFS[i][1]; return ""; }
  function lessThan(j) { for (const r of REFS) if (j < r[0]) return "less than " + r[1]; return moreThan(j); }
  function energyLine(k, cpu, growing) {
    const el = $("j" + k);
    if (!(cpu > 0)) { el.innerHTML = "&nbsp;"; return; }
    const j = cpu * CORE_W, cmp = growing ? moreThan(j) : lessThan(j);
    el.textContent = "≈ " + joules(cpu) + " J of energy ";
    if (cmp) { const s = document.createElement("span"); s.className = "cmp"; s.textContent = "· " + cmp; el.appendChild(s); }
  }
  function secs(x) { return x < 0.1 ? +(x * 1000).toPrecision(2) + " ms" : x < 1 ? x.toFixed(2) + " s" : x.toFixed(1) + " s"; }
  function brain(cpu) {
    const s = cpu * CORE_W / BRAIN_W;
    return "what your brain uses in " + (s < 1 ? +s.toPrecision(1) + " s" : s < 100 ? +s.toPrecision(2) + " s" : Math.round(s / 60) + " minutes");
  }

  // ------------------------------------------------------------------ the data: one seed's puzzles

  let set = null, fit = null;
  const setP = api("health").then((h) => {
    $("srcName").textContent = h.source == "generated" ? "generated by openraven in the A-I-RAVEN style" : h.source;
    if (!h.transformer) $("liveA").textContent = "This server has no PyTorch, so the transformer cannot train here.";
    return api("set?seed=" + seed);
  }).then((d) => {
    set = d;
    document.querySelectorAll(".nA").forEach((e) => (e.textContent = fmt(d.tf.a_n)));
    document.querySelectorAll(".nB").forEach((e) => (e.textContent = d.train.length));
    $("catch").textContent = d.catch;
    $("catchNew").textContent = d.catch_new;
    d.train.concat(d.test).forEach((p) => strip(p.id));
    return d;
  });
  setP.catch((e) => { $("status").textContent = "The demo’s server is not answering (" + e.message + ")."; });
  const fitP = setP.then(() => api("fit?seed=" + seed)).then((f) => (fit = f), () => null);

  // ------------------------------------------------------------------ the transformer: a real training, polled

  let runP = null;
  function startTraining() {
    if (runP) return runP;
    runP = (async () => {
      await setP;
      if (!set.tf.available) { led("A", "bad", "not available"); return null; }
      led("A", "wait", "queued…");
      let job;
      try { job = (await api("start?seed=" + seed)).job; }
      catch (e) { led("A", "bad", "did not start"); $("txtA").textContent = e.message; return null; }
      for (;;) {
        let s;
        try { s = await api("job?job=" + job); }
        catch (e) { led("A", "bad", "lost"); $("txtA").textContent = "the server stopped answering"; return null; }
        if (s.state == "done") {
          const r = (await api("job?job=" + job + "&result=1")).result;
          led("A", "on", "done");
          bar("barA", 1); $("okA").textContent = "✓";
          $("txtA").textContent = (s.cached ? "trained earlier on these puzzles: " : "done in ") + r.fit_seconds.toFixed(1) +
            " s · " + fmt(r.steps) + " gradient steps";
          energyLine("A", r.cpu_seconds, true);
          return r;
        }
        if (s.state == "error") { led("A", "bad", "failed"); $("txtA").textContent = "the training failed: " + s.error; return null; }
        if (s.state == "queued") {
          led("A", "wait", "queued");
          $("txtA").textContent = "one training at a time: you are number " + s.place + " in the queue";
        } else {
          led("A", "on", "training");
          bar("barA", s.steps ? s.step / s.steps : 0);
          $("txtA").textContent = (s.phase == "training the transformer" ? "step " + fmt(s.step) + " of " + fmt(s.steps) : s.phase) +
            " · " + Math.round(s.elapsed || 0) + " s";
          energyLine("A", s.cpu || 0, true);
        }
        if (waitingA) $("markA").textContent = "still training · " + $("txtA").textContent;
        await sleep(400);
      }
    })();
    return runP;
  }

  // ------------------------------------------------------------------ chapter 0 and 1: a puzzle

  revealChapter(chapters[0]);
  $("start").addEventListener("click", () => {
    startTraining();
    $("c1").scrollIntoView({ behavior: still ? "auto" : "smooth" });
  });

  enter[1] = async () => {
    startTraining();  // it trains while the visitor reads
    await setP;
    const p = set.train[0], im = await strip(p.id);
    matrix($("one"), im, null, S1); choices($("cands"), im, null, SC);
    await pause(6000);
    for (let k = 0; k < 7; k++) { matrix($("one"), im, k % 2 ? null : p.target, S1); await pause(110); }
    matrix($("one"), im, p.target, S1); choices($("cands"), im, p.target, SC);
    $("ansCap").hidden = false;
    setReady(1);
  };

  // ------------------------------------------------------------------ chapter 2: learning

  const DW = () => Math.min(520, $("giveA").clientWidth || 520);
  async function fillA() {
    const W = DW(), T = W < 400 ? 24 : 40, DOT = W < 400 ? 3 : 4, per = Math.floor((W - 4) / (T + 2));
    const thumbRows = Math.ceil(set.train.length / per), dotsPer = Math.floor((W - 4) / DOT);
    const n = set.tf.a_n, rest = n - set.train.length, H = 4 + thumbRows * (T + 2) + Math.ceil(rest / dotsPer) * DOT + 2;
    const g = sized($("dataA"), W, H);
    g.fillStyle = "#fff"; g.fillRect(0, 0, W, H);
    const th = await Promise.all(set.train.map((p) => thumb(p, 16)));
    for (let k = 0; k < th.length; k++) {
      g.drawImage(th[k], 2 + (k % per) * (T + 2), 2 + Math.floor(k / per) * (T + 2), T, T);
      $("capA").textContent = fmt(k + 1) + (k ? " puzzles" : " puzzle");
      await pause(25);
    }
    const y0 = 4 + thumbRows * (T + 2), t0 = performance.now(), dur = still ? 0 : 1400;
    let k = 0;
    await new Promise((done) => (function frame() {
      const want = dur ? Math.min(rest, Math.floor((performance.now() - t0) / dur * rest)) : rest;
      g.fillStyle = "#000";
      for (; k < want; k++) g.fillRect(2 + (k % dotsPer) * DOT, y0 + Math.floor(k / dotsPer) * DOT, DOT - 1, DOT - 1);
      $("capA").textContent = fmt(set.train.length + k) + " puzzles" + (k == rest ? " (the first thirty drawn, the rest a dot each)" : "");
      if (k < rest) requestAnimationFrame(frame); else done();
    })());
  }

  async function sideA() {
    await setP;
    ["giveA", "dataA", "capA"].forEach((id, i) => appear(id, 120 * i));
    await fillA();
    $("barsA").hidden = false;
    if (!runP) startTraining();
  }

  async function sideB() {
    await setP;
    ["introB", "lineB"].forEach((id, i) => appear(id, 120 * i));
    led("B", "wait", "connecting…");
    await pause(700);
    led("B", "on", "ready");
    ["giveB", "dataB", "capB"].forEach((id, i) => appear(id, 120 * i));
    const W = DW(), T = W < 400 ? 24 : 40, per = Math.floor((W - 4) / (T + 2));
    const g = sized($("dataB"), W, 4 + Math.ceil(set.train.length / per) * (T + 2));
    g.fillStyle = "#fff"; g.fillRect(0, 0, W, 999);
    const th = await Promise.all(set.train.map((p) => thumb(p, 16)));
    for (let k = 0; k < th.length; k++) {
      g.drawImage(th[k], 2 + (k % per) * (T + 2), 2 + Math.floor(k / per) * (T + 2), T, T);
      $("capB").textContent = k + 1 + (k ? " puzzles" : " puzzle");
      await pause(50);
    }
    await pause(400);
    $("barsB").hidden = false; bar("barB", 0);
    led("B", "on", "learning");
    const f = await fitP;
    if (!f) { led("B", "bad", "not available"); $("txtB").textContent = "the rule learner is not available on this server"; setReady(2); return; }
    // The real learning took milliseconds. The bar is replayed over SLOW_MS, in uneven jumps, so it can be seen at all.
    $("noteSlow").textContent = "This bar is slowed down so that it can be seen at all.";
    const t0 = performance.now();
    await new Promise((done) => (function frame() {
      const x = still ? 1 : Math.min(1, Math.pow((performance.now() - t0) / SLOW_MS, 1.3));
      bar("barB", x);
      energyLine("B", f.cpu_seconds * x, false);
      $("txtB").textContent = x < 1 ? "slowed down" : "done in " + secs(f.cpu_seconds) + " of processor time";
      if (x < 1) requestAnimationFrame(frame); else done();
    })());
    $("okB").textContent = "✓"; led("B", "on", "done");
    await pause(700);
    await rowExample(f);
    showRules(f);
    setReady(2);
  }

  // One row of one training puzzle, read in the learner's terms: three panels -> three values -> a rule.
  async function rowExample(f) {
    const x = f.row_example;
    if (!x) return;
    const im = await strip(x.pid);
    const S = 34, G = 4, B = 9, BG = 5, gx = 3 * S + 2 * G + 18, W = gx + 3 * B + 2 * BG + 8, H = S;
    const c = document.createElement("canvas"); c.className = "pz";
    const g = sized(c, W, H);
    g.fillStyle = "#fff"; g.fillRect(0, 0, W, H);
    x.panels.forEach((p, i) => {
      panel(g, im, p, i * (S + G), 0, S);
      g.strokeStyle = "#000"; g.lineWidth = 1; g.strokeRect(i * (S + G) + 0.5, 0.5, S - 1, S - 1);
    });
    g.fillStyle = "#000"; g.fillRect(gx - 14, H / 2 - 0.5, 8, 1);
    g.beginPath(); g.moveTo(gx - 4, H / 2); g.lineTo(gx - 8, H / 2 - 3); g.lineTo(gx - 8, H / 2 + 3); g.fill();
    const cx = (i) => gx + 4 + i * (B + BG) + B / 2, y = (v) => H - 1 - (v / x.top) * (H - 2);
    x.values.forEach((v, i) => {
      g.fillStyle = "#e6e6e6"; g.fillRect(cx(i) - B / 2, 1, B, H - 2);
      g.fillStyle = "#000"; g.fillRect(cx(i) - B / 2, y(v), B, H - 1 - y(v));
    });
    const m = (y(x.values[2]) - y(x.values[0])) / (cx(2) - cx(0));
    g.strokeStyle = "#0000ee"; g.setLineDash([2, 2]); g.beginPath();
    g.moveTo(cx(0) - B, y(x.values[0]) - m * B); g.lineTo(cx(2) + B, y(x.values[2]) + m * B); g.stroke(); g.setLineDash([]);
    const box = $("lang");
    box.appendChild(c);
    const cap = document.createElement("p"); cap.className = "say";
    cap.textContent = x.sort_plain + " (" + x.layout_plain + "): " + x.rule_plain + ".";
    box.appendChild(cap);
    const fol = document.createElement("p"); fol.className = "say";
    const code = document.createElement("code"); code.textContent = x.fol;
    fol.append("As a formula: ", code, ", with the term built as " + x.construction + ".");
    box.appendChild(fol);
    appear(box);
  }

  function showRules(f) {
    const box = $("rules"), seen = f.rules.filter((r) => r.support > 0);
    const p = document.createElement("p");
    p.textContent = "It generated " + f.terms + " terms and " + f.formulas + " formulas, and keeps " + f.rules.length +
      " formulas, each with its sort left open. The ones the thirty puzzles confirmed:";
    box.appendChild(p);
    const ol = document.createElement("ol");
    seen.forEach((r) => {
      const li = document.createElement("li");
      const c = document.createElement("code"); c.textContent = r.fol;
      li.appendChild(c);
      li.appendChild(document.createTextNode(" " + r.plain + " "));
      const n = document.createElement("span"); n.className = "n";
      n.textContent = "· " + r.support + "×, e.g. on " + r.sort_plain + " (" + r.layout_plain + ")";
      li.appendChild(n); ol.appendChild(li);
    });
    box.appendChild(ol);
    const more = document.createElement("p"); more.className = "say";
    more.textContent = "… and " + (f.rules.length - seen.length) + " more, built from the same equations with ∧.";
    box.appendChild(more);
    appear(box, 200);
  }

  enter[2] = () => { sideA(); sideB(); };

  // ------------------------------------------------------------------ chapter 3: twenty-four new puzzles

  let waitingA = false;
  async function replay(k, answers) {
    const items = set.test, n = items.length;
    let hits = 0, marks = "";
    for (let i = 0; i < n; i++) {
      const it = items[i], a = answers ? answers[i] : null, im = await strip(it.id);
      if (a == null) { matrix($("mx" + k), im, null, S3); $("mark" + k).textContent = "did not answer"; continue; }
      matrix($("mx" + k), im, a, S3);
      const ok = a == it.target;
      hits += ok; marks += ok ? "✓" : "✗";
      $("mark" + k).textContent = ok ? "✓" : "✗";
      $("marks" + k).textContent = marks;
      $("tally" + k).textContent = hits + " of " + n;
      await pause(150);
    }
    return hits;
  }
  function energyCell(td, cpu) {
    td.textContent = "≈ " + joules(cpu) + " J";
    const d = document.createElement("div"); d.className = "say"; d.textContent = brain(cpu);
    td.appendChild(d);
  }
  function billB(f) {
    const n = set.test.length;
    $("bB1").textContent = fmt(set.train.length);
    $("bB2").textContent = secs(f.cpu_seconds);
    energyCell($("bB3"), f.cpu_seconds);
    $("bB4").textContent = f.correct.test + " of " + n;
    $("bB5").textContent = f.correct.control + " of " + set.control.length;
    $("bB6").textContent = f.rules.length + " formulas (see below)";
    $("billB").hidden = false;
  }
  function billA(r) {
    const n = set.test.length, dash = "–";
    $("bA1").textContent = r ? fmt(r.puzzles) : dash;
    $("bA2").textContent = r ? secs(r.cpu_seconds) : dash;
    if (r) energyCell($("bA3"), r.cpu_seconds); else $("bA3").textContent = dash;
    $("bA4").textContent = r ? r.correct.test + " of " + n : dash;
    $("bA5").textContent = r ? r.correct.control + " of " + set.control.length : dash;
    $("bA6").textContent = r ? fmt(r.params) + " weights" : dash;
    $("billA").hidden = false;
    $("noteA").textContent = r ? "" : "The transformer did not finish training this time.";
  }
  enter[3] = async () => {
    await setP;
    if (!fit) $("wait3").textContent = "waiting for the rule learner’s answers…";
    const f = await fitP;
    await Promise.all(set.test.map((p) => strip(p.id)));
    $("wait3").textContent = "";
    $("run").hidden = false;
    await replay("B", f ? f.answers.test : null);
    if (f) billB(f);
    const ab = f && f.perattr;
    if (ab) $("ablation").textContent = "Why it works: with its rules kept per attribute (a rule seen on sizes stays a rule about sizes), the same learner solves " +
      ab.correct.test + " of " + set.test.length + " new puzzles and " + ab.correct.control + " of " + set.control.length +
      " familiar ones. With no training at all (every formula in play): " + f.self.correct.test + " and " + f.self.correct.control + ".";
    waitingA = true;
    const im = await strip(set.test[0].id);
    matrix($("mxA"), im, null, S3);
    $("markA").textContent = "still training…";
    const r = await startTraining();
    waitingA = false;
    await replay("A", r ? r.answers.test : null);
    billA(r);
    if (r && f) $("final").textContent = "The transformer saw " + Math.round(r.puzzles / set.train.length) + " times the puzzles and used " +
      fmt(Math.round(r.cpu_seconds / Math.max(f.cpu_seconds, 1e-4))) + " times the processor time.";
    energySentence(f, r);
    setReady(3);
  };

  // ------------------------------------------------------------------ chapter 4: the rule

  let finals = null, fin = 0;
  async function showFinal() {
    const box = $("credit");
    finals = finals || (await api("finals?seed=" + seed).catch(() => []));
    box.textContent = "";
    if (!finals.length) { box.textContent = "The learner’s rules are not available on this server right now."; return; }
    const f = finals[fin % finals.length];
    const c = document.createElement("canvas"); c.className = "pz";
    box.appendChild(c);
    matrix(c, await strip(f.id), f.answer, S3);
    const right = document.createElement("div");
    const pre = document.createElement("pre"); pre.className = "fol"; pre.textContent = f.fol;
    right.appendChild(pre);
    const a = document.createElement("a"); a.href = "#"; a.className = "say"; a.textContent = "another puzzle";
    a.addEventListener("click", (e) => { e.preventDefault(); fin++; showFinal(); showTruths(); });
    const p = document.createElement("p"); p.appendChild(a); right.appendChild(p);
    box.appendChild(right);
  }
  function energySentence(f, r) {
    if (!f) return;
    const jB = f.cpu_seconds * CORE_W, cm = jB / (0.1 * 9.81) * 100;
    let s = "In this run the rule learner learned its rules with about " + joules(f.cpu_seconds) + " J: what a 100 g apple gains falling " +
      (cm >= 100 ? (cm / 100).toFixed(1) + " metres." : (cm >= 1 ? Math.round(cm) : cm.toFixed(1)) + " cm.");
    if (r) {
      const stairs = Math.max(1, Math.round(r.cpu_seconds * CORE_W / 2060));
      s += " The transformer’s training took about " + joules(r.cpu_seconds) + " J" +
        (r.cpu_seconds * CORE_W >= 1000 ? ", roughly the work of climbing " + (stairs == 1 ? "a flight" : stairs + " flights") + " of stairs." : ".");
    }
    s += " (Energy here is processor time × " + CORE_W + " W per core, a round figure.)";
    $("energy").textContent = s;
  }
  enter[4] = async () => {
    await setP;
    showFinal();
    ["credit", "energy"].forEach((id) => appear(id));
    setReady(4);
  };

  // ------------------------------------------------------------------ chapter 5: how it works

  // The site: cells, rows, pairs of rows, the grid; the regions of the known part K in black.
  function siteFigure() {
    const W = Math.min(560, $("c5").clientWidth - 20), H = 200, g = sized($("siteFig"), W, H);
    g.fillStyle = "#fff"; g.fillRect(0, 0, W, H);
    const known = new Set(["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "r0", "r1", "p01"]);
    const pos = {}, lv = [["G"], ["p01", "p02", "p12"], ["r0", "r1", "r2"], ["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8"]];
    const label = (u) => u == "G" ? "grid" : u[0] == "p" ? "rows " + (+u[1] + 1) + "+" + (+u[2] + 1) : u[0] == "r" ? "row " + (+u[1] + 1) : String(+u[1] + 1);
    lv.forEach((row, j) => row.forEach((u, i) => { pos[u] = [(i + 0.5) * W / row.length, 18 + j * (H - 36) / 3]; }));
    const edges = [];
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) edges.push(["c" + (3 * r + c), "r" + r]);
    ["p01", "p02", "p12"].forEach((p) => { edges.push(["r" + p[1], p], ["r" + p[2], p], [p, "G"]); });
    g.strokeStyle = "#999"; g.lineWidth = 1; g.beginPath();
    edges.forEach(([a, b]) => { g.moveTo(pos[a][0], pos[a][1]); g.lineTo(pos[b][0], pos[b][1]); });
    g.stroke();
    g.font = "12px Georgia, serif"; g.textAlign = "center"; g.textBaseline = "middle";
    Object.keys(pos).forEach((u) => {
      const [x, y] = pos[u], w = Math.max(22, g.measureText(label(u)).width + 10), k = known.has(u);
      g.fillStyle = k ? "#000" : "#fff"; g.fillRect(x - w / 2, y - 10, w, 20);
      g.strokeStyle = "#000"; g.strokeRect(x - w / 2 + 0.5, y - 9.5, w - 1, 19);
      g.fillStyle = k ? "#fff" : "#000"; g.fillText(label(u), x, y + 1);
    });
  }
  async function showTruths() {
    finals = finals || (await api("finals?seed=" + seed).catch(() => []));
    const box = $("truths");
    box.textContent = "";
    if (!finals.length) return;
    const f = finals[fin % finals.length], t = document.createElement("table");
    t.className = "truth";
    const head = t.insertRow();
    ["term", "built as", "rule in force", "truth on the eight known cells", "with the answer"].forEach((h) => {
      const th = document.createElement("th"); th.textContent = h; head.appendChild(th);
    });
    f.truths.forEach((x) => {
      const r = t.insertRow();
      [x.term, x.construction, x.rule, x.known, x.with_answer].forEach((v, i) => {
        const td = r.insertCell();
        if (i == 1) { const c = document.createElement("code"); c.textContent = v; td.appendChild(c); } else td.textContent = v;
        if (i >= 3) td.className = "k";
      });
    });
    box.appendChild(t);
  }
  enter[5] = async () => {
    await setP;
    siteFigure();
    showTruths();
    fitP.then((f) => { if (f) document.querySelectorAll(".nF").forEach((e) => (e.textContent = f.formulas)); });
    document.querySelectorAll("#c5 .l2").forEach((el) => appear(el, 300));
    setReady(5);
  };
  $("again").addEventListener("click", (e) => {
    e.preventDefault();
    location.search = "?seed=" + (1 + Math.floor(Math.random() * 999));
  });
})();
