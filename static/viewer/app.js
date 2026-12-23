/* global fetch */

const $ = (id) => document.getElementById(id);

const state = {
  apiBase: "",
  session: "",
  tokens: [],
  /** Tokens of the standard vocabulary; an episode may bring its own */
  defaultTokens: [],
  colorById: new Map(),
  lastStream: null,
  /** What the grid shows: { frames, episode }; episode is null for a bare grid */
  view: null,
  /** Pixel under the mouse, [row, col] in the stacked grid */
  focus: null,
  /** Canvas position -> pixel, set when the grid is drawn */
  pick: () => null,
  /** Live mode: identifies the episode on screen, so polling it again changes nothing */
  shownKey: null,
  /** Switch to a new run when one appears (page opened without ?session= and nothing picked) */
  followNewest: false,
  sessions: null,
  pollTimer: null,
  playTimer: null,
  metricsLoading: false,
  /** History dropdown: show last N episodes (must match server manifest / --viewer-max-episodes) */
  maxEpisodeFiles: 10000,
};

/** Root-absolute API URL so fetches work with any page path; override with ?api=http://host:port */
function apiUrl(pathWithLeadingSlash) {
  const r = pathWithLeadingSlash.startsWith("/") ? pathWithLeadingSlash : "/" + pathWithLeadingSlash;
  if (state.apiBase && state.apiBase.length > 0) {
    return state.apiBase.replace(/\/$/, "") + r;
  }
  if (
    typeof window !== "undefined" &&
    window.location &&
    window.location.origin &&
    window.location.origin !== "null"
  ) {
    return new URL(r, window.location.origin).href;
  }
  return r;
}

function rgbCss(rgb) {
  return `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
}

async function fetchJson(url) {
  const r = await fetch(url);
  if (!r.ok) {
    const err = new Error(r.status + " " + (await r.text()));
    err.status = r.status;
    throw err;
  }
  return r.json();
}

const CHART_REWARD = "#4caf50";
const CHART_LOSS = "#e57373";

/**
 * @param {HTMLCanvasElement} canvas
 * @param {number[]} steps
 * @param {number[]} values
 * @param {string} color
 */
function drawMetricLineChart(canvas, steps, values, color) {
  const ctx = canvas.getContext("2d");
  const w = Math.max(120, Math.floor(canvas.getBoundingClientRect().width) || 320);
  const h = 88;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(h * dpr);
  canvas.style.height = h + "px";
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);
  const padL = 38;
  const padR = 6;
  const padT = 6;
  const padB = 14;
  const innerW = w - padL - padR;
  const innerH = h - padT - padB;
  const n = steps.length;
  if (n < 2) {
    ctx.fillStyle = "#7d8288";
    ctx.font = "12px system-ui, sans-serif";
    ctx.fillText(n === 0 ? "No data yet" : "Need 2+ points", padL, h / 2);
    return;
  }
  const pairs = [];
  for (let i = 0; i < n; i++) {
    const v = values[i];
    if (!Number.isFinite(v) || !Number.isFinite(steps[i])) continue;
    pairs.push({ s: steps[i], v });
  }
  if (pairs.length < 2) {
    ctx.fillStyle = "#7d8288";
    ctx.fillText("No finite y values", padL, h / 2);
    return;
  }
  const xs0 = pairs[0].s;
  const xs1 = pairs[pairs.length - 1].s;
  const yVals = pairs.map((p) => p.v);
  let yMin = Math.min(...yVals);
  let yMax = Math.max(...yVals);
  if (yMax === yMin) {
    yMin -= 1;
    yMax += 1;
  }
  const xSpan = Math.max(1e-9, xs1 - xs0);
  const ySpan = Math.max(1e-9, yMax - yMin);
  const xToPx = (s) => padL + ((s - xs0) / xSpan) * innerW;
  const yToPx = (v) => padT + innerH - ((v - yMin) / ySpan) * innerH;
  ctx.strokeStyle = "#2a2f3a";
  ctx.beginPath();
  ctx.moveTo(padL, padT + innerH);
  ctx.lineTo(padL + innerW, padT + innerH);
  ctx.stroke();
  ctx.fillStyle = "#7d8288";
  ctx.font = "9px ui-monospace, Menlo, monospace";
  ctx.fillText(String(yMin.toPrecision(4)), 2, padT + innerH);
  ctx.fillText(String(yMax.toPrecision(4)), 2, padT + 9);
  ctx.textAlign = "left";
  ctx.fillText("step " + String(xs0), padL, h - 3);
  ctx.textAlign = "right";
  ctx.fillText(String(xs1), w - 4, h - 3);
  ctx.textAlign = "left";
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  for (let i = 0; i < pairs.length; i++) {
    const x = xToPx(pairs[i].s);
    const y = yToPx(pairs[i].v);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

/**
 * @param {any} data stream.json payload (may include `metrics_points` from viewer_server)
 */
function buildMetricsViewFromStreamData(data) {
  const pts = (data && data.metrics_points) || [];
  return {
    points: pts,
    total_rows: data.metrics_total_rows != null ? data.metrics_total_rows : pts.length,
    n: pts.length,
    path: data.metrics_path || "",
    error: data.metrics_error || "",
    fromStream: true,
  };
}

async function loadAndDrawMetrics() {
  const se = state.session;
  if (!se || ! $("showMetricsCharts")?.checked) return;
  const status = $("metricsChartStatus");
  if (status) status.textContent = "Loading…";
  if (state.metricsLoading) return;
  state.metricsLoading = true;
  try {
    let m;
    if (state.lastStream && state.lastStream.metrics_points && state.lastStream.metrics_points.length) {
      m = buildMetricsViewFromStreamData(state.lastStream);
    } else {
      try {
        m = await fetchJson(apiUrl("/api/metrics?session=" + encodeURIComponent(se)));
        m = { points: m.points || [], total_rows: m.total_rows, n: m.n, path: m.path, error: m.error || "" };
      } catch (e) {
        try {
          const sd = await fetchJson(
            apiUrl("/api/stream?session=" + encodeURIComponent(se) + "&stream_metrics=1&stream_metrics_max=20000")
          );
          if (state.lastStream) {
            Object.assign(state.lastStream, sd);
          } else {
            state.lastStream = sd;
          }
          m = buildMetricsViewFromStreamData(sd);
          if (!m.points || !m.points.length) {
            throw e;
          }
        } catch (e2) {
          throw e;
        }
      }
    }
    if (!m.points) {
      m = { points: [], total_rows: 0, n: 0, error: m.error || "" };
    }
    const points = m.points;
    const st = [];
    const r = [];
    const l = [];
    for (const p of points) {
      const s = p.global_step;
      if (!Number.isFinite(s)) continue;
      st.push(s);
      r.push(p.reward);
      l.push(p.loss);
    }
    if (status) {
      const err = m.error || "";
      const tr = m.total_rows != null ? m.total_rows : points.length;
      const src = m.fromStream ? " (from stream)" : "";
      status.textContent =
        tr +
        " rows" +
        (points.length < tr ? " (showing last " + points.length + ")" : "") +
        src +
        (err ? " — " + err : "");
    }
    drawMetricLineChart($("chartReward"), st, r, CHART_REWARD);
    drawMetricLineChart($("chartLoss"), st, l, CHART_LOSS);
  } catch (e) {
    if (status) status.textContent = "Error: " + e;
  } finally {
    state.metricsLoading = false;
  }
}

/** Use the vocabulary of an episode, or the standard one. Call before drawing anything of the episode. */
function useTokens(episode) {
  const tokens = (episode && episode.tokens) || state.defaultTokens;
  if (tokens === state.tokens) return;
  state.tokens = tokens;
  buildColorMap();
  renderLegend();
}

function buildColorMap() {
  state.colorById = new Map();
  for (const t of state.tokens) {
    state.colorById.set(t.id, t.rgb);
  }
}

function colorForToken(id) {
  return state.colorById.get(id) || [50, 50, 50];
}

const TOKEN = { IGNORE: 0, EMPTY: 1, TRUE: 2, FALSE: 3, SYNAPSE: 10, OUTPUT: 11 };
const CASES = [["T", "F", TOKEN.TRUE], ["F", "T", TOKEN.TRUE], ["T", "T", TOKEN.FALSE], ["F", "F", TOKEN.FALSE]];

function tokenName(id) {
  const t = state.tokens.find((x) => x.id === id);
  return t ? t.name : String(id);
}

/**
 * The automaton stacks the four input cases vertically, 3 rows apart. Returns the size of one of them, or
 * null for any other grid, which is then drawn in one piece.
 */
function stackedCases(grid) {
  const w = grid[0].length;
  return grid.length === 4 * w + 9 ? { n: w, stride: w + 3 } : null;
}

/** Prepare a canvas for ``cols`` x ``rows`` panels of w x h pixels, at most ``availH`` high if possible. */
function layoutPanels(canvas, cols, rows, w, h, top, availH) {
  const gap = 18;
  const box = canvas.parentElement;
  const availW = box.clientWidth - 18;
  const fitH = (availH - rows * top - (rows - 1) * gap) / (rows * h);
  const px = Math.max(3, Math.floor(Math.min((availW - (cols - 1) * gap) / (cols * w), Math.max(8, fitH), 32)));
  const cssW = cols * w * px + (cols - 1) * gap;
  const cssH = rows * (h * px + top) + (rows - 1) * gap;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  canvas.style.width = cssW + "px"; // the height follows from the aspect ratio
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#0a0b0d";
  ctx.fillRect(0, 0, cssW, cssH);
  const origin = (c) => [(c % cols) * (w * px + gap), Math.floor(c / cols) * (h * px + top + gap) + top];
  return { ctx, px, origin };
}

/** Space above each case: a second line with the counts for runs with particles. */
function titleHeight() {
  return state.tokens.some((t) => t.name.startsWith("PARTICLE")) ? 41 : 24;
}

function caseTitle(ctx, x, y, width, c, grid, start, r0, n) {
  const [a, b, want] = CASES[c];
  ctx.font = "13px ui-monospace, Menlo, monospace";
  const count = carrierCount(grid, r0, n);
  if (count) {
    ctx.fillStyle = "#7d8288";
    ctx.fillText(count, x + 1, y - 7);
    y -= 17; // the title goes above it
  }
  ctx.fillStyle = "#c9ced6";
  ctx.fillText(`A=${a} B=${b}`, x + 1, y - 8);
  let value = null;
  for (let r = 0; r < n; r++) {
    for (let col = 0; col < n; col++) if (start[r0 + r][col] === TOKEN.OUTPUT) value = grid[r0 + r][col];
  }
  if (value === null) return;
  const settled = value === TOKEN.TRUE || value === TOKEN.FALSE;
  const letter = (v) => (v === TOKEN.TRUE ? "T" : "F");
  ctx.textAlign = "right";
  ctx.fillStyle = !settled ? "#7d8288" : value === want ? "#81c995" : "#f28b82";
  ctx.fillText(settled ? `output ${letter(value)} ${value === want ? "\u2713" : "\u2717"}` : `output \u2013 (want ${letter(want)})`, x + width - 1, y - 8);
  ctx.textAlign = "left";
}

/** Truth values and particles in one case, for runs with particles: they must never multiply. */
function carrierCount(grid, r0, n) {
  const particles = new Set(state.tokens.filter((t) => t.name.startsWith("PARTICLE")).map((t) => t.id));
  if (!particles.size) return null;
  let truth = 0;
  let moving = 0;
  for (let r = r0; r < r0 + n; r++) {
    for (const v of grid[r]) {
      truth += v === TOKEN.TRUE || v === TOKEN.FALSE;
      moving += particles.has(v);
    }
  }
  return `truth values ${truth}, particles ${moving}`;
}

/** Pixels that changed in the step that led to frame ``i``: [row, col] in the stacked grid. */
function changedPixels(frames, i) {
  const out = [];
  if (i > 0) {
    frames[i].forEach((row, y) => row.forEach((v, x) => v !== frames[i - 1][y][x] && out.push([y, x])));
  }
  return out;
}

/**
 * Every pixel of the grid in its vocabulary colour, the four input cases as 2 x 2 grids. Pixels updated in
 * the current step have a white frame; ``state.focus`` = [row, col] also gets its 3 x 3 window outlined.
 */
function drawPixels(canvas, frames, i) {
  const grid = frames[i];
  const cases = stackedCases(grid);
  const w = grid[0].length;
  const h = cases ? cases.n : grid.length;
  const below = window.innerHeight - (canvas.parentElement.getBoundingClientRect().top + window.scrollY) - 70;
  const { ctx, px, origin } = layoutPanels(canvas, cases ? 2 : 1, cases ? 2 : 1, w, h, cases ? titleHeight() : 0, below);
  const changed = changedPixels(frames, i);
  const panelOf = (row) => (cases ? Math.floor(row / cases.stride) : 0);
  const at = (row, col) => {
    const c = panelOf(row);
    const [ox, oy] = origin(c);
    return [ox + col * px, oy + (row - (cases ? c * cases.stride : 0)) * px];
  };
  const line = px >= 7 ? 1 : 0;
  for (let c = 0; c < (cases ? 4 : 1); c++) {
    const r0 = cases ? c * cases.stride : 0;
    const [ox, oy] = origin(c);
    if (cases) caseTitle(ctx, ox, oy, w * px, c, grid, frames[0], r0, h);
    ctx.fillStyle = "#2b303b"; // grid lines
    ctx.fillRect(ox, oy, w * px, h * px);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        ctx.fillStyle = rgbCss(colorForToken(grid[r0 + y][x]));
        ctx.fillRect(ox + x * px, oy + y * px, px - line, px - line);
      }
    }
  }
  const frame = (x, y, size, color, width) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.strokeRect(x + width / 2, y + width / 2, size - line - width, size - line - width);
  };
  const thick = Math.max(1, Math.round(px / 8));
  for (const [row, col] of changed) {
    if (cases && row - panelOf(row) * cases.stride >= h) continue;
    frame(...at(row, col), px, "#ffffff", thick);
  }
  if (state.focus) {
    const [x, y] = at(...state.focus);
    frame(x - px, y - px, 3 * px, "#ffd54f", thick);
  }
  state.pick = (mx, my) => {
    for (let c = 0; c < (cases ? 4 : 1); c++) {
      const [ox, oy] = origin(c);
      const x = Math.floor((mx - ox) / px);
      const y = Math.floor((my - oy) / px);
      if (x >= 0 && y >= 0 && x < w && y < h) return [y + (cases ? c * cases.stride : 0), x];
    }
    return null;
  };
  return changed.length;
}

/**
 * Auxiliary view: the same grid as a graph. Blocks of neuron pixels become nodes, synapse pixels edges in
 * the colour of the value they carry; a node shows the share of its pixels that are TRUE / FALSE.
 */
function drawNetwork(canvas, start, grid) {
  const cases = stackedCases(grid);
  if (!cases) return;
  const n = cases.n;
  const { ctx, px, origin } = layoutPanels(canvas, 2, 2, n, n, titleHeight(), window.innerHeight - 120);
  const near = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];
  const carries = (v) => v === TOKEN.TRUE || v === TOKEN.FALSE || tokenName(v).startsWith("PARTICLE");
  const valueColor = (v) => (carries(v) ? rgbCss(colorForToken(v)) : "#6b7280");
  for (let c = 0; c < 4; c++) {
    const r0 = c * cases.stride;
    const [ox, oy] = origin(c);
    const cell = (y, x) => (y < 0 || x < 0 || y >= n || x >= n ? TOKEN.EMPTY : start[r0 + y][x]);
    const mid = (y, x) => [ox + (x + 0.5) * px, oy + (y + 0.5) * px];
    caseTitle(ctx, ox, oy, n * px, c, grid, start, r0, n);
    ctx.fillStyle = "#141821";
    ctx.fillRect(ox, oy, n * px, n * px);
    const nodeAt = new Map();
    const nodes = [];
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const t = cell(y, x);
        if (t === TOKEN.EMPTY || t === TOKEN.SYNAPSE || nodeAt.has(y * n + x)) continue;
        // the two input values belong to the cluster of input pixels around them, each as its own node
        const single = t === TOKEN.TRUE || t === TOKEN.FALSE;
        const node = { token: t, cells: [[y, x]] };
        nodeAt.set(y * n + x, node);
        for (let k = 0; !single && k < node.cells.length; k++) {
          for (const [dy, dx] of near) {
            const [yy, xx] = [node.cells[k][0] + dy, node.cells[k][1] + dx];
            if (cell(yy, xx) !== t || nodeAt.has(yy * n + xx)) continue;
            nodeAt.set(yy * n + xx, node);
            node.cells.push([yy, xx]);
          }
        }
        const mean = (d) => node.cells.reduce((s, p) => s + p[d], 0) / node.cells.length;
        node.center = mid(mean(0), mean(1));
        nodes.push(node);
      }
    }
    ctx.lineCap = "round";
    ctx.lineWidth = Math.max(2, px * 0.28);
    const edge = (y, x, to) => {
      ctx.strokeStyle = valueColor(grid[r0 + y][x]);
      ctx.beginPath();
      ctx.moveTo(...mid(y, x));
      ctx.lineTo(...to);
      ctx.stroke();
    };
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        if (cell(y, x) !== TOKEN.SYNAPSE) continue;
        const touched = new Set();
        for (const [dy, dx] of near) {
          const node = nodeAt.get((y + dy) * n + x + dx);
          if (cell(y + dy, x + dx) !== TOKEN.EMPTY && node) touched.add(node);
          if (cell(y + dy, x + dx) !== TOKEN.SYNAPSE) continue;
          const corner = dy && dx && (cell(y + dy, x) === TOKEN.SYNAPSE || cell(y, x + dx) === TOKEN.SYNAPSE);
          if (!corner) edge(y, x, mid(y + dy / 2, x + dx / 2));
        }
        for (const node of touched) edge(y, x, node.center);
      }
    }
    for (const node of nodes) {
      const single = node.token === TOKEN.TRUE || node.token === TOKEN.FALSE;
      const r = Math.max(0.55 * px, 0.62 * px * Math.sqrt(node.cells.length));
      const [cx, cy] = node.center;
      const values = node.cells.map(([y, x]) => grid[r0 + y][x]);
      let angle = -Math.PI / 2;
      ctx.fillStyle = "#0a0b0d";
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, 2 * Math.PI);
      ctx.fill();
      for (const v of [TOKEN.TRUE, TOKEN.FALSE]) {
        const part = (2 * Math.PI * values.filter((u) => u === v).length) / values.length;
        ctx.fillStyle = valueColor(v);
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.arc(cx, cy, r, angle, angle + part);
        ctx.fill();
        angle += part;
      }
      ctx.strokeStyle = single ? "#c9ced6" : rgbCss(colorForToken(node.token));
      ctx.lineWidth = single ? 1 : Math.max(3, px * 0.25);
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, 2 * Math.PI);
      ctx.stroke();
    }
  }
}

/** Position of a pixel of the stacked grid in words: its case, and row and column within the case. */
function pixelName(row, col) {
  const cases = stackedCases(state.view.frames[0]);
  if (!cases) return `row ${row}, column ${col}`;
  const c = Math.floor(row / cases.stride);
  return `A=${CASES[c][0]} B=${CASES[c][1]}, row ${row - c * cases.stride}, column ${col}`;
}

/** What rule k does, for runs that recorded their updates: [rule, row, col, window] per update. */
function updatesAt(i) {
  const u = state.view.episode && state.view.episode.updates;
  return u && i > 0 ? u[i - 1] || [] : [];
}

/** Pixels a rule writes when it matches around (row, col). */
function writtenPixels(rule, row, col) {
  const out = [];
  rule.output.forEach((line, y) => line.forEach((t, x) => t !== TOKEN.IGNORE && out.push([row + y - 1, col + x - 1])));
  return out;
}

/** The 3 x 3 window after the update. */
function windowAfter(rule, window3) {
  return rule.output.map((line, y) => line.map((t, x) => (t === TOKEN.IGNORE ? window3[3 * y + x] : t)));
}

/** Read-out under the grid for the pixel under the mouse. */
function describePixel(i) {
  const el = $("pixelInfo");
  if (!state.focus) {
    el.textContent = "White frame: updated in this step. Point at a pixel to see its 3\u00d73 window.";
    return;
  }
  const { frames, episode } = state.view;
  const [row, col] = state.focus;
  let text = `${pixelName(row, col)}: ${tokenName(frames[i][row][col])}`;
  let t = i;
  while (t > 0 && frames[t - 1][row][col] === frames[i][row][col]) t--;
  if (t > 0) {
    text += `, was ${tokenName(frames[t - 1][row][col])} until step ${t}`;
    const u = updatesAt(t).find((x) => writtenPixels(episode.rules[x[0]], x[1], x[2]).some(([r, c]) => r === row && c === col));
    if (u) text += `, changed by rule ${u[0] + 1} (${episode.rules[u[0]].name})`;
  }
  el.textContent = text;
}

/** All local updates of the step that led to frame ``i``, grouped by the rule that made them. */
function renderUpdates(i) {
  const host = $("updatesPanel");
  const { frames, episode } = state.view;
  host.hidden = !(episode && episode.updates);
  if (host.hidden) return;
  host.innerHTML = "";
  const head = document.createElement("div");
  head.className = "updates-head";
  const updates = updatesAt(i);
  head.textContent = i === 0 ? "Step 0: the evolved initial grid" : `Step ${i}: ${updates.length} local update${updates.length === 1 ? "" : "s"}`;
  host.appendChild(head);
  if (i === 0) {
    const p = document.createElement("p");
    p.className = "updates-note";
    p.textContent = "All four grids are the same except for the two input values A and B. Each grid starts with just these two truth values. Step forward to see which rule changes which pixel.";
    host.appendChild(p);
  }
  const byRule = new Map();
  for (const u of updates) byRule.set(u[0], [...(byRule.get(u[0]) || []), u]);
  for (const [k, list] of byRule) {
    const rule = episode.rules[k];
    const block = document.createElement("div");
    block.className = "rule-block";
    const name = document.createElement("div");
    name.className = "name";
    name.textContent = `Rule ${k + 1}: ${rule.name}`;
    block.appendChild(name);
    const row = document.createElement("div");
    row.className = "rule-row";
    row.append(mini3(rule.input, true), "\u2192", mini3(rule.output, true));
    block.appendChild(row);
    const items = document.createElement("div");
    items.className = "update-items";
    for (const [, r, c, window3] of list) {
      const item = document.createElement("div");
      item.className = "update-item";
      const before = [window3.slice(0, 3), window3.slice(3, 6), window3.slice(6, 9)];
      item.append(mini3(before), "\u2192", mini3(windowAfter(rule, window3)));
      item.title = pixelName(r, c);
      item.onmouseenter = () => focusPixel([r, c]);
      item.onmouseleave = () => focusPixel(null);
      items.appendChild(item);
    }
    block.appendChild(items);
    host.appendChild(block);
  }
}

function focusPixel(pixel) {
  if (String(pixel) === String(state.focus) || !state.view) return;
  state.focus = pixel;
  const i = +$("timeSlider").value;
  drawPixels($("gridCanvas"), state.view.frames, i);
  describePixel(i);
}

function drawView(i) {
  const { frames } = state.view;
  const grid = frames[i];
  if (!grid || !grid.length) return;
  renderUpdates(i); // first, because the panel takes space from the canvas
  const changed = drawPixels($("gridCanvas"), frames, i);
  describePixel(i);
  const cases = stackedCases(grid);
  $("gridTitle").textContent =
    (cases ? `\u2014 4 cases in parallel, ${cases.n}\u00d7${cases.n} pixels each` : `\u2014 ${grid.length}\u00d7${grid[0].length} pixels`) +
    (frames.length > 1 ? `, ${changed} updated in this step` : "");
  // Neurons with a nucleus and synapses are not single-colour blocks, which is what drawNetwork looks for
  const drawable = cases && !state.tokens.some((t) => t.name === "NUCLEUS");
  $("networkToggle").hidden = !drawable;
  $("networkWrap").hidden = !drawable || !$("showNetwork").checked;
  if (!$("networkWrap").hidden) drawNetwork($("networkCanvas"), frames[0], grid);
  renderCellCounts(grid);
}

/** Per–vocab-token counts for the current frame (left pane). */
function renderCellCounts(grid) {
  const host = $("cellCounts");
  if (!host) return;
  if (!grid || !grid.length || !state.tokens.length) {
    host.textContent = "";
    return;
  }
  const h = grid.length;
  const w = grid[0].length;
  const byId = new Map();
  for (const t of state.tokens) byId.set(t.id, 0);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const id = grid[y][x];
      byId.set(id, (byId.get(id) || 0) + 1);
    }
  }
  host.innerHTML = "";
  const total = h * w;
  const tot = document.createElement("div");
  tot.className = "cell-counts-total";
  tot.textContent = "Total: " + total;
  host.appendChild(tot);
  for (const t of state.tokens) {
    const n = byId.get(t.id) ?? 0;
    const row = document.createElement("div");
    row.className = "count-row";
    const sw = document.createElement("span");
    sw.className = "count-swatch";
    sw.style.background = rgbCss(t.rgb);
    const lab = document.createElement("span");
    lab.className = "count-name";
    lab.textContent = t.name;
    const num = document.createElement("span");
    num.className = "count-n";
    num.textContent = n;
    row.appendChild(sw);
    row.appendChild(lab);
    row.appendChild(num);
    host.appendChild(row);
  }
}

function renderLegend() {
  const leg = $("legend");
  leg.innerHTML = "";
  for (const t of state.tokens) {
    const d = document.createElement("span");
    d.className = "leg";
    const sw = document.createElement("i");
    sw.style.background = rgbCss(t.rgb);
    d.appendChild(sw);
    d.appendChild(document.createTextNode(t.name + " (" + t.id + ")"));
    leg.appendChild(d);
  }
}

function setMeta(html) {
  $("runMeta").innerHTML = html;
}

/**
 * @param {number|string|null|undefined} stage  null/undefined → em dash; stage 0 is valid.
 */
function setCurriculumStageDisplay(stage) {
  const el = $("curriculumStage");
  if (!el) return;
  if (stage == null) {
    el.textContent = "—";
    return;
  }
  if (typeof stage === "number" && Number.isFinite(stage)) {
    el.textContent = "Stage " + stage;
    return;
  }
  const n = Number(stage);
  if (Number.isFinite(n)) {
    el.textContent = "Stage " + n;
  } else {
    el.textContent = String(stage);
  }
}

/** Live stream: prefer top-level ``curriculum_stage`` (see ``viewer_log``), then ``latest_episode.extra``. */
function setCurriculumStageFromStreamData(data) {
  const le = data && data.latest_episode;
  const s = data?.curriculum_stage ?? le?.extra?.curriculum_stage;
  setCurriculumStageDisplay(s);
}

function renderRules(rules, wildcards = false) {
  const host = $("rulesList");
  host.innerHTML = "";
  if (!rules || !rules.length) {
    const p = document.createElement("p");
    p.className = "meta";
    p.textContent = "No rules (grid pretrain or empty rule set).";
    host.appendChild(p);
    return;
  }
  const cap = Math.min(rules.length, 256);
  for (let i = 0; i < cap; i++) {
    const r = rules[i];
    const block = document.createElement("div");
    block.className = "rule-block";
    const name = document.createElement("div");
    name.className = "name";
    name.textContent = (r.name || "rule") + " [" + (i + 1) + "]";
    block.appendChild(name);
    const row = document.createElement("div");
    row.className = "rule-row";
    row.appendChild(mini3(r.input, wildcards));
    row.appendChild(document.createTextNode("→"));
    row.appendChild(mini3(r.output, wildcards));
    block.appendChild(row);
    host.appendChild(block);
  }
  if (rules.length > cap) {
    const p = document.createElement("p");
    p.className = "meta";
    p.textContent = "… and " + (rules.length - cap) + " more (not shown)";
    host.appendChild(p);
  }
}

/** 3 x 3 pixels. With ``wildcards``, IGNORE is drawn as "any token" / "unchanged". */
function mini3(cells, wildcards = false) {
  const w = document.createElement("div");
  w.className = "mini3";
  for (let y = 0; y < 3; y++) {
    for (let x = 0; x < 3; x++) {
      const s = document.createElement("span");
      const id = cells[y][x];
      if (wildcards && id === TOKEN.IGNORE) {
        s.className = "any";
        s.title = "any / unchanged";
      } else {
        s.style.background = rgbCss(colorForToken(id));
        s.title = tokenName(id);
      }
      w.appendChild(s);
    }
  }
  return w;
}

function stopPlay() {
  clearInterval(state.playTimer);
  state.playTimer = null;
  $("playButton").textContent = "Play";
}

function startPlay() {
  $("playButton").textContent = "Pause";
  state.playTimer = setInterval(() => {
    const s = $("timeSlider");
    if (+s.value < +s.max) seek(+s.value + 1);
    if (+s.value >= +s.max) stopPlay();
  }, 400);
}

/** Play from the slider position to the end (from the start if it is already there). */
function togglePlay() {
  if (state.playTimer) {
    stopPlay();
    return;
  }
  const s = $("timeSlider");
  if (+s.max === 0) return;
  if (+s.value >= +s.max) seek(0);
  startPlay();
}

/** Show time step ``i`` of the current view. */
function seek(i) {
  if (!state.view) return;
  const last = state.view.frames.length - 1;
  i = Math.max(0, Math.min(last, i));
  $("timeSlider").value = i;
  $("timeLabel").textContent = i + " / " + last;
  drawView(i);
}

/** One step back or forward by hand. */
function stepBy(d) {
  stopPlay();
  seek(+$("timeSlider").value + d);
}

/** Put frames on screen; more than one frame plays once. */
function setFrames(frames, episode = null) {
  stopPlay();
  if (!frames || !frames.length) return;
  state.view = { frames, episode };
  state.focus = null;
  $("timeSlider").max = frames.length - 1;
  seek(0);
  if (frames.length > 1) startPlay();
}

function clearView() {
  stopPlay();
  state.view = null;
  state.shownKey = null;
  state.lastStream = null;
  const c = $("gridCanvas");
  c.getContext("2d").clearRect(0, 0, c.width, c.height);
  $("timeSlider").max = 0;
  $("timeLabel").textContent = "0 / 0";
  $("gridTitle").textContent = "";
  $("pixelInfo").textContent = "";
  $("updatesPanel").hidden = true;
  $("networkWrap").hidden = true;
  $("cellCounts").textContent = "";
  $("rulesList").innerHTML = "";
  $("episodeSelect").innerHTML = "";
  setCurriculumStageDisplay(null);
  setMeta("");
}

async function loadEpisodes() {
  const se = state.session;
  if (!se) return;
  let cap = 10000;
  try {
    const meta = await fetchJson(apiUrl("/api/meta?session=" + encodeURIComponent(se)));
    if (meta && meta.max_episode_files != null && Number.isFinite(+meta.max_episode_files)) {
      cap = Math.max(1, +meta.max_episode_files);
    }
  } catch (e) {
    /* default cap */
  }
  state.maxEpisodeFiles = cap;
  let m;
  try {
    m = await fetchJson(apiUrl("/api/episodes?session=" + encodeURIComponent(se)));
  } catch (e) {
    if (se === state.session) setMeta(sessionError(e));
    return;
  }
  if (se !== state.session || $("sourceMode").value !== "history") return;
  const items = m.items || [];
  const es = $("episodeSelect");
  es.innerHTML = "";
  for (const it of items.slice(-cap).reverse()) {
    const o = document.createElement("option");
    o.value = it.file;
    o.textContent = "id " + it.id + "  " + (it.phase || "") + "  r=" + (it.reward != null ? it.reward.toFixed(3) : "?");
    es.appendChild(o);
  }
  es.onchange = async () => {
    const file = es.value;
    if (!file) return;
    const ep = await fetchJson(
      apiUrl("/api/episode?session=" + encodeURIComponent(se) + "&file=" + encodeURIComponent(file))
    );
    if (se !== state.session || es.value !== file || $("sourceMode").value !== "history") return;
    setCurriculumStageDisplay(ep?.extra?.curriculum_stage);
    setMeta(
      "phase " +
        (ep.phase || "") +
        "  reward " +
        (ep.reward != null ? ep.reward : "") +
        "  id " +
        ep.id +
        "  frames " +
        (ep.n_frames || (ep.frames && ep.frames.length)) +
        (ep.extra ? "\n" + JSON.stringify(ep.extra) : "")
    );
    useTokens(ep);
    renderRules(ep.rules, !!ep.updates);
    setFrames(ep.frames, ep);
  };
  if (es.options.length) es.dispatchEvent(new Event("change"));
  else setCurriculumStageDisplay(null);
}

function stopPoll() {
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

function sessionError(e) {
  if (e.status === 404) return "Waiting for the first episode of " + state.session + " …";
  return "poll error: " + e;
}

function pickLiveGrid(data) {
  const phase = data.phase;
  const pre = data.pretrain || {};
  const best = pre.best_in_window;
  const useBest = phase === "pretrain_grid" && $("pretrainShowBest")?.checked && best && best.grid;
  if (useBest) return { grid: best.grid, label: "pretrain best-in-window  r=" + (best.reward != null ? best.reward.toFixed(4) : "") };
  const le = data.latest_episode;
  const full = data._fullEpisode;
  if (full && full.frames && full.frames.length) {
    return { grid: full.frames[full.frames.length - 1], frames: full.frames, label: "latest episode" };
  }
  if (le && le.last_frame) {
    return { grid: le.last_frame, label: "latest last_frame (stream)" };
  }
  return { grid: null, label: "" };
}

function applyStreamToUi(data) {
  state.lastStream = data;
  if ($("sourceMode").value === "history") return;
  const le = data.latest_episode;
  if (!le) {
    setCurriculumStageDisplay(null);
    setMeta("waiting for training…");
    return;
  }
  const full = data._fullEpisode;
  const { grid, frames, label } = pickLiveGrid(data);
  if (frames) {
    const key = [state.session, le.file, le.global_step].join("|");
    // Leave the slider alone while the same episode is polled again, and let a playback finish before
    // showing a newer episode.
    if (key === state.shownKey || state.playTimer) return;
    state.shownKey = key;
  } else {
    state.shownKey = null;
  }
  setCurriculumStageFromStreamData(data);
  let meta =
    "global_step " +
    data.global_step +
    "  phase " +
    (data.phase || "") +
    (label ? "  " + label : "") +
    (le.reward != null ? "  ep_reward " + le.reward : "") +
    (le.solved != null ? "  solved " + le.solved : "") +
    (le.file ? "  file " + le.file : "");
  if (data._episodeError) meta += "\nepisode fetch: " + data._episodeError;
  if (le.extra) meta += "\n" + JSON.stringify(le.extra);
  setMeta(meta);
  useTokens(full);
  renderRules(full && full.rules ? full.rules : le.rules, !!(full && full.updates));
  if (frames) setFrames(frames, full);
  else if (grid) setFrames([grid]);
}

async function pollStream() {
  const se = state.session;
  if (!se) {
    setMeta(state.sessions && state.sessions.length ? "Pick a session." : "No runs found yet. Start one with: python evolve.py");
    return;
  }
  try {
    const data = await fetchJson(apiUrl("/api/stream?session=" + encodeURIComponent(se)));
    const le = data.latest_episode;
    if (le && le.file && (le.n_frames || 0) > 1) {
      try {
        const full = await fetchJson(
          apiUrl(
            "/api/episode?session=" +
              encodeURIComponent(se) +
              "&file=" +
              encodeURIComponent(le.file)
          )
        );
        data._fullEpisode = full;
      } catch (e) {
        data._episodeError = String(e);
      }
    }
    if (se !== state.session) return;
    if ($("sourceMode").value === "live") applyStreamToUi(data);
    if ($("sourceMode").value === "live" && $("showMetricsCharts")?.checked) {
      void loadAndDrawMetrics();
    }
  } catch (e) {
    if (se === state.session && $("sourceMode").value === "live") setMeta(sessionError(e));
  }
}

function startPoll() {
  stopPoll();
  if ($("sourceMode").value !== "live") return;
  const ms = +($("pollMs")?.value || 1200);
  state.pollTimer = setInterval(pollStream, Math.max(200, ms));
  pollStream();
}

function onSourceChange() {
  const live = $("sourceMode").value === "live";
  $("historyControls").hidden = live;
  $("liveOptions").style.display = live ? "block" : "none";
  clearView();
  if (live) {
    startPoll();
  } else {
    stopPoll();
    loadEpisodes();
  }
}

function setSession(session) {
  state.session = session;
  $("sessionManual").value = session;
  syncSessionSelect();
  onSourceChange();
  if ($("showMetricsCharts").checked) void loadAndDrawMetrics();
}

/** Select the entry for the current session, which may be given by its name or its full path. */
function syncSessionSelect() {
  const ss = $("sessionSelect");
  const s = (state.sessions || []).find((x) => state.session && (x.session === state.session || x.path === state.session));
  ss.value = s ? s.session : "";
}

/** Keep the session list up to date, so runs started after the page was opened show up. */
async function refreshSessions() {
  let list;
  try {
    list = (await fetchJson(apiUrl("/api/sessions"))).sessions || [];
  } catch (e) {
    return; // server restarting
  }
  const old = new Set((state.sessions || []).map((s) => s.path));
  const isNew = list.length > 0 && !old.has(list[0].path);
  if (!state.sessions || list.map((s) => s.path).join() !== state.sessions.map((s) => s.path).join()) {
    state.sessions = list;
    const ss = $("sessionSelect");
    ss.innerHTML = '<option value="">(pick)</option>';
    for (const s of list) {
      const o = document.createElement("option");
      o.value = s.session;
      o.textContent = s.session;
      if (s.mtime) o.title = new Date(s.mtime * 1000).toISOString();
      ss.appendChild(o);
    }
    syncSessionSelect();
  }
  if (state.followNewest && isNew && ($("sourceMode").value === "live" || !state.session)) setSession(list[0].session);
}

async function init() {
  const sp = new URLSearchParams(location.search);
  const qs = sp.get("session");
  const apiOverride = sp.get("api");
  if (apiOverride) state.apiBase = apiOverride.replace(/\/$/, "");
  if (qs) state.session = qs;
  state.followNewest = !qs;
  const v = await fetchJson(apiUrl("/api/vocab"));
  state.defaultTokens = v.tokens || [];
  useTokens(null);

  $("sessionSelect").onchange = () => {
    state.followNewest = false;
    setSession($("sessionSelect").value);
  };
  $("applySession").onclick = () => {
    const m = $("sessionManual").value.trim();
    if (!m) return;
    state.followNewest = false;
    setSession(m);
  };
  $("sessionManual").onkeydown = (e) => {
    if (e.key === "Enter") $("applySession").click();
  };
  $("sourceMode").onchange = onSourceChange;
  $("playButton").onclick = togglePlay;
  $("timeSlider").onpointerdown = stopPlay; // grabbing it at its current position fires no input event
  $("timeSlider").oninput = () => {
    stopPlay();
    seek(+$("timeSlider").value);
  };
  const metricsCb = $("showMetricsCharts");
  if (metricsCb) {
    metricsCb.onchange = () => {
      const c = metricsCb.checked;
      const wrap = $("metricsChartsWrap");
      if (wrap) wrap.hidden = !c;
      if (c) void loadAndDrawMetrics();
    };
  }
  $("pretrainShowBest").onchange = () => {
    if (state.lastStream) applyStreamToUi(state.lastStream);
  };
  $("pollMs").onchange = startPoll;
  const redraw = () => seek(+$("timeSlider").value);
  $("showNetwork").onchange = redraw;
  window.addEventListener("resize", redraw);
  $("prevStep").onclick = () => stepBy(-1);
  $("nextStep").onclick = () => stepBy(1);
  const canvas = $("gridCanvas");
  canvas.onmousemove = (e) => {
    if (!state.view) return;
    const r = canvas.getBoundingClientRect();
    const zoom = parseFloat(canvas.style.width) / r.width; // the canvas shrinks with its box
    focusPixel(state.pick((e.clientX - r.left) * zoom, (e.clientY - r.top) * zoom));
  };
  canvas.onmouseleave = () => focusPixel(null);

  await refreshSessions(); // opens the newest run unless ?session= names one
  if (qs || !state.session) setSession(state.session);
  setInterval(refreshSessions, 3000);
}

document.addEventListener("DOMContentLoaded", init);
