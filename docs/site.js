// Tokens as in backend/vocabulary.py: ParticleVocabulary, and PerceptronVocabulary from 18 on
const COLOR = ['#1b1e18', '#111', '#4060ff', '#ff3c3c', '#111', '#465482', '#962424', '#804218', '#7a265e', '#58388c',
  '#3e7d23', '#fff028', '#808080', '#fff', '#00e1ff', '#ffa500', '#ff82e1', '#224416'];
COLOR[0] = '#8d97b8';                                       // input place without a value
COLOR.push('#5c1010', '#fff', '#00e1ff', '#78d250', '#ebffe1', '#5ae1cd', '#ff8c28', '#ffebd2', '#82bed7', '#d76969', '#fff0f0', '#5acdeb');
const NEURON = {6: '#b02626', 7: '#961e3e', 8: '#a84216'};   // bodies of the perceptron's neurons
const N = DATA.n, OUT = 11, $ = s => document.querySelector(s);
const token = (g, i) => g.charCodeAt(i) - 97;
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;

function paint(canvas, grid, before, net) {
  const s = 12, c = canvas.getContext('2d');
  if (canvas.width !== N * s) canvas.width = canvas.height = N * s;
  c.fillStyle = '#262a22'; c.fillRect(0, 0, N * s, N * s);
  for (let i = 0; i < N * N; i++) {
    const x = i % N * s, y = Math.floor(i / N) * s;
    const v = token(grid, i);
    c.fillStyle = net && NEURON[v] || COLOR[v]; c.fillRect(x + 1, y + 1, s - 1, s - 1);
    if (before && before[i] !== grid[i] && v >= 13 && v <= 16) {
      c.strokeStyle = '#fff'; c.lineWidth = 1; c.strokeRect(x + .5, y + .5, s, s);
    }
  }
}
function make(parent, tag, cls) { const e = document.createElement(tag); if (cls) e.className = cls; parent.append(e); return e; }

// Buttons that move a slider one step back or forward, placed before the slider's label.
// Returns a function to call after the slider's value or range is set from code.
function stepper(range, unit = 'time step') {
  const box = document.createElement('div'); box.className = 'seg step';
  box.setAttribute('role', 'group'); box.setAttribute('aria-label', `Move by one ${unit}`);
  range.closest('label').before(box);
  const [back, forward] = [['←', 'back', -1], ['→', 'forward', 1]].map(([sign, way, d]) => {
    const b = make(box, 'button'); b.textContent = sign; b.title = `One ${unit} ${way}`; b.setAttribute('aria-label', b.title);
    b.onclick = () => { range.value = +range.value + d; range.dispatchEvent(new Event('input')); refresh(); };
    return b;
  });
  function refresh() {
    back.setAttribute('aria-disabled', +range.value <= +range.min); forward.setAttribute('aria-disabled', +range.value >= +range.max);
  }
  refresh();
  return refresh;
}

// ---- players: a set of solutions, each run on the four input cases
const CASES = [['true', 'false', 2], ['false', 'true', 2], ['true', 'true', 3], ['false', 'false', 3]];
function player(root, net) {
  const get = s => root.querySelector(s), buttons = root.querySelectorAll('[data-run]');
  const boxes = CASES.map(([a, b, want]) => {
    const box = make(get('.cases'), 'div', 'case'), p = make(box, 'p');
    make(p, 'span').textContent = `A ${a}, B ${b}`;
    const canvas = document.createElement('canvas');
    canvas.setAttribute('role', 'img'); canvas.setAttribute('aria-label', `Grid for A ${a}, B ${b}`);
    const result = make(p, 'span'); box.append(canvas);
    return {canvas, result, want};
  });
  const refresh = stepper(get('.scrub input'));
  let run = buttons[0].dataset.run, t = 0, playing = !still, seen = true, timer;
  function show() {
    const frames = DATA[run], out = [...frames[0][0]].findIndex((_, i) => token(frames[0][0], i) === OUT);
    boxes.forEach((b, c) => {
      paint(b.canvas, frames[t][c], t ? frames[t - 1][c] : null, net);
      const v = token(frames[t][c], out), name = b.want === 2 ? 'true' : 'false', done = v === b.want;
      b.result.textContent = done ? `${name} ✓` : `should be ${name}`;
      b.result.className = done ? 'ok' : 'want';
    });
    get('.scrub input').max = frames.length - 1; get('.scrub input').value = t; refresh();
    get('output').textContent = `step ${t} of ${frames.length - 1}`;
    get('.play').textContent = playing ? 'Pause' : 'Play';
  }
  function tick() {
    clearTimeout(timer);
    if (!playing || !seen) return;
    const last = DATA[run].length - 1;
    timer = setTimeout(() => { t = t === last ? 0 : t + 1; show(); tick(); }, t === last ? 2600 : t === 0 ? 900 : net ? 160 : 240);
  }
  buttons.forEach(b => b.onclick = () => {
    run = b.dataset.run; t = 0;
    buttons.forEach(o => o.setAttribute('aria-pressed', o === b));
    show(); tick();
  });
  get('.play').onclick = () => { playing = !playing; if (playing && t === DATA[run].length - 1) t = 0; show(); tick(); };
  get('.scrub input').oninput = e => { playing = false; t = +e.target.value; show(); tick(); };
  new IntersectionObserver(e => { seen = e.at(-1).isIntersecting; tick(); }).observe(root);   // runs only while visible
  show(); tick();
}
DATA.paint.runs.forEach((d, i) => {
  const b = make($('#watchpaint .seg'), 'button'); b.textContent = `Grid ${d.s.toUpperCase()}`; b.dataset.run = `painted${d.s}`; b.setAttribute('aria-pressed', !i);
});
player($('#watchpaint'), true); player($('#watch'), false); player($('#watchnet'), true);

// ---- evolved solutions
const KIND = {content: 'the answer is in what the merged particle is', place: 'the answer is in where or when the particles meet'};
const tiles = DATA.gallery.map(d => {
  const c = make($('#gallery'), 'canvas'); paint(c, d.g); c.title = `Attempt ${d.s}: ${KIND[d.k]}`;
  c.setAttribute('role', 'img'); c.setAttribute('aria-label', c.title); return [c, d.k];
});
document.querySelectorAll('[data-kind]').forEach(b => b.onclick = () => {
  const on = b.getAttribute('aria-pressed') !== 'true';
  document.querySelectorAll('[data-kind]').forEach(o => o.setAttribute('aria-pressed', on && o === b));
  tiles.forEach(([c, k]) => c.classList.toggle('dim', on && k !== b.dataset.kind));
});

// ---- learning curve with the grid drawn at each point
const LOG = DATA.log.map(d => {
  const sum = d.t.reduce((a, b) => a + b);
  return {...d, mean: d.t.reduce((a, b, i) => a + b * i, 0) / 4 / sum * 100, all: d.t[4] / sum * 100};
});
const small = innerWidth < 620;                             // same text size, fewer units across
const W = small ? 360 : 560, H = small ? 300 : 340, L = 44, R = 8, T = small ? 52 : 30, B = 44, last = LOG.at(-1).e;
const X = e => L + e / last * (W - L - R), Y = v => H - B - v / 100 * (H - T - B);
const line = k => LOG.map((d, i) => `${i ? 'L' : 'M'}${X(d.e).toFixed(1)} ${Y(d[k]).toFixed(1)}`).join('');
$('#chart').innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="slider" tabindex="0" aria-label="Learning curve: episodes played" aria-valuemin="0" aria-valuemax="${LOG.length - 1}">
  ${[0, 20, 40, 60, 80, 100].map(v => `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--${v ? 'grid' : 'line'})"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end" font-size="13" fill="var(--soft)">${v}%</text>`).join('')}
  ${[0, 40, 80, 120, 160].map(v => `<text x="${X(v * 1000)}" y="${H - B + 19}" text-anchor="middle" font-size="13" fill="var(--soft)">${v}k</text>`).join('')}
  <text x="${(L + W - R) / 2}" y="${H - 5}" text-anchor="middle" font-size="13" fill="var(--soft)">Episodes played</text>
  <g font-size="14" fill="var(--ink)"><line x1="${L}" x2="${L + 20}" y1="10" y2="10" stroke="var(--s1)" stroke-width="2.5"/><text x="${L + 27}" y="15">Correct cases, average</text>
  <g transform="translate(${small ? '0 20' : '200 0'})"><line x1="${L}" x2="${L + 20}" y1="10" y2="10" stroke="var(--s2)" stroke-width="2.5"/><text x="${L + 27}" y="15">Episodes that solve all four cases</text></g></g>
  <path d="${line('mean')}" fill="none" stroke="var(--s1)" stroke-width="2.2"/><path d="${line('all')}" fill="none" stroke="var(--s2)" stroke-width="2.2"/>
  <g id="mark"><line y1="${T}" y2="${H - B}" stroke="var(--ink)"/><circle r="5" fill="var(--s1)" stroke="var(--bg)" stroke-width="2"/><circle r="5" fill="var(--s2)" stroke="var(--bg)" stroke-width="2"/></g>
  <rect x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="transparent"/></svg>`;
const svg = $('#chart svg'), mark = $('#mark'), dots = mark.querySelectorAll('circle');
let at = LOG.length - 1;
function point(i) {
  at = Math.max(0, Math.min(LOG.length - 1, i));
  const d = LOG[at], x = X(d.e);
  mark.children[0].setAttribute('x1', x); mark.children[0].setAttribute('x2', x);
  dots[0].setAttribute('cx', x); dots[0].setAttribute('cy', Y(d.mean)); dots[1].setAttribute('cx', x); dots[1].setAttribute('cy', Y(d.all));
  paint($('#nowgrid'), d.g);
  const text = `After ${d.e.toLocaleString('en-US')} episodes`;
  $('#nowtext').innerHTML = `<b>${text}</b><br>This grid: ${d.c} of 4 cases right<br>Average: ${d.mean.toFixed(1)}% of cases<br>All four right: ${d.all.toFixed(1)}% of episodes`;
  svg.setAttribute('aria-valuenow', at); svg.setAttribute('aria-valuetext', text);
}
const seek = e => {
  const r = svg.getBoundingClientRect(), e0 = ((e.clientX - r.left) / r.width * W - L) / (W - L - R) * last;
  point(LOG.reduce((b, d, i) => Math.abs(d.e - e0) < Math.abs(LOG[b].e - e0) ? i : b, 0));
};
svg.addEventListener('pointermove', e => { if (e.pointerType === 'mouse' || e.buttons) seek(e); });
svg.addEventListener('pointerdown', seek);
svg.addEventListener('keydown', e => {
  const go = {ArrowLeft: at - 1, ArrowDown: at - 1, ArrowRight: at + 1, ArrowUp: at + 1, Home: 0, End: LOG.length - 1}[e.key];
  if (go !== undefined) { e.preventDefault(); point(go); }
});
point(at);

// ---- two rows of four grids: first episodes, and what comes later
function stage(root, title, right, grid, net) {
  const box = make(root, 'div'), p = make(box, 'p');
  p.append(title); make(p, 'br'); make(p, 'span').textContent = `${right} of 4 right`;
  const c = make(box, 'canvas'); paint(c, grid, null, net); c.setAttribute('role', 'img'); c.setAttribute('aria-label', p.textContent);
}
const third = Math.floor(LOG.length / 3), late = Math.floor(2 * LOG.length / 3), k = e => `${Math.round(e / 1000)}k`;
[...DATA.first, LOG[0], LOG[third], LOG[late], LOG.at(-1)].forEach((d, i) =>
  stage($('#stages'), `Step ${i < 4 ? d.e : k(d.e)}`, d.c, d.g));
for (const name of ['strict', 'relaxed']) {
  DATA.net[name].first.forEach(d => stage($(`#${name}`), `Step ${d.e}`, d.c, d.g, true));
  DATA.net[name].runs.forEach(d => stage($(`#${name}`), `Run ${d.s}, step ${k(d.e)}`, 4, d.g, true));
}

{
  const {first, runs, way} = DATA.paint;
  first.forEach(d => stage($('#paintstages'), `Grid ${d.e}`, d.c, d.g, true));
  runs.forEach(d => stage($('#paintstages'), `Grid ${d.s.toUpperCase()}, trained`, 4, d.g, true));

  // the grids of one run, in the order in which they were painted
  const range = $('#way input');
  range.max = way.length - 1;
  const refresh = stepper(range, 'learning step');
  range.oninput = () => {
    const d = way[range.value], text = `Grid number ${d.e.toLocaleString('en-US')}`;
    paint($('#waygrid'), d.g, null, true);
    $('#waytext').innerHTML = `<b>${text}</b><br>This grid: ${d.c} of 4 cases right<br>Complete neurons, average: ${d.n.toFixed(1)} of 6<br>Grids that compute XOR: ${d.x.toFixed(1)}%`;
    range.setAttribute('aria-valuetext', text); refresh();
  };
  range.oninput();
}

// ---- the page as a run: a particle goes down the axon as you scroll, and the output is read at the end
const axon = $('#axon');
function drawAxon() {
  if (!axon.offsetParent && getComputedStyle(axon).display === 'none') return;
  const s = 12, h = innerHeight, r = devicePixelRatio || 1, rows = Math.floor(h / s), c = axon.getContext('2d');
  axon.width = 48 * r; axon.height = h * r; c.scale(r, r);
  const max = document.documentElement.scrollHeight - h, f = max > 0 ? Math.min(1, scrollY / max) : 0;
  const px = (x, y, col) => { c.fillStyle = col; c.fillRect(x * s + 1, y * s + 1, s - 1, s - 1); };
  const path = [], meet = 7;
  for (let y = 2; y <= rows - 3; y++) path.push(y);
  const pos = Math.round(f * (path.length - 1)), col = y => y < meet ? Math.max(0, y - meet + 2) : 1;
  path.forEach(y => { px(col(y), y, COLOR[10]); if (y < meet) px(2 + Math.min(1, meet - 1 - y), y, COLOR[10]); });
  px(0, 1, COLOR[2]); px(3, 1, COLOR[3]);
  const y = path[pos], done = f > .995;
  px(1, rows - 2, done ? COLOR[2] : COLOR[OUT]);
  if (!done) { px(col(y), y, y < meet ? '#fff' : COLOR[14]); if (y < meet) px(2 + Math.min(1, meet - 1 - y), y, COLOR[15]); }
}
addEventListener('scroll', () => requestAnimationFrame(drawAxon), {passive: true});
addEventListener('resize', drawAxon); drawAxon();
