// The formal drawings of the pages in method/. Every element says what it shows with a data attribute:
//   data-rules="kinds|circuits|pixels"   windows before and after, from the code         data-win="in>out"  one window, tokens as letters
//   data-tokens="bcd..."                 a vocabulary with its symbols                    data-moves          the eight directions
//   data-changes="circuits|pixels|formal" what a mutation does to a solution              data-fixed="..."    what is given on the grid
//   data-episode="blank|strict|painter"  a trained network's episode, one action at a time
//   data-crop="episode from to radius"   the grid around the pen before and after some decisions
//   data-frames="neuron|fork"            a small run, all steps side by side              data-net="..."      wiring of a found perceptron
//   data-arch="blank|perceptron|painter" the learning network
// The data is in formal.js (paper/analysis/site_formal.py) and early.js. Tokens are letters, 'a' + token, as everywhere on the site.

// ---- tokens: symbol, name; the second list is for the perceptron's physics
const TOKENS = {a: ['∗', 'IGNORE'], b: ['∅', 'EMPTY'], c: ['T', 'TRUE'], d: ['F', 'FALSE'], e: ['M', 'INTERMEDIATE_TRUTH_VALUE'], f: ['I', 'INPUT_NEURON'], g: ['H₁', 'HIDDEN_NEURON_1'], h: ['H₂', 'HIDDEN_NEURON_2'],
  i: ['H₃', 'HIDDEN_NEURON_3'], j: ['H₄', 'HIDDEN_NEURON_4'], k: ['X', 'SYNAPSE (axon)'], l: ['O', 'OUTPUT_NEURON'], m: ['W', 'VERTICAL_BOUNDARY'], n: ['P₁', 'PARTICLE_1'], o: ['P₂', 'PARTICLE_2'],
  p: ['P₃', 'PARTICLE_3'], q: ['P₄', 'PARTICLE_4'], r: ['X′', 'SYNAPSE_RECOVERING'], s: ['N', 'NUCLEUS'], t: ['N⁺', 'NUCLEUS, fires excited'], u: ['N⁻', 'NUCLEUS, fires quiet'], v: ['E', 'EXCITING'],
  w: ['E⁺', 'EXCITING, holds +'], x: ['E⁻', 'EXCITING, holds −'], y: ['V', 'INHIBITING'], z: ['V⁺', 'INHIBITING, holds +'], '{': ['V⁻', 'INHIBITING, holds −'], '|': ['K', 'HILLOCK'], '}': ['K⁺', 'HILLOCK, sends +'], '~': ['K⁻', 'HILLOCK, sends −']};
const NET_TOKENS = {...TOKENS, g: ['H₁', 'neuron body, type 1'], h: ['H₂', 'neuron body, type 2'], i: ['H₃', 'neuron body, type 3'], n: ['+', 'PARTICLE_1, excited'], o: ['−', 'PARTICLE_2, quiet'], f: ['I', 'INPUT_NEURON (marker)']};
const colorOf = (t, net) => { const v = t.charCodeAt(0) - 97; return net && NEURON[v] || COLOR[v]; };
const inkOn = c => {                                        // black or white, whichever reads better
  const h = c.length < 5 ? [...c.slice(1)].map(x => x + x) : c.slice(1).match(/../g), [r, g, b] = h.map(x => (parseInt(x, 16) / 255) ** 2.2);
  return .2126 * r + .7152 * g + .0722 * b > .2 ? '#111' : '#fff';
};
const signed = v => v < 0 ? `−${-v}` : `${v}`;
const svg = (w, h, inside, label, cls = '') => `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" class="${cls}" role="img" aria-label="${label}">${inside}</svg>`;

// ---- a window of tokens as a picture; 'a' = any token before, unchanged after
function cells(text, net, s = 26, x0 = 0, y0 = 0) {
  const n = Math.sqrt(text.length);
  return [...text].map((t, i) => {
    const x = x0 + i % n * s, y = y0 + Math.floor(i / n) * s;
    if (t === 'a') return `<rect x="${x + .5}" y="${y + .5}" width="${s - 1}" height="${s - 1}" fill="var(--panel)" stroke="var(--line)"/><circle cx="${x + s / 2}" cy="${y + s / 2}" r="1.6" fill="var(--soft)"/>`;
    const c = colorOf(t, net), [sign] = (net ? NET_TOKENS : TOKENS)[t];
    return `<rect x="${x + .5}" y="${y + .5}" width="${s - 1}" height="${s - 1}" fill="${c}" stroke="var(--line)"/>`
      + `<text x="${x + s / 2}" y="${y + s / 2 + 4.5}" text-anchor="middle" font-size="13" fill="${inkOn(c)}">${sign}</text>`;
  }).join('');
}
const ARROW = (x, y) => `<path d="M${x} ${y}h16m-6 -5l6 5l-6 5" fill="none" stroke="var(--ink)" stroke-width="1.6"/>`;
const spoken = (t, net) => [...t].map(c => c === 'a' ? 'any' : (net ? NET_TOKENS : TOKENS)[c][0]).join(' ');
function windowPair(before, after, net) {
  const w = Math.sqrt(before.length) * 26;
  return svg(2 * w + 28, w, cells(before, net) + ARROW(w + 6, w / 2) + cells(after, net, 26, w + 28), `Before: ${spoken(before, net)}. After: ${spoken(after, net)}.`, 'win');
}
document.querySelectorAll('[data-win]').forEach(e => {
  const [before, after] = e.dataset.win.split('>');
  e.insertAdjacentHTML('afterbegin', after ? windowPair(before, after, 'net' in e.dataset) : svg(Math.sqrt(before.length) * 26, Math.sqrt(before.length) * 26, cells(before, 'net' in e.dataset), spoken(before, 'net' in e.dataset), 'win'));
});

const centre = t => 'aaaa' + t + 'aaaa';
const KINDS = {EMIT: 'a truth value leaves its input', MOVE: 'a particle moves on', REACT: 'becomes another beside a neuron', MERGE: 'two become one beside a neuron', WAIT: 'stays beside a neuron',
  READ: 'arrives and is read out', RECOVER: 'the axon recovers'};
const RULES = {
  kinds: () => FORMAL.kinds.map(k => [k.p, k.o, `<b>${k.k}</b> ${KINDS[k.k]}`]),
  circuits: () => DATA.circuits.rules.map(([a, b]) => [a, centre(b), '']),
  pixels: () => DATA.pixels.rules.map(([a, b]) => [a, centre(b), '']),
};
document.querySelectorAll('[data-rules]').forEach(e => {
  RULES[e.dataset.rules]().forEach(([a, b, name]) => { make(e, 'div').innerHTML = windowPair(a, b) + (name ? `<p>${name}</p>` : ''); });
});

document.querySelectorAll('[data-tokens]').forEach(e => {
  const net = 'net' in e.dataset;
  e.innerHTML = [...e.dataset.tokens].map(t => {
    const c = colorOf(t, net), [sign, name] = (net ? NET_TOKENS : TOKENS)[t];
    return `<li><span style="background:${c};color:${inkOn(c)}">${sign}</span>${name}</li>`;
  }).join('');
});

// ---- the eight directions, as a pen or a particle sees them
const DIR = [[-1, 0, '↑'], [-1, 1, '↗'], [0, 1, '→'], [1, 1, '↘'], [1, 0, '↓'], [1, -1, '↙'], [0, -1, '←'], [-1, -1, '↖']];
document.querySelectorAll('[data-moves]').forEach(e => {
  const s = 74;
  e.insertAdjacentHTML('afterbegin', svg(3 * s, 3 * s, `<rect x="${s}" y="${s}" width="${s}" height="${s}" fill="var(--ink)"/><text x="${1.5 * s}" y="${1.5 * s + 5}" text-anchor="middle" font-size="15" fill="var(--bg)">pen at p</text>`
    + DIR.map(([dy, dx, a], d) => {
      const x = (1 + dx) * s, y = (1 + dy) * s;
      return `<rect x="${x + .5}" y="${y + .5}" width="${s - 1}" height="${s - 1}" fill="var(--panel)" stroke="var(--line)"/><text x="${x + s / 2}" y="${y + 24}" text-anchor="middle" font-size="17" fill="var(--ink)">${a}</text>
        <text x="${x + s / 2}" y="${y + 42}" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ink)">d = ${d}</text><text x="${x + s / 2}" y="${y + 59}" text-anchor="middle" font-size="13" fill="var(--soft)">(${signed(dy)}, ${signed(dx)})</text>`;
    }).join(''), 'The eight directions d = 0 to 7, clockwise from above, with their steps in row and column'));
});

// ---- grids before and after, with a frame around every pixel that changed
function framed(grid, old, net, pen, view) {                // view = [row, column, radius] cuts out a part
  const canvas = document.createElement('canvas'), n = Math.sqrt(grid.length);
  paint(canvas, grid, null, net);
  const c = canvas.getContext('2d'), s = 12;
  const frame = (y, x, color, w) => { c.strokeStyle = color; c.lineWidth = w; c.strokeRect(x * s + .5, y * s + .5, s, s); };
  if (old) for (let i = 0; i < n * n; i++) if (grid[i] !== old[i]) frame(Math.floor(i / n), i % n, '#fff', 1);
  if (pen) { frame(...pen, '#111', 5); frame(...pen, '#ffd400', 2.5); }
  if (!view) return canvas;
  const cut = document.createElement('canvas'), [y, x, r] = view; cut.width = cut.height = (2 * r + 1) * s;
  cut.getContext('2d').drawImage(canvas, -(x - r) * s, -(y - r) * s);
  return cut;
}
function pair(root, a, b, text, net, pens = [], view) {
  const box = make(root, 'figure'), row = make(box, 'div', 'pair');
  const [first, second] = [framed(a, null, net, pens[0], view), framed(b, a, net, pens[1], view)];
  first.setAttribute('role', 'img'); first.setAttribute('aria-label', 'Before'); second.setAttribute('role', 'img'); second.setAttribute('aria-label', 'After');
  row.append(first); make(row, 'span').textContent = '→'; row.append(second);
  if (text) make(box, 'figcaption').innerHTML = text;
}
document.querySelectorAll('[data-changes]').forEach(e => {
  const from = e.dataset.changes === 'formal' ? FORMAL : DATA[e.dataset.changes];
  Object.entries(from.moves).forEach(([name, [a, b]]) => pair(e, a, b, name));
});

// ---- episodes of a trained network
const PAINT_DIR = [7, 0, 1, 6, 2, 5, 4, 3].map(d => DIR[d]);   // the painter numbers its moves row by row
const SIDES = ['above', 'to the right of', 'below', 'to the left of'], TRUTH = ['TRUE', 'FALSE'], SIGNS = ['+', '−'];
const at = ([y, x]) => `(${y}, ${x})`;
const move = (d, pen) => `p ← p + (${signed(DIR[d][0])}, ${signed(DIR[d][1])}) = ${at([pen[0] + DIR[d][0], pen[1] + DIR[d][1]])}`;
const SITUATION = i => i < 4 ? `P${i + 1} at the output` : i < 68 ? `P${(i - 4 >> 4) + 1} meets P${((i - 4 >> 2) & 3) + 1} beside H${(i - 4 & 3) + 1}` : i < 84 ? `P${(i - 68 >> 2) + 1} beside H${(i - 68 & 3) + 1}` : i < 88 ? `P${i - 83} on a free axon` : `${TRUTH[i - 88]} at its input`;
const EPISODES = {
  blank: () => {                                            // see _grow and _legislate in backend/neural/rl.py
    const {steps, laws, final} = FORMAL.blank, names = ['pen: move, neuron or finish', 'neuron type', 'law at an input', 'law at the output', 'law for a meeting', 'law beside a neuron', 'law on a free axon', 'turn of a law'];
    let law = 0;
    return steps.map(([head, a, p, allowed, pen, grid], i) => {
      let what, does;
      if (head === 0) [what, does] = a < 8 ? [`move ${DIR[a][2]}`, `${move(a, pen)}, g(p) ← X`] : a === 16 ? ['finish', 'g(p) ← O'] : [`neuron on side ${DIR[a - 8][2]}`, 'its type is the next decision'];
      else if (head === 1) [what, does] = [`type H${a + 1}`, `stamp H${a + 1} beside p`];
      else {
        const s = SITUATION(laws[law++][0]);
        what = head === 7 ? `first direction ${DIR[a % 8][2]}, then ${a < 8 ? 'clockwise' : 'anticlockwise'}` : head === 2 ? `becomes P${a + 1}` : head === 3 ? ['nothing', 'read as TRUE', 'read as FALSE'][a] : head === 4 ? (a ? `merge into P${a}` : 'nothing')
          : head === 5 ? (a < 2 ? ['nothing', 'wait'][a] : `becomes P${a - 1}`) : ['stay', 'move on'][a];
        does = `new law for “${s}”`;
      }
      return {grid, next: i + 1 < steps.length ? steps[i + 1][5] : final, pen, name: names[head], what, does, p, allowed, options: [17, 4, 4, 3, 5, 6, 2, 16][head]};
    });
  },
  strict: () => {                                           // see play and _axon in backend/neural/perceptron.py
    const {steps, final} = FORMAL.strict, names = ['place: row', 'place: column', 'place: type', 'start of the axon', 'grow, branch or finish', 'sign of the synapse', 'law λ', 'law θ', 'law ω'];
    let last = 0, row = 0, laws = [6, 7, 8].map(h => 0);
    return steps.map(([head, a, p, allowed, pen, grid], i) => {
      if (head === 0) row = a;
      const [what, does] = [() => [`row ${a}`, 'the nucleus gets this row'], () => [`column ${a}`, `nucleus at ${at([row, a])}`], () => [`type ${a + 1}`, `stamp a neuron with body H${a + 1}`],
        () => [`axon leaves ${SIDES[a]} the nucleus`, 'g ← K, then X beside it'], () => a < 8 ? [`grow ${DIR[a][2]}`, `${move(a, pen)}, g(p) ← X`] : a === 8 ? ['branch', 'keep p for a second branch'] : ['finish', 'g(p) ← O'],
        () => [a ? 'inhibiting' : 'exciting', `synapse: g ← ${a ? 'V' : 'E'}, weight ${a ? '−1' : '+1'}`], () => [`${TRUTH[laws[0]]} becomes ${SIGNS[a]}`, `λ${TRUTH[laws[0]++][0]} = ${SIGNS[a]}`],
        () => [`threshold ${a} for type ${laws[1] + 1}`, `θ${++laws[1]} = ${a}`], () => [`${SIGNS[laws[2]]} is read as ${TRUTH[a]}`, `ω(${SIGNS[laws[2]++]}) = ${TRUTH[a]}`]][head]();
      return {grid, next: i + 1 < steps.length ? steps[i + 1][5] : final, pen: head === 4 || head === 5 ? pen : null, name: names[head], what, does, p, allowed, options: [24, 24, 3, 4, 10, 2, 2, 3, 2][head]};
    });
  },
  painter: () => {                                          // see paint in backend/neural/painter.py
    const {steps, start} = FORMAL.painter, n = 24, names = ['paint or keep', 'move, jump or stay', 'jump: row', 'jump: column'], fixed = [[2, 6], [2, 17], [21, 12]].map(([y, x]) => y * n + x);
    let grid = 'b'.repeat(n * n), pen = start, row = 0, score = 0;
    const put = (i, t) => grid = grid.slice(0, i) + t + grid.slice(i + 1);
    put(fixed[0], 'a'); put(fixed[1], 'a'); put(fixed[2], 'l');
    return steps.map(([head, a, p, r]) => {
      const before = grid, was = pen, i = pen[0] * n + pen[1], keep = a === 10 || fixed.includes(i);
      let what, does;
      if (head === 0) {
        const t = a < 10 ? FORMAL.palette[a] : null;
        [what, does] = [a === 10 ? 'keep' : `paint ${NET_TOKENS[t][0]}`, keep ? 'g stays as it is' : `g(p) ← ${NET_TOKENS[t][0]}`];
        if (!keep) put(i, t);
      } else if (head === 1) {
        if (a < 8) { pen = [0, 1].map(k => Math.min(n - 1, Math.max(0, pen[k] + PAINT_DIR[a][k]))); [what, does] = [`move ${PAINT_DIR[a][2]}`, `p ← ${at(pen)}`]; }
        else [what, does] = a === 8 ? ['jump', 'row and column come next'] : ['stay', 'p stays'];
      } else if (head === 2) { row = a; [what, does] = [`row ${a}`, 'of the place to jump to']; }
      else if (head === 3) { pen = [row, a]; [what, does] = [`column ${a}`, `p ← ${at(pen)}`]; }
      else { const l = head - 4; [what, does] = l < 2 ? [`${TRUTH[l]} becomes ${SIGNS[a]}`, `λ${TRUTH[l][0]} = ${SIGNS[a]}`] : l < 5 ? [`threshold ${a} for type ${l - 1}`, `θ${l - 1} = ${a}`] : [`${SIGNS[l - 5]} is read as ${TRUTH[a]}`, `ω(${SIGNS[l - 5]}) = ${TRUTH[a]}`]; }
      score += r;
      return {grid: before, next: grid, pen: head < 4 ? was : null, after: head < 4 ? pen : null, name: names[head] || `law ${head < 6 ? 'λ' : head < 9 ? 'θ' : 'ω'}`, what, does, p, allowed: null, options: [11, 10, 24, 24, 2, 2, 3, 3, 3, 2, 2][head], r, score};
    });
  },
};
const inputs = g => [54, 65].reduce((s, i) => s[i] === 'b' ? s.slice(0, i) + 'a' + s.slice(i + 1) : s, g);   // where the truth values go
const episodes = {}, episode = name => episodes[name] ||= EPISODES[name]().map(s => ({...s, grid: inputs(s.grid), next: inputs(s.next)}));
document.querySelectorAll('[data-episode]').forEach(root => {
  const name = root.dataset.episode, S = episode(name), net = name !== 'blank', scored = S[0].r !== undefined;
  root.innerHTML = `<div class="bar"><label class="scrub"><span class="sr">Decision</span><input type="range" min="0" max="${S.length - 1}" value="${root.dataset.start || 0}"></label><output></output></div>
    <div class="act"><div class="see"></div><dl aria-live="polite"></dl></div>`;
  const range = root.querySelector('input'), refresh = stepper(range, 'decision'), see = root.querySelector('.see'), list = root.querySelector('dl');
  const W = 300, H = 74, top = scored ? Math.max(...S.map(s => s.score)) : 0;
  function show() {
    const t = +range.value, s = S[t];
    see.replaceChildren(framed(s.next, s.grid, net, s.after === undefined ? s.pen : s.after));
    see.firstChild.setAttribute('role', 'img'); see.firstChild.setAttribute('aria-label', `Grid after decision ${t + 1}`);
    root.querySelector('output').textContent = `t = ${t + 1} of ${S.length}`;
    list.innerHTML = `<dt>Decision</dt><dd>${s.name}, ${s.options} options${s.allowed && s.allowed < s.options ? `, ${s.allowed} allowed here` : ''}</dd>${s.pen ? `<dt>Pen</dt><dd>p = ${at(s.pen)}</dd>` : ''}
      <dt>Action a<sub>t</sub></dt><dd><b>${s.what}</b></dd><dt>Effect</dt><dd>${s.does}</dd>
      <dt>π(a<sub>t</sub> | s<sub>t</sub>)</dt><dd>${s.p.toFixed(2)}<i class="meter"><i style="width:${100 * s.p}%"></i></i></dd>`
      + (scored ? `<dt>Reward r<sub>t</sub></dt><dd>${s.r > 0 ? '+' : ''}${signed(+s.r.toFixed(2))}</dd><dt>Score S</dt><dd>${signed(+s.score.toFixed(1))}<svg viewBox="0 0 ${W} ${H}" aria-hidden="true"><path d="M${S.map((d, i) => `${(i / (S.length - 1) * W).toFixed(1)} ${(H - 6 - Math.max(0, d.score) / top * (H - 12)).toFixed(1)}`).join('L')}" fill="none" stroke="var(--s1)" stroke-width="2"/>
        <circle cx="${t / (S.length - 1) * W}" cy="${H - 6 - Math.max(0, s.score) / top * (H - 12)}" r="5" fill="var(--s1)" stroke="var(--bg)" stroke-width="2"/></svg></dd>` : '');
    refresh();
  }
  range.oninput = show; show();
});
document.querySelectorAll('[data-crop]').forEach(e => {
  const [name, from, to, r] = e.dataset.crop.split(' ').map((v, i) => i ? +v : v), S = episode(name), a = S[from], b = S[to], n = 24;
  const mid = (e.dataset.at || '').split(' ').map(Number), c = e.dataset.at ? mid : b.after || b.pen || a.pen, view = [...c.map(v => Math.min(n - 1 - r, Math.max(r, v))), r];
  const text = e.innerHTML; e.innerHTML = '';
  pair(e, a.grid, b.next, text, name !== 'blank', [a.pen, b.after || (to + 1 < S.length && S[to + 1].pen) || null], view);
});

// ---- a small run, all steps side by side
document.querySelectorAll('[data-frames]').forEach(e => {
  const {w, h, f} = FORMAL[e.dataset.frames], s = 13;
  f.forEach((g, t) => {
    const box = make(e, 'div');
    box.innerHTML = svg(w * s, h * s, `<rect width="${w * s}" height="${h * s}" fill="#262a22"/>` + [...g].map((c, i) => `<rect x="${i % w * s + 1}" y="${Math.floor(i / w) * s + 1}" width="${s - 1}" height="${s - 1}" fill="${colorOf(c, true)}"/>`
      + ('nowxz{tu}~'.includes(c) ? `<text x="${(i % w + .5) * s + .5}" y="${(Math.floor(i / w) + .5) * s + 4}" text-anchor="middle" font-size="11" font-weight="700" fill="${inkOn(colorOf(c, true))}">${'nwzt}'.includes(c) ? '+' : '−'}</text>` : '')).join(''), `Step ${t}`) + `<p>t = ${t}</p>`;
  });
});

// ---- a found perceptron: neurons, synapses with their sign, and what each neuron says in the four cases
document.querySelectorAll('[data-net]:not(.watch)').forEach(e => {
  if (!FORMAL.nets[e.dataset.net]) return;
  const {laws, types, wires} = FORMAL.nets[e.dataset.net], M = 5, depth = Array(M).fill(0);
  for (let k = 0; k < M; k++) for (let i = 0; i < M + 1; i++) for (let j = 0; j < M; j++) if (wires[i] && wires[i][j]) depth[j] = Math.max(depth[j], i < 2 ? 1 : depth[i - 2] + 1);
  const cases = [[1, 0], [0, 1], [1, 1], [0, 0]], says = [0, 1].map(i => cases.map(c => laws[c[i] ? 0 : 1] === 0));  // true = excited
  [...Array(M).keys()].sort((a, b) => depth[a] - depth[b]).forEach(j => {
    says[2 + j] = cases.map((_, c) => {
      const heard = wires.map((w, i) => w[j] && [w[j], says[i][c]]).filter(Boolean);
      return !heard.some(([w, on]) => w < 0 && on) && heard.filter(([w, on]) => w > 0 && on).length >= laws[2 + types[j]];
    });
  });
  const deep = Math.max(...depth), W = e.clientWidth < 480 ? 340 : 520, H = 260, col = d => 34 + d / deep * (W - 74), layers = Array.from({length: deep + 1}, (_, d) => d ? depth.flatMap((v, j) => v === d ? [j + 2] : []) : [0, 1]), place = [];
  layers.forEach((l, d) => l.forEach((i, k) => place[i] = [col(d), H * (k + .5) / l.length + (l.length === 1 && d < deep ? 30 * (d % 2 ? -1 : 1) : 0)]));
  const name = i => i < 2 ? 'AB'[i] : i === M + 1 ? 'out' : `${i - 1}`;
  const edges = wires.flatMap((row, i) => row.flatMap((w, j) => {
    if (!w) return [];
    const [x1, y1] = place[i], [x2, y2] = place[j + 2], l = Math.hypot(x2 - x1, y2 - y1), u = (x2 - x1) / l, v = (y2 - y1) / l, r = 23, x = x2 - u * r, y = y2 - v * r;
    const c = w > 0 ? 'var(--s1)' : 'var(--s2)';
    return `<path d="M${x1 + u * 20} ${y1 + v * 20}L${x} ${y}" stroke="${c}" stroke-width="2.4" ${w > 0 ? '' : 'stroke-dasharray="7 4"'}/>`
      + (w > 0 ? `<path d="M${x} ${y}l${-u * 11 - v * 5} ${-v * 11 + u * 5}l${v * 10} ${-u * 10}z" fill="${c}"/>` : `<path d="M${x - v * 8} ${y + u * 8}l${v * 16} ${-u * 16}" stroke="${c}" stroke-width="3"/>`);
  })).join('');
  const nodes = place.map(([x, y], i) => `<circle cx="${x}" cy="${y}" r="19" fill="var(--panel)" stroke="var(--ink)" stroke-width="1.6"/><text x="${x}" y="${y + 5}" text-anchor="middle" font-size="14" font-weight="700" fill="var(--ink)">${name(i)}</text>`
    + (i > 1 ? `<text x="${x}" y="${y + 36}" text-anchor="middle" font-size="13" fill="var(--soft)">θ = ${laws[2 + types[i - 2]]}</text>` : '')).join('');
  e.insertAdjacentHTML('afterbegin', svg(W, H + 12, edges + nodes, 'Neurons and synapses of the network that was found', 'graph') + `<div class="wide"><table><thead><tr><th>A, B</th>${place.map((_, i) => `<th>${name(i)}</th>`).join('')}<th>read as</th></tr></thead><tbody>`
    + cases.map(([a, b], c) => `<tr><td>${'FT'[a]}, ${'FT'[b]}</td>${says.map(s => `<td>${s[c] ? '+' : '−'}</td>`).join('')}<td>${'TF'[laws[says[M + 1][c] ? 5 : 6]]}</td></tr>`).join('') + '</tbody></table></div>');
});

// ---- the learning networks of methods 5 to 7: groups of inputs, hidden layer, groups of outputs, with their sizes
const ARCH = {
  blank: {inputs: [['kind of decision', 8], ['which pen', 2], ['row, column of pen', 48], ['last move', 9], ['5×5 pixels, 5 classes', 125], ['neurons so far', 5], ['situation to decide', 90], ['laws so far', 100]],
    outputs: [['pen', 17], ['neuron type', 4], ['law: input', 4], ['law: output', 3], ['law: meeting', 5], ['law: neuron', 6], ['law: axon', 2], ['law: turn', 16], ['value V', 1]]},
  perceptron: {inputs: [['kind of decision', 9], ['row, column', 48], ['whose axon', 9], ['which neuron or law', 7], ['last move', 9], ['which branch', 4], ['wiring W so far', 126], ['way to each neuron', 112], ['5×5 pixels, 4 classes', 100], ['neuron types', 21], ['laws so far', 21], ['not used', 3]],
    outputs: [['place: y', 24], ['place: x', 24], ['place: τ', 3], ['start', 4], ['grow', 10], ['sign', 2], ['law λ', 2], ['law θ', 3], ['law ω', 2], ['value V', 1]]},
  painter: {inputs: [['kind of decision', 11], ['5×5 pixels, 12 classes', 300], ['signals they carry', 100], ['row, column of pen', 48], ['where nuclei are', 576], ['way to a synapse', 50], ['to a useful one', 50], ['way to the output', 50], ['progress', 40], ['row to jump to', 24], ['laws so far', 21], ['neuron types', 18], ['wiring', 108], ['output hears', 8]],
    outputs: [['paint', 11], ['move', 10], ['jump: y', 24], ['jump: x', 24], ['λ(T), λ(F)', 4], ['θ₁, θ₂, θ₃', 9], ['ω(+), ω(−)', 4], ['value V', 1]], skip: true},
};
document.querySelectorAll('[data-arch]').forEach(e => {
  const {inputs, outputs, skip} = ARCH[e.dataset.arch], W = Math.min(640, e.clientWidth || 640), row = 30, H = Math.max(inputs.length, outputs.length) * row + 34;
  const L = W < 480 ? 172 : 210, R = W < 480 ? 104 : 130, mid = (L + W - R) / 2, sum = l => l.reduce((s, x) => s + x[1], 0).toLocaleString('en');
  const y = (l, i) => 34 + (H - 34) * (i + .5) / l.length, y1 = 44, y2 = H - 8;
  const bar = (x, l) => l.map(([, n], i) => `<rect x="${x}" y="${y(l, i) - 10}" width="10" height="20" fill="var(--ink)"/>`).join('');
  e.insertAdjacentHTML('afterbegin', svg(W, H, inputs.map((_, i) => `<path d="M${L + 10} ${y(inputs, i)}L${mid - 9} ${y1}M${L + 10} ${y(inputs, i)}L${mid - 9} ${y2}" stroke="var(--line)"/>`).join('')
    + outputs.map((_, i) => `<path d="M${W - R - 10} ${y(outputs, i)}L${mid + 9} ${y1}M${W - R - 10} ${y(outputs, i)}L${mid + 9} ${y2}" stroke="var(--line)"/>`).join('')
    + (skip ? `<path d="M${L + 10} ${H - 4}H${W - R - 10}" stroke="var(--s2)" stroke-width="2" stroke-dasharray="6 4"/>` : '') + bar(L, inputs) + bar(W - R - 10, outputs)
    + `<rect x="${mid - 9}" y="${y1}" width="18" height="${y2 - y1}" fill="var(--s1)"/><g font-size="13" fill="var(--ink)">` + inputs.map(([t, n], i) => `<text x="${L - 8}" y="${y(inputs, i) + 4.5}" text-anchor="end">${t} <tspan fill="var(--soft)">${n}</tspan></text>`).join('')
    + outputs.map(([t, n], i) => `<text x="${W - R + 8}" y="${y(outputs, i) + 4.5}">${t} <tspan fill="var(--soft)">${n}</tspan></text>`).join('') + '</g>'
    + `<g font-size="14" font-weight="700" fill="var(--ink)"><text x="${L + 10}" y="15" text-anchor="end">input x, ${sum(inputs)}</text><text x="${mid}" y="${W < 480 ? 34 : 15}" text-anchor="middle">${W < 480 ? 'ReLU, 64' : 'hidden h, 64 ReLU'}</text><text x="${W - R - 10}" y="15">output, ${sum(outputs)}</text></g>`,
    `Network with ${sum(inputs)} inputs, 64 hidden units and ${sum(outputs)} outputs`, 'arch'));
});

// ---- what is given: fixed pixels, and where other things may be
const REGION = {b: ['margin', 'must stay empty'], i: ['input', 'only input pixels, at least four'], x: ['left', 'input neurons lie here'], o: ['goal', 'the output must lie here'], e: ['edge', 'free, but tissue here costs points'], '.': ['free', 'free: chosen by the search or the network']};
const FREE = {reinforce: 'free: drawn by the network'};
document.querySelectorAll('[data-fixed]').forEach(e => {
  const name = e.dataset.fixed, {n, g, r, nuclei} = FORMAL.fixed[name], s = 16, seen = [...new Set(r)], net = name === 'perceptron' || name === 'painter';
  const pattern = {b: '<path d="M0 8L8 0" stroke="var(--soft)" stroke-width="1.4"/>', e: '<path d="M0 8L8 0" stroke="var(--line)" stroke-width="1.2"/>', i: '<rect width="8" height="8" fill="#465482" opacity=".45"/>', x: '<rect width="8" height="8" fill="#465482" opacity=".45"/>', o: '<rect width="8" height="8" fill="#e6c800" opacity=".45"/>', '.': ''};
  const defs = Object.entries(pattern).map(([k, p]) => `<pattern id="p${name}${k === '.' ? 'f' : k}" width="8" height="8" patternUnits="userSpaceOnUse"><rect width="8" height="8" fill="var(--panel)"/>${p}</pattern>`).join('');
  const fill = k => `url(#p${name}${k === '.' ? 'f' : k})`, truth = [...g].flatMap((t, i) => t === 'a' ? [i] : []);
  const picture = svg(n * s + 1, n * s + 1, `<defs>${defs}</defs>` + [...r].map((k, i) => {
    const x = i % n * s + .5, y = Math.floor(i / n) * s + .5, t = g[i], given = t !== 'b', which = truth.indexOf(i);
    const c = which >= 0 ? '#4060ff' : given ? colorOf(t, net) : fill(k);
    return `<rect x="${x}" y="${y}" width="${s}" height="${s}" fill="${c}" stroke="var(--line)" stroke-width="${given ? 0 : .6}"/>` + (given ? `<rect x="${x}" y="${y}" width="${s}" height="${s}" fill="none" stroke="var(--ink)" stroke-width="1.6"/><text x="${x + 8}" y="${y + 12.5}" text-anchor="middle" font-size="12" font-weight="700" fill="${inkOn(c)}">${which >= 0 ? 'AB'[which] : TOKENS[t][0]}</text>` : '')
      + (nuclei && nuclei[i] === '1' ? `<circle cx="${x + 8}" cy="${y + 8}" r="2" fill="#b02626"/>` : '');
  }).join(''), 'The grid before anything is chosen: fixed pixels and regions', 'fixed');
  const swatch = (inside, text) => `<li>${svg(18, 18, inside, '')}${text}</li>`, box = c => `<rect x="1" y="1" width="16" height="16" fill="${c}" stroke="var(--ink)" stroke-width="1.6"/>`;
  const letter = (c, t) => box(c) + `<text x="9" y="13.5" text-anchor="middle" font-size="12" font-weight="700" fill="${inkOn(c)}">${t}</text>`;
  e.insertAdjacentHTML('afterbegin', picture + '<ul class="key">' + (truth.length ? swatch(letter('#4060ff', 'A'), 'fixed place of a truth value; its value is the case') : '')
    + (g.includes('f') ? swatch(letter(COLOR[5], 'I'), 'fixed input marker') : '') + (g.includes('l') ? swatch(letter(COLOR[11], 'O'), 'fixed output pixel') : '')
    + seen.map(k => swatch(`<rect x="1" y="1" width="16" height="16" fill="${fill(k)}" stroke="var(--line)"/>`, k === '.' && FREE[name] || REGION[k][1])).join('')
    + (nuclei ? swatch('<circle cx="9" cy="9" r="3" fill="#b02626"/>', 'the nucleus of the first neuron may lie here') : '') + '</ul>');
});

// ---- evolved circuits: the genome as a graph, and the grid that the router makes of it
document.querySelectorAll('[data-genome]').forEach(e => {
  const G = DATA.circuits.genome, s = 14, n = 20, nodes = Array.from({length: 7}, (_, i) => G.slice(3 * i, 3 * i + 3)), used = [];
  for (let k = 21; k < G.length; k += 4) if (G[k]) used.push(G.slice(k + 1, k + 3));
  const mid = i => { const [t, y, x] = nodes[i], d = t === 11 ? .5 : 1.5; return [(x + d) * s, (y + d) * s]; };
  const lines = used.map(([a, b]) => {
    const [x1, y1] = mid(a), [x2, y2] = mid(b), l = Math.hypot(x2 - x1, y2 - y1), u = (x2 - x1) / l, v = (y2 - y1) / l, r = b === 2 ? 14 : 24, x = x2 - u * r, y = y2 - v * r;
    return `<path d="M${x1 + u * 22} ${y1 + v * 22}L${x} ${y}m${-u * 8 - v * 4} ${-v * 8 + u * 4}L${x} ${y}l${-u * 8 + v * 4} ${-v * 8 - u * 4}" fill="none" stroke="var(--ink)" stroke-width="1.6"/>`;
  }).join('');
  let hidden = 0;
  const boxes = nodes.map(([t, y, x], i) => {
    if (!t) return '';
    const d = t === 11 ? 1 : 3, c = COLOR[t], [mx, my] = mid(i);
    return `<rect x="${x * s}" y="${y * s}" width="${d * s}" height="${d * s}" fill="${c}"/><text x="${mx}" y="${my + 4.5}" text-anchor="middle" font-size="13" font-weight="700" fill="${inkOn(c)}">${i < 3 ? 'ABO'[i] : ++hidden}</text>`;
  }).join('');
  const box = make(e, 'figure'), row = make(box, 'div', 'pair'); e.classList.add('one');
  row.innerHTML = `<div>${svg(n * s, n * s, `<rect width="${n * s}" height="${n * s}" fill="var(--panel)" stroke="var(--line)"/>${lines}${boxes}`, 'Neurons at their places with their connections', 'graph')}</div><span>→</span>`;
  row.append(framed(DATA.circuits.best.at(-1).g));
});

// ---- the laws of the evolved solution with seed 211, one after the other: (kind, a, b, neuron, out, turn)
document.querySelectorAll('[data-genes]').forEach(e => {
  const s = v => TOKENS[String.fromCharCode(97 + v)][0], kind = ['', 'EMIT', 'MOVE', 'REACT', 'MERGE', 'WAIT', 'READ'];
  e.innerHTML = '<div class="wide"><table><thead><tr><th></th><th>Kind</th><th>What it does</th><th>Tries first</th></tr></thead><tbody>' + FORMAL.particles.map(([k, a, b, h, out, turn], i) => {
    const does = [, `${s(a)} at its input → ${s(out)}`, `${s(a)} moves`, `${s(a)} beside ${s(h)} → ${s(out)}`, `${s(a)} + ${s(b)} beside ${s(h)} → ${s(out)}`, `${s(a)} waits beside ${s(h)}`, `${s(a)} at the output → ${s(out)}`][k];
    return `<tr><td>${i + 1}</td><td>${kind[k]}</td><td>${does}</td><td>${DIR[turn % 8][2]}, then ${turn < 8 ? 'clockwise' : 'anticlockwise'}</td></tr>`;
  }).join('') + '</tbody></table></div>';
});

if (window.renderMathInElement) renderMathInElement(document.body, {delimiters: [{left: '\\[', right: '\\]', display: true}, {left: '\\(', right: '\\)', display: false}], throwOnError: false});
