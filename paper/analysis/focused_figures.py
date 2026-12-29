"""
Figures of the focused paper (paper/focused_paper/). Figure drafts, to be revised with the text.

  python paper/analysis/focused_figures.py            # focused_intro, focused_background, focused_built, focused_process and, if recorded, focused_plasticity
  NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python paper/plasticity/record.py strict
                                                      # recording needed for the second one (a few minutes); with more
                                                      # threads the run differs from the one stored in paper/data/
  python paper/plasticity/record.py painter RUN.bin   # and this one (the painter's episodes, seed 41)
"""
import json
import lzma
import os
import pickle
import sys

from figures import *  # noqa: F401,F403  (palette, drawing of grids, data loading)
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle

from backend.neural import painter as Q
from backend.neural import perceptron as P
from backend.neural.engine import seed_cells
from backend.neural.perceptron_solution import compiled_frames

INK, SOFT, FAINT, PALE = '#222222', '#555555', '#9a9a9a', '#f6f6f4'
BLUEFILL, ORGFILL = '#e8f1fc', '#fdeadf'
INPUTS = ((2, 6), (2, 17))                                  # (row, column) of A and B on the 24 x 24 grid


def panel(f, x, y, w, h):
    """An axes placed in inches from the top left corner of the figure, with its own inch coordinates (y down)."""
    W, H = f.get_size_inches()
    ax = f.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis('off')
    return ax


def preview(f, name):
    """A PNG to look at, outside paper/figs/, which holds only what the papers include."""
    os.makedirs(os.path.join(ROOT, 'outs', 'figures'), exist_ok=True)
    f.savefig(os.path.join(ROOT, 'outs', 'figures', name + '.png'), dpi=200)


def title(ax, text):
    ax.text(0, 0.02, text, ha='left', va='top', fontsize=8, fontweight='bold', color=INK)


def box(ax, x, y, w, h, fc=PALE, ec=FAINT, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.06', fc=fc, ec=ec, lw=lw))


def arrow(ax, a, b, color=SOFT, rad=0.0, lw=1.1):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=8, lw=lw, color=color, shrinkA=0, shrinkB=0,
                                 connectionstyle=f'arc3,rad={rad}'))


def say(ax, x, y, text, size=6.8, color=INK, ha='center', va='center', **kw):
    ax.text(x, y, text, ha=ha, va=va, fontsize=size, color=color, linespacing=1.3, **kw)


def fine_tuning(f, x, y, w, h):
    """(a) Schematic: the space of beginnings, the small region that reaches the end, and draws before and after learning."""
    ax = panel(f, x, y, w, h)
    title(ax, '(a) A finely tuned beginning (schematic)')
    x0, y0, x1, y1 = 0.28, 0.27, w - 0.05, h - 0.2
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc='white', ec=FAINT, lw=0.8))
    say(ax, (x0 + x1) / 2, y1 + 0.1, 'initial state  g', color=SOFT)
    say(ax, x0 - 0.12, (y0 + y1) / 2, 'laws  ℓ', color=SOFT, rotation=90)
    cx, cy = x0 + 0.68 * (x1 - x0), y0 + 0.45 * (y1 - y0)
    t = np.linspace(0, 2 * np.pi, 80)
    r = 0.16 * (1 + 0.28 * np.sin(3 * t + 0.7) + 0.12 * np.cos(5 * t))
    ax.fill(cx + 1.25 * r * np.cos(t), cy + r * np.sin(t), fc=ORGFILL, ec=ORG, lw=1)
    rng = np.random.default_rng(3)
    pts = np.stack([rng.uniform(x0 + 0.07, x1 - 0.07, 90), rng.uniform(y0 + 0.07, y1 - 0.07, 90)], 1)
    pts = pts[((pts[:, 0] - cx) / 1.25) ** 2 + (pts[:, 1] - cy) ** 2 > 0.26 ** 2]
    ax.scatter(pts[:, 0], pts[:, 1], s=4, color=FAINT, lw=0)
    near = rng.normal([cx, cy], [0.085, 0.065], (38, 2))
    ax.scatter(near[:, 0], near[:, 1], s=5, color=BLUE, lw=0)
    for text, tx, ty, color in (('E: reaches the end', cx - 0.05, cy - 0.34, '#b4470c'),
                                ('drawn after learning', cx, cy + 0.36, BLUE),
                                ('drawn untrained', x0 + 0.56, y1 - 0.13, SOFT)):
        ax.text(tx, ty, text, ha='center', va='center', fontsize=6.6, color=color, fontweight='bold',
                bbox=dict(fc='white', ec='none', pad=1.2, alpha=0.92))


def accounts(f, x, y, w, h):
    """(b) The accounts of the introduction by two questions: is an end stated, is there a mechanism?"""
    ax = panel(f, x, y, w, h)
    title(ax, '(b) What each account supplies')
    left, top, cw, ch = 0.3, 0.45, (w - 0.32) / 2, (h - 0.47) / 2
    say(ax, left + cw * 0.5, top - 0.1, 'no mechanism', color=SOFT)
    say(ax, left + cw * 1.5, top - 0.1, 'mechanism', color=SOFT)
    say(ax, left - 0.12, top + ch * 0.5, 'stated end', color=SOFT, rotation=90)
    say(ax, left - 0.12, top + ch * 1.5, 'no stated end', color=SOFT, rotation=90)
    cells = ((0, 0, 'design', PALE, FAINT, 'normal'),
             (1, 0, 'goal-directed learning\n(this paper);\ncosmological\nartificial selection', BLUEFILL, BLUE, 'bold'),
             (0, 1, 'brute contingency', PALE, FAINT, 'normal'),
             (1, 1, 'multiverse and\nselection effects;\ncosmological\nnatural selection;\na universe that\nlearns unsupervised', PALE,
              FAINT, 'normal'))
    for col, row, text, fc, ec, weight in cells:
        box(ax, left + col * cw + 0.025, top + row * ch + 0.025, cw - 0.05, ch - 0.05, fc, ec, 1.2 if ec == BLUE else 0.6)
        say(ax, left + (col + 0.5) * cw, top + (row + 0.5) * ch, text, fontweight=weight, size=6.4)


def grid_in(f, x, y, side, g):
    """A 24 x 24 grid drawn in the paper's colors, placed in inches."""
    ax = panel(f, x, y, side, side)
    ax.axis('on')
    pdraw(ax, g)
    ax.set_xlim(-.5, 23.5)
    ax.set_ylim(23.5, -.5)
    return ax


def loop(f, x, y, w, h, solution):
    """(c) The two time scales: a generator outside the universe, local laws inside it."""
    frames = compiled_frames(solution[0], solution[1], 480)
    g = np.array(solution[0])
    start = frames[0][0].copy()                             # the case A = true, B = false
    end = frames[-1][0]
    out = np.argwhere(g == 11)[0]
    value = {2: 'true', 3: 'false'}[int(end[tuple(out)])]
    side, top = 1.42, 0.42
    xb, xe = 1.66, 3.72
    ax = panel(f, x, y, w, h)
    title(ax, '(c) Goal-directed learning: a generator outside the universe, local laws inside it')
    mid = top + side / 2
    box(ax, 0.0, mid - 0.4, 1.16, 0.8, BLUEFILL, BLUE, 1.2)
    say(ax, 0.58, mid - 0.2, r'generator $\pi_\theta$', size=7.6, fontweight='bold')
    say(ax, 0.58, mid + 0.14, 'a neural network\nwith weights θ', size=6.5, color=SOFT)
    arrow(ax, (1.2, mid), (xb - 0.05, mid))
    say(ax, 1.41, mid - 0.11, 'draws', color=SOFT, size=6.5)
    arrow(ax, (xb + side + 0.05, mid), (xe - 0.05, mid))
    say(ax, (xb + side + xe) / 2, mid - 0.2, 'runs under\nlocal laws', color=SOFT, size=6.5)
    say(ax, (xb + side + xe) / 2, mid + 0.21, r'$x_{t+1}=\Phi_\ell(x_t)$', color=SOFT, size=6.3)
    say(ax, xb + side / 2, top - 0.09, r'beginning $u=(g,\ell)$', size=7, fontweight='bold')
    say(ax, xe + side / 2, top - 0.09, f'end state: output = {value}', size=7, fontweight='bold')
    arrow(ax, (xe + side + 0.05, mid), (xe + side + 0.3, mid))
    rx = xe + side + 0.34
    box(ax, rx, mid - 0.46, w - rx, 0.92, ORGFILL, ORG, 1.2)
    say(ax, (rx + w) / 2, mid - 0.27, r'reward $R$', size=7.6, fontweight='bold')
    say(ax, (rx + w) / 2, mid + 0.12, 'how near does\nthis universe\ncome to the end:\nA xor B in all\nfour cases?', size=6.2, color=SOFT)
    yb = top + side + 0.13
    ax.plot([(rx + w) / 2, (rx + w) / 2, 0.58], [mid + 0.49, yb, yb], color=BLUE, lw=1.1, solid_joinstyle='round')
    arrow(ax, (0.58, yb), (0.58, mid + 0.43), color=BLUE)
    say(ax, (xb + xe + side) / 2, yb + 0.13,
        r'$R$ updates θ. Only θ passes to the next trial; no universe descends from another.', color=BLUE, size=6.6)
    a = grid_in(f, x + xb, y + top, side, start)
    b = grid_in(f, x + xe, y + top, side, end)
    for name, shown, (r, c) in zip('AB', ('A\ntrue', 'B\nfalse'), INPUTS):
        a.add_patch(Rectangle((c - .5, r - .5), 1, 1, fc=BLUE if name == 'A' else RED, ec='w', lw=.3))
        a.text(c + (-2.2 if name == 'A' else 2.2), r - .3, shown, ha='center', va='center', fontsize=6.0,
               fontweight='bold', color=INK, linespacing=1.1)
    for grid in (a, b):
        grid.add_patch(Circle((out[1], out[0]), 1.7, fill=False, ec=ORG, lw=1.4))
    a.plot([out[1] + 1.2, out[1] + 2.6], [out[0] + 1.3, out[0] + 3.5], color=ORG, lw=0.9)
    a.text(23.2, out[0] + 4.6, 'output pixel', ha='right', va='center', fontsize=6.0, fontweight='bold', color=ORG)
    a.set_xlim(-.5, 23.5)
    a.set_ylim(23.5, -.5)
    return value


def xor(f, x, y, w, h):
    """(d) XOR is not linearly separable; the wiring that the strict case study allows."""
    ax = panel(f, x, y, w, h)
    title(ax, '(d) XOR needs a hidden layer')
    x0, y0, s = 0.25, 0.52, 0.85
    ax.plot([x0, x0, x0 + s + 0.12], [y0 - 0.14, y0 + s, y0 + s], color=FAINT, lw=0.7)
    say(ax, x0 + s + 0.17, y0 + s, 'A', ha='left', color=SOFT)
    say(ax, x0, y0 - 0.22, 'B', color=SOFT)
    for a in (0, 1):
        for b in (0, 1):
            px, py = x0 + 0.14 + a * 0.62, y0 + s - 0.14 - b * 0.62
            on = a != b
            ax.add_patch(Circle((px, py), 0.065, fc=ORG if on else 'white', ec=ORG, lw=1.2))
            say(ax, px + 0.13, py, str(int(on)), size=6.5, ha='left', color=SOFT)
    ax.plot([x0 + 0.03, x0 + 0.62], [y0 + 0.36, y0 + s - 0.01], color=SOFT, lw=0.8, ls=(0, (3, 2)))
    say(ax, x0 + s / 2 + 0.05, y0 + s + 0.22, 'no line separates\nthe 1s from the 0s', size=6.3, color=SOFT)

    nx = [1.56, 2.02, 2.48, 2.94]                           # inputs, first layer, second layer, output
    my = y0 + 0.36
    layers = [[my - 0.32, my + 0.32], [my - 0.32, my + 0.32], [my - 0.32, my + 0.32], [my]]
    for i in range(3):
        for ya in layers[i]:
            for yb in layers[i + 1]:
                ax.plot([nx[i] + 0.09, nx[i + 1] - 0.09], [ya, yb], color=FAINT, lw=0.7, zorder=1)
    for i, ys in enumerate(layers):
        for k, yy in enumerate(ys):
            if i == 0:
                ax.add_patch(Rectangle((nx[i] - 0.085, yy - 0.085), 0.17, 0.17, fc=BLUE if k == 0 else RED, ec='none'))
                say(ax, nx[i], yy, 'AB'[k], size=6.5, color='white', fontweight='bold')
            else:
                ax.add_patch(Circle((nx[i], yy), 0.09, fc='#d9a3a3', ec='#8c2f2f', lw=0.8))
    say(ax, (nx[1] + nx[2]) / 2, y0 + s + 0.02, 'four hidden neurons', size=6.3, color=SOFT)
    say(ax, nx[3], my + 0.24, 'output\nneuron', size=6.3, color=SOFT, va='top')
    say(ax, (nx[0] + nx[3]) / 2, y0 + s + 0.22, 'allowed connections, strict layers', size=6.3, color=SOFT)


def spectrum(f, x, y, w, h):
    """(e) How much the designer knows about reaching the end: from happenstance to intelligent design."""
    ax = panel(f, x, y, w, h)
    title(ax, '(e) Between happenstance and design')
    ax.add_patch(FancyArrowPatch((0.14, h - 0.06), (0.14, 0.3), arrowstyle='-|>', mutation_scale=9, lw=1.2, color=SOFT,
                                 shrinkA=0, shrinkB=0))
    say(ax, 0.02, (h + 0.25) / 2, 'knowledge of the means to the end', size=6.0, color=SOFT, rotation=90)
    rows = (('intelligent design', 'every pixel and law is written by hand', PALE, FAINT),
            ('goal-directed learning', 'physics, goal, rewards and learning rule\nare written; each universe is found',
             BLUEFILL, BLUE),
            ('happenstance', 'nothing about the end enters;\na beginning is drawn by luck', PALE, FAINT))
    step = (h - 0.3) / 3
    for k, (head, text, fc, ec) in enumerate(rows):
        top = 0.3 + k * step
        box(ax, 0.3, top + 0.02, w - 0.31, step - 0.07, fc, ec, 1.2 if ec == BLUE else 0.6)
        ax.add_patch(Circle((0.14, top + step / 2 - 0.015), 0.035, fc=BLUE if ec == BLUE else SOFT, ec='none', zorder=3))
        say(ax, 0.38, top + 0.14, head, size=6.8, ha='left', fontweight='bold')
        say(ax, 0.38, top + 0.24, text, size=6.1, ha='left', va='top', color=SOFT)


def f_intro():
    solution = load('perceptron_example')['strict']['runs'][0]['solution']
    f = plt.figure(figsize=(6.6, 6.6))
    fine_tuning(f, 0.02, 0.02, 3.15, 2.08)
    accounts(f, 3.42, 0.02, 3.16, 2.08)
    value = loop(f, 0.02, 2.28, 6.56, 2.2, solution)
    xor(f, 0.02, 4.66, 3.3, 1.92)
    spectrum(f, 3.45, 4.66, 3.13, 1.92)
    f.savefig(O + 'focused_intro.pdf')
    preview(f, 'focused_intro')
    plt.close(f)
    print('focused_intro: output for A=true, B=false is', value)


# the initial grids over the trials of one run (paper/plasticity/record.py)
RECORDED = os.path.join(ROOT, 'outs', 'plasticity')
WINDOW = 2000
RUNS = (('strict', 'assembling', (2000, 20000, 40000, None, 75000, -1)),     # None: the first grid that solves XOR
        ('painter', 'painting', (2000, 25000, 60000, 100000, None, -1)))       # -1: the last trial of the run
SHARE = LinearSegmentedColormap.from_list('share', ['#f6f6f4', '#9ab8e8', '#3f74c9', '#0d2a57'])


def f_plasticity():
    """Single initial grids, and below each the last 2,000 initial grids on top of each other."""
    f = plt.figure(figsize=(6.6, 4.86))
    side, gap, left, width = 1.0, 0.07, 0.25, 6.6
    y = 0.0
    for name, label, points in RUNS:
        z = np.load(os.path.join(RECORDED, name + '.npz'))
        grids, correct = z['grids'], z['correct']
        first = int((correct == 4).argmax()) + 1
        for k, t in enumerate(points):
            t = first if t is None else len(grids) if t == -1 else t
            x = left + k * (side + gap)
            head = panel(f, x, y, side, 0.17)
            say(head, side / 2, 0.09, f'trial {t:,}' + (': first XOR' if t == first else ''), size=6.3,
                fontweight='bold' if t == first else 'normal')
            a = panel(f, x, y + 0.17, side, side)
            a.axis('on')
            g = grids[t - 1].copy()
            pdraw(a, g, True)
            a.set_xlim(-.5, 23.5)
            a.set_ylim(23.5, -.5)
            b = panel(f, x, y + 0.17 + side + 0.05, side, side)
            share = (grids[max(0, t - WINDOW):t] != 1).mean(axis=0)
            for r, c in INPUTS:
                share[r, c] = 1
            image = b.imshow(share, cmap=SHARE, vmin=0, vmax=1, extent=(0, side, side, 0), interpolation='nearest')
            b.set_xlim(0, side)
            b.set_ylim(side, 0)
        tag = panel(f, 0, y + 0.17, 0.2, 2 * side + 0.05)
        say(tag, 0.1, side / 2, f'{label}: one trial', size=6.3, color=INK, rotation=90)
        say(tag, 0.1, side + 0.05 + side / 2, 'last 2,000 overlaid', size=6.3, color=SOFT, rotation=90)
        y += 0.17 + 2 * side + 0.05 + 0.09
    key = f.add_axes([2.3 / width, 0.15 / 4.86, 2.0 / width, 0.08 / 4.86])
    bar = f.colorbar(image, cax=key, orientation='horizontal')
    bar.set_ticks([0, 0.5, 1])
    bar.set_ticklabels(['0', '0.5', '1'])
    bar.outline.set_visible(False)
    key.tick_params(labelsize=6, length=2)
    f.text(2.22 / width, 0.19 / 4.86, 'share of the grids with something at the pixel', ha='right', va='center',
           fontsize=6.3, color=SOFT)
    f.savefig(O + 'focused_plasticity.pdf')
    preview(f, 'focused_plasticity')
    plt.close(f)


def f_built():
    """Case study 1: the untrained network's first four grids and four learned ones, as figures.f_psteps, but
    numbered in trials: in the paper a step is a time step."""
    d = load('perceptron_example')['strict']
    grids = [(f'trial {k}: {c}/4 correct', g) for k, c, g in d['first']]
    grids += [(f"seed {r['seed']}, trial {r['episodes'] / 1000:.0f}k: 4/4 correct", r['solution'][0]) for r in d['runs']]
    f, axs = plt.subplots(2, 4, figsize=(6.6, 3.75),
                          gridspec_kw=dict(wspace=.05, hspace=.16, left=0, right=1, top=.945, bottom=0))
    for ax, (title, g) in zip(axs.ravel(), grids):
        pdraw(ax, g, True)
        ax.set_title(title, fontsize=6.9, loc='center', pad=3, fontweight='normal')
    f.savefig(O + 'focused_built.pdf', bbox_inches='tight', pad_inches=.03)
    plt.close(f)


def recorded_trials():
    """One trial of each trained generator, decision by decision (docs/method/formal.js, from site_formal.py)."""
    text = open(os.path.join(ROOT, 'docs', 'method', 'formal.js')).read()
    return json.loads(text[text.index('{'):text.rindex('}') + 1])


def painted_grids(trial):
    """The painter's grid and pen after each of its moves, replayed from the decisions of the trial."""
    r, a, b = seed_cells(24)
    g = np.full((24, 24), P.EMPTY, dtype=np.int8)
    g[r, a] = g[r, b] = P.TRUE
    g[Q.OUTPUT] = P.OUT
    pen, row, states, painted_at = list(trial['start']), 0, [(g.copy(), tuple(trial['start']))], [0]
    for n, (head, act, _, _) in enumerate(trial['steps'], 1):
        if head == Q.PAINT:
            if act != Q.KEEP and tuple(pen) not in ((r, a), (r, b), Q.OUTPUT):
                g[tuple(pen)] = Q.PALETTE[act]
            states.append((g.copy(), tuple(pen)))
            painted_at.append(n)
        elif head == Q.MOVE and act < Q.JUMP:
            pen = [min(max(pen[0] + int(Q.STEP_Y[act]), 0), 23), min(max(pen[1] + int(Q.STEP_X[act]), 0), 23)]
        elif head == Q.ROW:
            row = act
        elif head == Q.COLUMN:
            pen = [row, act]
    assert (g == np.array([ord(c) - 97 for c in trial['final']]).reshape(24, 24)).all()
    return states, painted_at


def f_process():
    """How each case study builds one beginning: snapshots of a real trial, and the reward of each decision."""
    trials = recorded_trials()
    built, painted = trials['strict'], trials['painter']
    width, height = 6.6, 4.86
    f = plt.figure(figsize=(width, height))
    side, gap = 1.19, (width - 5 * 1.19) / 4

    def grid_panel(x, y, g, note, pen=None):
        ax = f.add_axes([x / width, 1 - (y + side) / height, side / width, side / height])
        pdraw(ax, g, True)
        for col, name in zip((6, 17), 'AB'):
            ax.text(col, 2.05, name, ha='center', va='center', fontsize=4.6, color='w', fontweight='bold')
        if pen is not None:
            ax.add_patch(Rectangle((pen[1] - 1, pen[0] - 1), 2, 2, fill=False, ec=ORG, lw=1.1))
        ax.set_xlim(-0.5, 23.5)
        ax.set_ylim(23.5, -0.5)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('#cccccc')
        f.text((x + side / 2) / width, 1 - (y + side + 0.05) / height, note, ha='center', va='top', fontsize=6.2,
               color=SOFT, linespacing=1.25)

    def law_panel(x, y, laws, note):
        said = ['excited', 'quiet']
        read = ['true', 'false']
        lines = [('the input releases', True), (f'true:  {said[laws[0]]}', False), (f'false: {said[laws[1]]}', False),
                 ('thresholds, by type', True), (f'{laws[2]}, {laws[3]}, {laws[4]}', False),
                 ('the output reads', True), (f'excited as {read[laws[5]]}', False), (f'quiet as {read[laws[6]]}', False)]
        ax = panel(f, x, y, side, side)
        ax.add_patch(FancyBboxPatch((0.02, 0.02), side - 0.04, side - 0.04, boxstyle='round,pad=0,rounding_size=0.05',
                                    fc=PALE, ec='#cccccc', lw=0.6))
        for n, (line, head) in enumerate(lines):
            ax.text(0.09, 0.13 + 0.135 * n, line, ha='left', va='center', fontsize=6.3 if head else 6.6,
                    color=SOFT if head else INK, fontweight='bold' if head else 'normal')
        f.text((x + side / 2) / width, 1 - (y + side + 0.05) / height, note, ha='center', va='top', fontsize=6.2,
               color=SOFT, linespacing=1.25)

    def reward_strip(y, rewards, marks, label, low, high):
        ax = f.add_axes([0.42 / width, 1 - (y + 0.42) / height, (width - 0.44) / width, 0.42 / height])
        n = len(rewards)
        ax.axhline(0, color='#bbbbbb', lw=0.5)
        ax.vlines(np.arange(1, n + 1), 0, rewards, color=[BLUE if v >= 0 else ORG for v in rewards], lw=0.9)
        for m in marks:
            ax.axvline(m, color='#999999', lw=0.5, ls=(0, (2, 2)))
        ax.set_xlim(0, n + 2)
        ax.set_ylim(low, high)
        ax.tick_params(labelsize=5.8, length=2, pad=1)
        ax.set_ylabel('reward', fontsize=6, labelpad=1)
        ax.text(0.01, 0.97, label, transform=ax.transAxes, ha='left', va='top', fontsize=6.2, color=SOFT)

    def title(y, text):
        f.text(0.01 / width, 1 - y / height, text, ha='left', va='center', fontsize=7.8, fontweight='bold')

    # assembling: the grid before decision n is stored with it
    decisions = built['steps']
    grids = [np.array([ord(c) - 97 for c in d[5]]).reshape(24, 24) for d in decisions]
    heads = [d[0] for d in decisions]
    placed = heads.index(P.CONE)
    inputs_grown = heads.index(P.SIDE)
    grown = heads.index(P.EMIT_AS)
    title(0.08, f'(a) Assembling: one trial of the trained generator, {len(decisions)} decisions')
    notes = ['given: A, B', f'after decision {placed}:\nneurons placed',
             f'after decision {inputs_grown}:\naxons of A and B grown',
             f'after decision {grown}:\nall axons and synapses']
    for k, (g, note) in enumerate(zip([grids[0], grids[placed], grids[inputs_grown], grids[grown]], notes)):
        grid_panel(k * (side + gap), 0.2, g, note)
    law_panel(4 * (side + gap), 0.2, built['laws'], f'decisions {grown + 1} to {len(decisions)}:\nthe laws')
    hidden = 4
    types, wires = np.array(built['types'] + [0] * 2), np.zeros((P.SOURCES, P.MOST_BODIES), dtype=np.int64)
    wires[:len(built['wires']), :len(built['wires'][0])] = built['wires']
    told = P.different(np.array(built['laws']), types, wires, hidden)
    final = 0.5 + 0.3 * told / hidden + 0.2                       # strict layers, solved with every neuron connected
    rewards = [0.0] * (len(decisions) - 1) + [final]
    reward_strip(1.69, rewards, [placed, inputs_grown, grown], f'one reward, at the end: R = {final:.2f}', 0, 1.15)

    # painting
    states, painted_at = painted_grids(painted)
    steps = painted['steps']
    title(2.33, f'(b) Painting: one trial of the trained generator, {len(steps)} decisions')
    shown = [0, 100, 200, 300]
    notes = ['given: A, B, output', 'after 100 of 300 moves', 'after 200 moves', 'after 300 moves']
    for k, (m, note) in enumerate(zip(shown, notes)):
        g, pen = states[m]
        grid_panel(k * (side + gap), 2.45, g, note, pen=pen if 0 < m < 300 else None)
    law_panel(4 * (side + gap), 2.45, painted['laws'], f'decisions {len(steps) - 6} to {len(steps)}:\nthe laws')
    gains = [s[3] for s in steps]
    reward_strip(3.86, gains, [painted_at[m] for m in shown[1:]], 'a reward after every decision: the change of the score',
                 min(gains) * 1.1, max(gains) * 1.25)
    f.text((0.42 + (width - 0.44) / 2) / width, 1 - 4.46 / height, 'decision', ha='center', va='center', fontsize=6,
           color=SOFT)

    key = [('empty', 1), ('input marker', 5), ('axon', 10), ('neuron body', 6), ('nucleus', 18), ('hillock', 27),
           ('exciting synapse', 21), ('inhibiting synapse', 24), ('output', 11)]
    ax = panel(f, 0.0, 4.6, width, 0.2)
    x = 0.05
    for name, token in key:
        ax.add_patch(Rectangle((x, 0.045), 0.1, 0.1, fc=PCOL[token], ec='#999999', lw=0.4))
        ax.text(x + 0.14, 0.1, name, ha='left', va='center', fontsize=6, color=INK)
        x += 0.24 + 0.052 * len(name)
    f.savefig(O + 'focused_process.pdf')
    preview(f, 'focused_process')
    plt.close(f)


def f_background():
    """What the Background defines: a window and a law, a run, one decision, credit, PPO's clipped objective and GRPO's group."""
    solution = load('perceptron_example')['strict']['runs'][0]['solution']
    laws = solution[1]
    frames = [fr[0] for fr in compiled_frames(solution[0], laws, 480)]          # the case A = true, B = false
    width, height = 6.6, 4.16
    f = plt.figure(figsize=(width, height))

    # (a) an axon pixel beside a particle, in the run itself
    t, (r, c) = next((t, (r, c)) for t, x in enumerate(frames) if t > 8 for r, c in np.argwhere(x == P.AXON)
                     if 5 <= r <= 17 and 5 <= c <= 18 and (x[r - 1:r + 2, c - 1:c + 2] == P.EXCITED).any())
    ax = panel(f, 0.02, 0.02, 2.5, 1.95)
    title(ax, '(a) A window and a law')
    x = frames[t]
    cell = 0.13
    left, top = 0.02, 0.42
    for i in range(9):
        for j in range(9):
            ax.add_patch(Rectangle((left + j * cell, top + i * cell), cell, cell, fc=PCOL[x[r - 4 + i, c - 4 + j]], ec='white', lw=0.5))
    ax.add_patch(Rectangle((left + 3 * cell, top + 3 * cell), 3 * cell, 3 * cell, fill=False, ec=ORG, lw=1.4))
    say(ax, left + 4.5 * cell, top - 0.09, r'part of the grid $x_t$', color=SOFT, size=6.5)
    big, wx, wy = 0.17, 1.42, top + 4.5 * cell - 1.5 * 0.17
    for i in range(3):
        for j in range(3):
            ax.add_patch(Rectangle((wx + j * big, wy + i * big), big, big, fc=PCOL[x[r - 1 + i, c - 1 + j]], ec='white', lw=0.7))
    ax.add_patch(Rectangle((wx, wy), 3 * big, 3 * big, fill=False, ec=ORG, lw=1.4))
    for v in (0, 1):
        ax.plot([left + 6 * cell, wx], [top + (3 + 3 * v) * cell, wy + 3 * v * big], color=ORG, lw=0.6, ls=(0, (2, 2)))
    say(ax, wx + 1.5 * big, wy - 0.1, r'$W_c(x_t)$', size=7)
    arrow(ax, (wx + 3 * big + 0.05, wy + 1.5 * big), (wx + 3 * big + 0.33, wy + 1.5 * big))
    say(ax, wx + 3 * big + 0.18, wy + 1.5 * big - 0.12, r'$\Phi_\ell$', size=8)
    after = frames[t + 1][r, c]
    ax.add_patch(Rectangle((wx + 3 * big + 0.38, wy + big), big, big, fc=PCOL[after], ec=ORG, lw=1.4))
    say(ax, wx + 3 * big + 0.38 + big / 2, wy + 2 * big + 0.12, r'$x_{t+1}(c)$', size=7)
    say(ax, 1.25, top + 9 * cell + 0.17, 'an axon pixel takes the particle beside it', color=SOFT, size=6.5)
    assert after == P.EXCITED == P.next_state(x[r - 1:r + 2, c - 1:c + 2].copy().reshape(-1), laws)

    # (b) a run
    end = len(frames) - 1
    side, gap, x0 = 0.92, 0.09, 2.62
    title(panel(f, x0, 0.02, 3.9, 0.2), '(b) A run: the laws act on every pixel at once')
    out = np.argwhere(np.array(solution[0]) == P.OUT)[0]
    for k, m in enumerate((0, end // 3, 2 * end // 3, end)):
        at = x0 + k * (side + gap)
        a = grid_in(f, at, 0.52, side, frames[m])
        for spine in a.spines.values():
            spine.set_visible(True)
            spine.set_color('#cccccc')
        name = (r'$x_0=g$', rf'$x_{{{m}}}$', rf'$x_{{{m}}}$', r'$x_{\rm end}$' + f' (t = {m})')[k]
        f.text((at + side / 2) / width, 1 - 0.42 / height, name, ha='center', va='center', fontsize=7, color=INK)
        if k in (0, 3):
            a.add_patch(Circle((out[1], out[0]), 1.9, fill=False, ec=ORG, lw=1.2))
    ax = panel(f, x0, 1.46, 3.96, 0.5)
    say(ax, 1.98, 0.1, 'the initial state and the laws fix all that follows; the output pixel (circle) ends as A xor B', color=SOFT, size=6.5)
    x = 0.3
    for name, token in (('excited particle', P.EXCITED), ('quiet particle', P.QUIET), ('axon', P.AXON), ('neuron body', P.BODY), ('true', P.TRUE)):
        ax.add_patch(Rectangle((x, 0.24), 0.1, 0.1, fc=PCOL[token], ec='#999999', lw=0.4))
        ax.text(x + 0.14, 0.295, name, ha='left', va='center', fontsize=6, color=INK)
        x += 0.27 + 0.043 * len(name)

    # (c) one decision of the painter, from a recorded trial
    states, _ = painted_grids(recorded_trials()['painter'])
    k = next(k for k in range(150, len(states) - 1) if (states[k][0] != states[k + 1][0]).sum() == 1)
    y0 = 2.04
    ax = panel(f, 0.02, y0, 2.95, 2.1)
    title(ax, '(c) One decision of a generator')
    side, gy, last = 0.82, 0.46, 2.04
    spot = np.argwhere(states[k][0] != states[k + 1][0])[0]
    for at, (g, _), name in ((0.0, states[k], r'state $s_k$'), (last, states[k + 1], r'next state $s_{k+1}$')):
        a = grid_in(f, 0.02 + at, y0 + gy, side, g)
        for (row, col), color in zip(INPUTS, (BLUE, BLUE)):
            a.add_patch(Rectangle((col - .5, row - .5), 1, 1, fc=color, ec='w', lw=.3))
        a.add_patch(Rectangle((spot[1] - 1.3, spot[0] - 1.3), 2.6, 2.6, fill=False, ec=ORG, lw=1.2))
        for spine in a.spines.values():
            spine.set_visible(True)
            spine.set_color('#cccccc')
        say(ax, at + side / 2, gy - 0.09, name, size=7)
    mid = gy + side / 2
    box(ax, 0.98, gy - 0.02, 0.9, side + 0.04, BLUEFILL, BLUE, 1.1)
    say(ax, 1.43, gy + 0.1, r'policy $\pi_\theta(a\mid s_k)$', size=6.6)
    bars = [0.08, 0.14, 0.05, 0.38, 0.1, 0.2, 0.05]                              # schematic
    for n, v in enumerate(bars):
        ax.add_patch(Rectangle((1.09 + 0.1 * n, gy + 0.63 - v), 0.07, v, fc=ORG if n == 3 else '#9ab8e8', ec='none'))
    say(ax, 1.43, gy + 0.72, r'draws action $a_k$', size=6.2, color=SOFT)
    arrow(ax, (side + 0.02, mid), (0.97, mid))
    arrow(ax, (1.89, mid), (last - 0.01, mid))
    low = gy + side + 0.24
    say(ax, last + side / 2, low, r'reward $r_k$', size=7, color=ORG, fontweight='bold')
    arrow(ax, (last + side / 2, gy + side + 0.03), (last + side / 2, low - 0.07), color=ORG)
    ax.plot([last + side / 2 - 0.3, 1.43], [low, low], color=BLUE, lw=1.1)
    arrow(ax, (1.43, low), (1.43, gy + side + 0.04), color=BLUE)
    say(ax, 1.42, low + 0.18, 'after a batch of trials, the rewards change the weights θ', size=6.5, color=BLUE, ha='center')

    # (d) credit, with a value estimate of zero
    n = 20
    for row, (rewards, fade, name) in enumerate((({n: 1.0}, 1.0, 'one reward, at the end'),
                                                 ({5: 0.5, 11: -0.4, 16: 0.9}, 0.99 * 0.92, 'rewards along the way'))):
        given = np.zeros(n + 1)
        for at, v in rewards.items():
            given[at] = v
        credit = np.zeros(n + 2)
        for i in range(n, 0, -1):
            credit[i] = given[i] + fade * credit[i + 1]
        a = f.add_axes([3.16 / width, 1 - (y0 + 0.42 + 0.72 * row + 0.5) / height, 1.0 / width, 0.5 / height])
        a.bar(np.arange(1, n + 1), credit[1:n + 1], width=0.72, color='#9ab8e8')
        at = np.array(sorted(rewards))
        a.vlines(at, 0, given[at], color=ORG, lw=1.6)
        a.plot(at, given[at], 'o', color=ORG, ms=3)
        a.axhline(0, color='#999999', lw=0.5)
        a.set_xlim(0.2, n + 0.9)
        a.set_ylim(-0.55, 1.25)
        a.set_xticks([])
        a.set_yticks([])
        for spine in a.spines.values():
            spine.set_visible(False)
        a.set_title(name, fontsize=6.5, color=SOFT, pad=2, fontweight='normal', loc='left')
    ax = panel(f, 3.13, y0, 1.15, 2.1)
    title(ax, '(d) Credit')
    say(ax, 0.53, 1.77, r'decision $k$', size=6.5, color=SOFT)
    for px, color, name in ((0.02, ORG, r'reward $r_k$'), (0.58, '#9ab8e8', r'credit $\hat A_k$')):
        ax.add_patch(Rectangle((px, 1.92), 0.09, 0.09, fc=color, ec='none'))
        say(ax, px + 0.13, 1.97, name, size=6.3, ha='left')

    # (e) the clipped objective
    title(panel(f, 4.32, y0, 1.1, 0.2), '(e) PPO')
    a = f.add_axes([4.44 / width, 1 - (y0 + 1.6) / height, 0.92 / width, 1.18 / height])
    q = np.linspace(0.5, 1.5, 201)
    for gain, color in ((1, BLUE), (-1, ORG)):
        a.plot(q, np.minimum(q * gain, np.clip(q, 0.8, 1.2) * gain), color=color, lw=1.8)
    for v in (0.8, 1.2):
        a.axvline(v, color='#bbbbbb', lw=0.6, ls=(0, (2, 2)))
    a.text(0.52, 1.3, r'$\hat A_k>0$', fontsize=6.8, color=INK, va='center')
    a.text(0.52, -1.25, r'$\hat A_k<0$', fontsize=6.8, color=INK, va='center')
    a.set_xticks([0.8, 1, 1.2], ['0.8', '1', '1.2'])
    a.set_yticks([])
    a.set_ylim(-1.65, 1.65)
    a.set_xlim(0.5, 1.5)
    a.tick_params(labelsize=6, length=2, pad=1.5)
    a.set_xlabel(r'probability ratio $q_k$', fontsize=6.5, labelpad=2)
    a.set_ylabel('objective', fontsize=6.5, labelpad=2)

    # (f) GRPO: made-up returns of the trials of one group, against their mean
    title(panel(f, 5.52, y0, 1.1, 0.2), '(f) GRPO')
    a = f.add_axes([5.64 / width, 1 - (y0 + 1.6) / height, 0.94 / width, 1.18 / height])
    returns = np.array([0.2, 0.4, 0.85, 0.55, 0.3, 0.7])
    mean = returns.mean()
    a.bar(np.arange(6), returns - mean, bottom=mean, width=0.5, color=[BLUE if v > mean else ORG for v in returns])
    a.axhline(mean, color=INK, lw=0.9)
    a.text(-0.4, 0.98, r'$\hat A_i>0$', fontsize=6.8, color=INK, va='center')
    a.text(-0.4, 0.06, r'$\hat A_i<0$', fontsize=6.8, color=INK, va='center')
    a.set_xlim(-0.5, 5.5)
    a.set_ylim(0, 1.05)
    a.set_xticks([])
    a.set_yticks([])
    a.text(-0.35, mean + 0.02, 'mean', fontsize=6, color=SOFT, ha='left', va='bottom')
    a.tick_params(labelsize=6, length=2, pad=1.5)
    a.set_ylabel(r'return $R_i$', fontsize=6.5, labelpad=2)
    a.set_xlabel('trials that began alike', fontsize=6.5, labelpad=4)
    f.savefig(O + 'focused_background.pdf')
    preview(f, 'focused_background')
    plt.close(f)
    print('focused_background: window at time step', t, 'place', (int(r), int(c)), 'run ends at', end, 'painter move', k)


DARK = '#1f3f66'


def cells(ax, x, y, cols, rows, size, on=(), off='#eceef1'):
    """A group of inputs as small squares, ``cols`` by ``rows`` in inches; ``on`` holds (row, column) pairs."""
    ax.add_patch(Rectangle((x, y), cols * size, rows * size, fc=off, ec='#9a9a9a', lw=0.4))
    lines = [[(x + j * size, y), (x + j * size, y + rows * size)] for j in range(1, cols)]
    lines += [[(x, y + i * size), (x + cols * size, y + i * size)] for i in range(1, rows)]
    ax.add_collection(LineCollection(lines, colors='white', linewidths=0.35 if size > 0.035 else 0.2))
    for i, j in on:
        ax.add_patch(Rectangle((x + j * size, y + i * size), size, size, fc=ORG, ec='none'))


def named(ax, x, y, name, size):
    say(ax, x, y, f'{name}  [{size:,}]', size=5.6, ha='left', color=INK)


def bars(ax, x, y, w, names, probs, chosen, step=0.118, colors=None, closed=()):
    """Probabilities of the options of one decision, one row for each."""
    for n, (name, v) in enumerate(zip(names, probs)):
        at = y + n * step
        if colors is not None and colors[n] is not None:
            ax.add_patch(Rectangle((x, at - 0.035), 0.07, 0.07, fc=colors[n], ec='#999999', lw=0.4))
        say(ax, x + (0.1 if colors is not None else 0), at, name, size=5.6, ha='left', color=FAINT if n in closed else INK,
            fontweight='bold' if n == chosen else 'normal')
        start = x + 0.62
        ax.add_patch(Rectangle((start, at - 0.035), w - 0.62, 0.07, fc='#f1f2f4', ec='none'))
        ax.add_patch(Rectangle((start, at - 0.035), (w - 0.62) * v, 0.07, fc=ORG if n == chosen else '#9ab8e8', ec='none'))
        say(ax, x + w + 0.03, at, 'closed' if n in closed else f'{v:.2f}', size=5.4, ha='left', color=FAINT if v < 0.005 else INK)


def network_column(ax, x, y, h, inputs, outputs, direct):
    """The network between its input and its outputs."""
    w = 0.66
    for k, (text, fc, ec) in enumerate(((f'input\n{inputs:,} values\n0 or 1', PALE, FAINT), ('hidden layer\n64 units\nReLU', BLUEFILL, BLUE),
                                        (f'outputs\n{outputs} numbers', PALE, FAINT))):
        at = y + k * (h - 0.55) / 2
        box(ax, x, at, w, 0.55, fc, ec, 1.1)
        say(ax, x + w / 2, at + 0.275, text, size=6)
        if k < 2:
            gap = (h - 0.55) / 2 - 0.55
            arrow(ax, (x + w / 2, at + 0.57), (x + w / 2, at + 0.55 + gap - 0.01))
            say(ax, x + w / 2 + 0.05, at + 0.55 + gap / 2, f'{inputs:,} × 64' if k == 0 else f'64 × {outputs}', size=5.2,
                ha='left', color=SOFT)
    if direct:
        arrow(ax, (x, y + 0.275), (x, y + h - 0.275), color=BLUE, rad=0.22)
        say(ax, x - 0.14, y + h / 2, f'direct weights {inputs:,} × {outputs}', size=5.2, color=BLUE, rotation=90)


def state_panel(ax, f, x, y, g, box_at, note):
    a = grid_in(f, x, y, 1.42, g)
    a.add_patch(Rectangle((box_at[1] - 2.5, box_at[0] - 2.5), 5, 5, fill=False, ec=ORG, lw=1.3))
    for spine in a.spines.values():
        spine.set_visible(True)
        spine.set_color('#cccccc')


def window(ax, x, y, size, colors):
    """The 5 x 5 pixels around the pen or the tip, enlarged; ``colors`` by (row, column)."""
    for i in range(5):
        for j in range(5):
            ax.add_patch(Rectangle((x + j * size, y + i * size), size, size, fc=colors.get((i, j), PCOL[P.EMPTY]), ec='white', lw=0.8))
    ax.add_patch(Rectangle((x, y), 5 * size, 5 * size, fill=False, ec=ORG, lw=1.3))
    ax.add_patch(Rectangle((x + 2 * size, y + 2 * size), size, size, fill=False, ec=INK, lw=1.0))


def recorded_decisions():
    with lzma.open(os.path.join(DATA, 'decisions.pkl.xz'), 'rb') as f:
        return pickle.load(f)


def f_decision_painting():
    """The painting network: what it sees at one decision, its layers, and the probabilities it gives the options."""
    both = recorded_decisions()['painting']
    d, move = both['paint'], both['move']
    on = d['on']
    take = lambda start, stop: [v - start for v in on if start <= v < stop]
    width, height = 6.6, 4.3
    f = plt.figure(figsize=(width, height))
    ax = panel(f, 0, 0, width, height)
    say(ax, 0.02, 0.09, '(a) The state', size=8, ha='left', fontweight='bold')
    state_panel(ax, f, 0.02, 0.2, d['grid'], d['pen'], '')
    say(ax, 0.73, 1.72, f'before decision {d["number"]}: paint', size=6, color=SOFT)
    codes = {(v // Q.CODES // 5, v // Q.CODES % 5): v % Q.CODES for v in take(Q.F_CELL, Q.F_LIVE)}
    colors = {k: PCOL[Q.PALETTE[c]] if c < Q.KEEP else ('#444444' if c == Q.FIXED else '#bbbbbb') for k, c in codes.items()}
    say(ax, 0.73, 1.92, '5 × 5 pixels around the pen', size=6)
    window(ax, 0.23, 2.0, 0.2, colors)
    kind_names = ('only A', 'only B', 'A and B', 'neither')
    live = {(v // 4 // 5, v // 4 % 5): v % 4 for v in take(Q.F_LIVE, Q.F_ROW)}
    shades = {0: '#2a6fdb', 1: '#c2185b', 2: '#6a3d9a', 3: '#999999'}
    say(ax, 0.73, 3.16, 'what their signals depend on', size=6)
    window(ax, 0.23, 3.24, 0.14, {k: shades[v] for k, v in live.items()})
    for n, name in enumerate(kind_names):
        ax.add_patch(Rectangle((0.02 + 0.39 * n + (0.03 if n == 3 else 0), 4.08), 0.07, 0.07, fc=shades[n], ec='none'))
        say(ax, 0.11 + 0.39 * n + (0.03 if n == 3 else 0), 4.115, name, size=5.2, ha='left')

    say(ax, 1.62, 0.09, f'(b) Input: 1,404 values, {len(on)} are 1 (orange)', size=8, ha='left', fontweight='bold')
    x1, x2 = 1.62, 3.0
    named(ax, x1, 0.27, 'kind of decision', 11)
    cells(ax, x1, 0.34, 11, 1, 0.07, [(0, v) for v in take(0, Q.F_CELL)])
    named(ax, x1, 0.53, 'token at each of 25 pixels', 300)
    cells(ax, x1, 0.6, 25, 12, 0.046, [(v % Q.CODES, v // Q.CODES) for v in take(Q.F_CELL, Q.F_LIVE)])
    named(ax, x1, 1.27, 'signal at each of 25 pixels', 100)
    cells(ax, x1, 1.34, 25, 4, 0.046, [(v % 4, v // 4) for v in take(Q.F_LIVE, Q.F_ROW)])
    named(ax, x1, 1.64, 'row of the pen', 24)
    cells(ax, x1, 1.71, 24, 1, 0.048, [(0, v) for v in take(Q.F_ROW, Q.F_COLUMN)])
    named(ax, x1, 1.87, 'column of the pen', 24)
    cells(ax, x1, 1.94, 24, 1, 0.048, [(0, v) for v in take(Q.F_COLUMN, Q.F_NUCLEUS)])
    named(ax, x1, 2.11, 'places of the nuclei', 576)
    cells(ax, x1, 2.18, 24, 24, 0.048, [divmod(v, 24) for v in take(Q.F_NUCLEUS, Q.F_NEAREST)])
    named(ax, x1, 3.45, 'progress: last move, neurons, …', 40)
    cells(ax, x1, 3.52, 20, 2, 0.058, [divmod(v, 20) for v in take(Q.F_STATE, Q.F_TARGET)])
    for n, (name, start) in enumerate((('to the nearest waiting synapse', Q.F_NEAREST), ('to one that can use this signal', Q.F_USEFUL),
                                       ('to the output pixel', Q.F_OUTPUT))):
        at = 0.27 + 0.66 * n
        named(ax, x2, at, name, 50)
        way = take(start, start + 50)
        cells(ax, x2, at + 0.07, 7, 7, 0.066, [divmod(v, 7) for v in way if v < 49])
        cells(ax, x2 + 0.54, at + 0.07, 1, 1, 0.066, [(0, 0) for v in way if v == 49])
        say(ax, x2 + 0.64, at + 0.11, 'none', size=5.2, ha='left', color=SOFT)
        say(ax, x2 + 0.54, at + 0.38, 'direction and\nrough distance', size=5, ha='left', color=SOFT)
    named(ax, x2, 2.27, 'row chosen for a jump', 24)
    cells(ax, x2, 2.34, 24, 1, 0.048)
    say(ax, x2, 2.52, 'only when a law is chosen:', size=5.6, ha='left', color=SOFT)
    named(ax, x2, 2.66, 'laws so far', 21)
    cells(ax, x2, 2.73, 21, 1, 0.048)
    named(ax, x2, 2.9, 'types of the neurons', 18)
    cells(ax, x2, 2.97, 18, 1, 0.048)
    named(ax, x2, 3.14, 'synapses: from whom, sign', 108)
    cells(ax, x2, 3.21, 18, 6, 0.048)
    named(ax, x2, 3.61, 'which neuron the output hears', 8)
    cells(ax, x2, 3.68, 8, 1, 0.048)

    say(ax, 4.45, 0.09, '(c) Network', size=8, ha='left', fontweight='bold')
    network_column(ax, 4.5, 0.3, 3.5, Q.FEATURES, Q.OUTPUTS, True)

    say(ax, 5.3, 0.09, '(d) Outputs', size=8, ha='left', fontweight='bold')
    names = ['empty', 'body 1', 'body 2', 'body 3', 'nucleus', 'exciting', 'inhibiting', 'hillock', 'axon', 'marker', 'keep']
    say(ax, 5.3, 0.3, f'decision {d["number"]}: paint', size=6.2, ha='left', color=SOFT)
    bars(ax, 5.3, 0.45, 1.05, names, d['p'], d['chosen'], colors=[PCOL[t] for t in Q.PALETTE] + [None])
    say(ax, 5.3, 1.86, f'decision {move["number"]}: move', size=6.2, ha='left', color=SOFT)
    places = [(int(Q.STEP_Y[k]), int(Q.STEP_X[k]), k) for k in range(8)] + [(0, 0, 9)]
    for dy, dx, k in places:
        v = float(move['p'][k])
        px, py = 5.52 + 0.27 * dx, 2.3 + 0.27 * dy
        ax.add_patch(Rectangle((px, py - 0.12), 0.25, 0.25, fc=plt.cm.Blues(0.08 + 0.75 * v), ec=ORG if k == move['chosen'] else 'white', lw=1.2))
        say(ax, px + 0.125, py, f'{v:.2f}'.lstrip('0') if v < 0.995 else '1.0', size=5.2, color='white' if v > 0.5 else INK)
    say(ax, 6.11, 2.2, 'middle:\nstay', size=5.2, ha='left', color=SOFT)
    say(ax, 5.38, 2.82, f'jump: {float(move["p"][8]):.2f}', size=5.6, ha='left')
    say(ax, 5.3, 3.02, 'other kinds of decision', size=6.2, ha='left', color=SOFT)
    for n, (name, size) in enumerate((('row of a jump', 24), ('column of a jump', 24), ('laws: T, F release', '2, 2'),
                                      ('thresholds', '3, 3, 3'), ('output reads', '2, 2'))):
        say(ax, 5.3, 3.17 + 0.115 * n, name, size=5.6, ha='left')
        say(ax, 6.55, 3.17 + 0.115 * n, str(size), size=5.6, ha='right')
    say(ax, 5.3, 3.86, f'value V = {d["value"]:.1f}', size=6.2, ha='left', fontweight='bold')
    say(ax, 5.3, 4.02, '(score still to come)', size=5.4, ha='left', color=SOFT)
    f.savefig(O + 'focused_painting_net.pdf')
    preview(f, 'focused_painting_net')
    plt.close(f)


def f_decision_assembling():
    """The assembling network in the same way, at one move of an axon."""
    d = recorded_decisions()['assembling']
    on = d['on']
    take = lambda start, stop: [v - start for v in on if start <= v < stop]
    sizes = (9, 24, 24, 9, 7, 9, 4, 126, 112, 100, 21, 21, 3)
    at_ = np.concatenate(([0], np.cumsum(sizes)))
    assert at_[-1] == P.num_features(24)
    kind, row, column, source, item, last, branch, wiring, around, pixels, types, laws, rest = [take(a, b) for a, b in zip(at_, at_[1:])]
    width, height = 6.6, 3.95
    f = plt.figure(figsize=(width, height))
    ax = panel(f, 0, 0, width, height)
    say(ax, 0.02, 0.09, '(a) The state', size=8, ha='left', fontweight='bold')
    state_panel(ax, f, 0.02, 0.2, d['grid'], d['tip'], '')
    say(ax, 0.73, 1.72, f'before decision {d["number"]}: move an axon', size=6, color=SOFT)
    shades = ('#bbbbbb', '#c9ddb9', PCOL[P.AXON], PCOL[P.BODY])
    say(ax, 0.73, 1.92, '5 × 5 pixels around the tip', size=6)
    window(ax, 0.23, 2.0, 0.2, {(v // 4 // 5, v // 4 % 5): shades[v % 4] for v in pixels})
    for n, name in enumerate(('outside the grid', 'another axon', 'this axon', 'neuron body')):
        ax.add_patch(Rectangle((0.08 + 0.72 * (n % 2), 3.14 + 0.14 * (n // 2)), 0.07, 0.07, fc=shades[n], ec='none'))
        say(ax, 0.17 + 0.72 * (n % 2), 3.175 + 0.14 * (n // 2), name, size=5.2, ha='left')

    say(ax, 1.62, 0.09, f'(b) Input: 469 values, {len(on)} are 1 (orange)', size=8, ha='left', fontweight='bold')
    x1, x2 = 1.62, 3.0
    named(ax, x1, 0.27, 'kind of decision', 9)
    cells(ax, x1, 0.34, 9, 1, 0.07, [(0, v) for v in kind])
    named(ax, x1, 0.53, 'row of the tip', 24)
    cells(ax, x1, 0.6, 24, 1, 0.048, [(0, v) for v in row])
    named(ax, x1, 0.77, 'column of the tip', 24)
    cells(ax, x1, 0.84, 24, 1, 0.048, [(0, v) for v in column])
    for n, (name, size, values) in enumerate((('which axon', 9, source), ('neuron or type in question', 7, item),
                                              ('last move', 9, last), ('branch', 4, branch))):
        named(ax, x1, 1.01 + 0.24 * n, name, size)
        cells(ax, x1, 1.08 + 0.24 * n, size, 1, 0.07, [(0, v) for v in values])
    named(ax, x1, 1.99, 'the 25 pixels around the tip', 100)
    cells(ax, x1, 2.06, 25, 4, 0.046, [(v % 4, v // 4) for v in pixels])
    named(ax, x1, 2.37, 'way to each neuron: direction, near', 112)
    cells(ax, x1, 2.44, 16, 7, 0.062, [divmod(v, 16) for v in around])
    named(ax, x2, 0.27, 'synapses so far: from, to, sign', 126)
    cells(ax, x2, 0.34, 14, 9, 0.07, [(v // 2 // 7, v // 2 % 7 * 2 + v % 2) for v in wiring])
    say(ax, x2 + 1.02, 0.65, '9 sources\n× 7 neurons\n× 2 signs', size=5.2, ha='left', color=SOFT)
    named(ax, x2, 1.12, 'types of the neurons', 21)
    cells(ax, x2, 1.19, 21, 1, 0.05, [(0, v) for v in types])
    named(ax, x2, 1.37, 'laws so far (chosen last)', 21)
    cells(ax, x2, 1.44, 21, 1, 0.05, [(0, v) for v in laws])
    named(ax, x2, 1.62, 'never set', 3)
    cells(ax, x2, 1.69, 3, 1, 0.07)

    say(ax, 4.45, 0.09, '(c) Network', size=8, ha='left', fontweight='bold')
    network_column(ax, 4.5, 0.3, 3.3, P.num_features(24), int(P.head_sizes(24).sum()) + 1, False)

    say(ax, 5.3, 0.09, '(d) Outputs', size=8, ha='left', fontweight='bold')
    say(ax, 5.3, 0.3, f'decision {d["number"]}: move the tip', size=6.2, ha='left', color=SOFT)
    names = ['up', 'up right', 'right', 'down right', 'down', 'down left', 'left', 'up left', 'leave a bud', 'end as output']
    bars(ax, 5.3, 0.45, 1.05, names, d['p'], d['chosen'], closed=[k for k in range(10) if not d['mask'] >> k & 1])
    say(ax, 5.3, 1.72, 'other kinds of decision', size=6.2, ha='left', color=SOFT)
    for n, (name, size) in enumerate((('row of a neuron', 24), ('column of a neuron', 24), ('type of a neuron', 3), ('side of its hillock', 4),
                                      ('sign of a synapse', 2), ('laws: T, F release', 2), ('thresholds', 3), ('output reads', 2))):
        say(ax, 5.3, 1.88 + 0.12 * n, name, size=5.6, ha='left')
        say(ax, 6.55, 1.88 + 0.12 * n, str(size), size=5.6, ha='right')
    say(ax, 5.3, 2.98, f'value V = {d["value"]:.2f}', size=6.2, ha='left', fontweight='bold')
    say(ax, 5.3, 3.14, '(reward expected)', size=5.4, ha='left', color=SOFT)
    f.savefig(O + 'focused_assembling_net.pdf')
    preview(f, 'focused_assembling_net')
    plt.close(f)


def f_tuning():
    """One learned universe (strict layers, seed 1000) changed in one place at a time: a pixel erased, an axon pixel
    added beside the tissue, or other laws."""
    from perceptron_tuning import law_sets, solves
    run = next(r for r in load('perceptron')['runs'] if r['kind'] == 'strict' and r['seed'] == 1000)
    grid, laws = run['solution'][0], run['solution'][1]
    n = len(grid)
    oy, ox = np.argwhere(grid == P.OUT)[0]
    row, ca, cb = seed_cells(n)
    fixed = np.isin(grid, (P.OUT, P.INPUT))
    fixed[row, [ca, cb]] = True
    erased, added = np.zeros((n, n), int), np.zeros((n, n), int)          # 1: XOR survives, 2: XOR is lost
    trial = grid.copy()
    for y in range(1, n - 1):
        for x in range(1, n - 1):
            t = grid[y, x]
            if fixed[y, x] or (t == P.EMPTY and (grid[y - 1:y + 2, x - 1:x + 2] == P.EMPTY).all()):
                continue
            where = added if t == P.EMPTY else erased
            trial[y, x] = P.AXON if t == P.EMPTY else P.EMPTY
            where[y, x] = 1 if solves(trial, laws, n, oy, ox) else 2
            trial[y, x] = t
    types = {int(t) - P.BODY for t in np.unique(grid) if P.BODY <= t < P.BODY + P.TYPES}
    works = np.array([solves(grid, other, n, oy, ox) for other in law_sets(types)])
    assert (erased > 0).sum() == run['pixels'][0][0] and works.sum() == run['laws'][0] and len(works) == run['laws'][1] == 432

    f = plt.figure(figsize=(6.6, 2.85))
    keep, lost, tissue = '#a9c6ea', ORG, '#d4d4d4'
    for x0, marks, name in ((0.0, erased, '(a) One pixel erased'), (2.22, added, '(b) One axon pixel added')):
        title(panel(f, x0, 0, 2.1, .25), name)
        ax = panel(f, x0, .25, 2.05, 2.05)
        ax.add_patch(Rectangle((0, 0), 2.05, 2.05, fc='#fafafa', ec=FAINT, lw=0.6))
        s = 2.05 / n
        for y in range(n):
            for x in range(n):
                color = None
                if marks[y, x]:
                    color = keep if marks[y, x] == 1 else lost
                elif marks is added and grid[y, x] != P.EMPTY and not fixed[y, x]:
                    color = tissue
                if fixed[y, x]:
                    color = INK
                if color:
                    ax.add_patch(Rectangle((x * s, y * s), s * .92, s * .92, fc=color, lw=0))
        count = f'XOR survives {int((marks == 1).sum())} of {int((marks > 0).sum())}'
        say(ax, 1.02, 2.17, count, size=6.8)
    title(panel(f, 4.5, 0, 2.1, .25), '(c) Every setting of the laws')
    ax = panel(f, 4.5, .25, 2.1, 2.6)
    cw, ch = 1.9 / 16, 2.05 / 27
    for k, good in enumerate(works):                    # law_sets: the 16 releases and readings outside, thresholds inside
        ends, th = divmod(k, 27)
        ax.add_patch(Rectangle((0.14 + ends * cw, th * ch), cw * .85, ch * .8, fc=ORG if good else '#e3e3e3', lw=0))
    say(ax, 0.04, 1.02, 'thresholds of the three neuron types (27)', size=6, color=SOFT, rotation=90)
    say(ax, 1.09, 2.17, f'XOR under {int(works.sum())} of {len(works)} (orange)', size=6.8)
    say(ax, 1.09, 2.3, 'columns: what T, F and the output mean (16)', size=6, color=SOFT)
    key = panel(f, 0, 2.55, 4.3, .25)
    for x, color, text in ((0.05, keep, 'change leaves XOR intact'), (1.55, lost, 'change breaks XOR'),
                           (2.8, tissue, 'tissue'), (3.45, INK, 'input, output')):
        key.add_patch(Rectangle((x, .07), .09, .09, fc=color, lw=0))
        say(key, x + .13, .115, text, size=6.2, ha='left')
    f.savefig(O + 'focused_tuning.pdf', bbox_inches='tight', pad_inches=.03)
    preview(f, 'focused_tuning')
    plt.close(f)


if __name__ == '__main__':
    f_intro()
    f_background()
    f_built()
    f_process()
    f_decision_assembling()
    f_decision_painting()
    f_tuning()
    if all(os.path.exists(os.path.join(RECORDED, n + '.npz')) for n, _, _ in RUNS):
        f_plasticity()
