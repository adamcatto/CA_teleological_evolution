"""
Figures of the focused paper (paper/focused_paper/). Figure drafts, to be revised with the text.

  python paper/analysis/focused_figures.py            # focused_intro.pdf and, if the recordings exist, focused_plasticity.pdf
  NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python paper/plasticity/record.py strict
                                                      # recording needed for the second one (a few minutes); with more
                                                      # threads the run differs from the one stored in paper/data/
  python paper/plasticity/record.py painter RUN.bin   # and this one (the painter's episodes, seed 41)
"""
import os
import sys

from figures import *  # noqa: F401,F403  (palette, drawing of grids, data loading)
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle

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
             (1, 0, 'goal-directed learning\n(this paper)', BLUEFILL, BLUE, 'bold'),
             (0, 1, 'brute contingency', PALE, FAINT, 'normal'),
             (1, 1, 'multiverse and\nselection effects;\ncosmological\nnatural selection;\na universe that\nlearns unsupervised', PALE,
              FAINT, 'normal'))
    for col, row, text, fc, ec, weight in cells:
        box(ax, left + col * cw + 0.025, top + row * ch + 0.025, cw - 0.05, ch - 0.05, fc, ec, 1.2 if ec == BLUE else 0.6)
        say(ax, left + (col + 0.5) * cw, top + (row + 0.5) * ch, text, fontweight=weight, size=6.4)


def grid_in(f, x, y, side, g):
    """A 24 x 24 grid drawn in the paper's colours, placed in inches."""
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
    b.add_patch(Circle((out[1], out[0]), 1.7, fill=False, ec=ORG, lw=1.4))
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


if __name__ == '__main__':
    f_intro()
    if all(os.path.exists(os.path.join(RECORDED, n + '.npz')) for n, _, _ in RUNS):
        f_plasticity()
