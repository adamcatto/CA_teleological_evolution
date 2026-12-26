"""Figures about GRPO and smoothness, from data/painter_variants.pkl.xz and data/smoothness.pkl.xz: figs/grpo*.pdf, figs/smooth*.pdf"""
from figures import *
from backend.neural import painter as Q
from painter_variants import SEEDS
NAMES = {'ppo': 'PPO', 'grpo-steps': 'GRPO, per move', 'ppo-total': 'PPO, per grid', 'grpo': 'GRPO, per grid', 'ppo-kl0.1': 'KL 0.1', 'ppo-kl0.03': 'KL 0.03',
         'ppo-structure0.1': 'structure 0.1', 'ppo-structure0.03': 'structure 0.03'}
COLOR = {'ppo': '#222222', 'grpo-steps': BLUE, 'ppo-total': '#999999', 'grpo': ORG, 'ppo-kl0.1': BLUE, 'ppo-kl0.03': '#7fb2ee', 'ppo-structure0.1': ORG, 'ppo-structure0.03': '#f7a880'}
D = load('painter_variants')
runs = lambda v: [r for r in D if r['variant'] == v]
LAST = Q.PainterConfig().max_episodes // Q.PainterConfig().batch


def track(r, values):
    """One number per batch, smoothed over 20 batches; a run that ended early keeps its last value."""
    v = np.asarray(values, float); v = np.where(np.isnan(v), 8, v)
    v = np.concatenate([v, np.full(LAST - len(v), v[-10:].mean())])
    return np.convolve(np.pad(v, 10, mode='edge'), np.ones(21) / 21, 'valid')


fact = lambda k, unit=1: lambda r: [m[k] / unit for _, m, _ in r['log']]
step = lambda k: lambda r: r['steps'][:, k]


def panel(ax, variants, get, title, label):
    x = np.arange(1, LAST + 1) * .256
    for v in variants:
        y = np.array([track(r, get(r)) for r in runs(v)])
        for q in y: ax.plot(x, q, color=COLOR[v], lw=.5, alpha=.4)
        ax.plot(x, y.mean(axis=0), color=COLOR[v], lw=1.8, label=NAMES[v])
    ax.set_xlim(0, 256); ax.grid(axis='y', color='#eee', lw=.5); ax.set_title(title); ax.set_ylabel(label); ax.set_xlabel('grids painted (thousands)', labelpad=1)


def save(f, name): f.savefig(O + name + '.pdf', bbox_inches='tight', pad_inches=.03); plt.close(f)


def f_grpolearn():
    f, axs = plt.subplots(1, 3, figsize=(6.6, 2.35), gridspec_kw=dict(wspace=.38, left=.07, right=.99, top=.78, bottom=.17))
    V = ('ppo', 'grpo-steps', 'ppo-total', 'grpo')
    panel(axs[0], V, fact(Q.SCORE), '(a) Score', 'score of a grid'); axs[0].set_ylim(-60, 155)
    panel(axs[1], V, fact(Q.FORMED), '(b) Complete neurons', 'per grid'); axs[1].set_ylim(0, 6.2)
    panel(axs[2], V, fact(Q.COMBINE), '(c) Stages towards XOR', 'stage (of 3)'); axs[2].set_ylim(-.05, 3.1)
    f.legend(*axs[0].get_legend_handles_labels(), ncol=4, loc='upper center', fontsize=6.8); save(f, 'grpolearn')


def f_grpogrids():
    f, axs = plt.subplots(2, 4, figsize=(6.6, 3.75), gridspec_kw=dict(wspace=.05, hspace=.16, left=0, right=1, top=.945, bottom=0))
    for row, v in zip(axs, ('grpo', 'grpo-steps')):
        for ax, s in zip(row, SEEDS):
            *_, u = Q.EpisodeFile(os.path.join(ROOT, 'outs', v, f'painter_{s}.bin'))
            i = int(np.argsort(u.facts[:, Q.SCORE])[len(u.grids) // 2])        # the grid with the median score of the last batch
            pdraw(ax, u.grids[i], True); ax.set_title(f"seed {s}: {int(u.facts[i, Q.RIGHT]) % 5}/4 correct", fontsize=6.9, loc='center', pad=3, fontweight='normal')
    save(f, 'grpogrids')


def f_smooth():
    f, axs = plt.subplots(2, 2, figsize=(6.6, 4.3), gridspec_kw=dict(wspace=.22, hspace=.42, left=.07, right=.99, top=.89, bottom=.09))
    V = ('ppo', 'ppo-kl0.03', 'ppo-kl0.1', 'ppo-structure0.03', 'ppo-structure0.1')
    panel(axs[0, 0], V, step(0), '(a) Changed pixels', 'per trial'); axs[0, 0].set_ylim(0, 215)
    panel(axs[0, 1], V, step(1), '(b) Structural similarity', 'SSIM'); axs[0, 1].set_ylim(0, 1)
    panel(axs[1, 0], V, step(2), '(c) Movement of neurons', 'pixels per trial'); axs[1, 0].set_ylim(0, 6.5)
    panel(axs[1, 1], V, fact(Q.SCORE), '(d) Score', 'score of a grid'); axs[1, 1].set_ylim(-60, 155)
    f.legend(*axs[0, 0].get_legend_handles_labels(), ncol=5, loc='upper center', fontsize=6.8); save(f, 'smooth')


if __name__ == '__main__':
    f_grpolearn(); f_grpogrids(); f_smooth()
