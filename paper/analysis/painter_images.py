"""Images of the network that paints whole grids, for the README, from data/painter.pkl.xz (see painter_runs.py)."""
import lzma, os, pickle

from perceptron_images import IMAGES, animation, rows
from paths import DATA
import numpy as np
from backend.neural import painter as Q
from backend.neural.painter_solution import check


def curve(runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(runs), figsize=(2.9 * len(runs), 3), dpi=170, sharey=True, squeeze=False)
    for ax, run in zip(axes[0], runs):
        x = np.array([e for e, _, _ in run["log"]]) / 1000
        facts = np.array([f for _, f, _ in run["log"]])
        for y, color, label in ((facts[:, Q.FORMED] / 5, "#8a8f86", "neurons complete (of 5)"),
                                (facts[:, Q.COMBINE] / 3, "#f47230", "neurons that combine A and B (of 3)"),
                                (np.array([t[4] / t.sum() for _, _, t in run["log"]]), "#257de0", "grids that compute XOR")):
            ax.plot(x, 100 * y, color=color, lw=1.8, label=label)
        ax.set_title(f"seed {run['seed']}", fontsize=10, color="#333333")
        ax.set_xlabel("grids painted (thousands)", color="#666666")
        ax.set_ylim(0, 102)
        ax.set_xlim(0, x[-1])
        ax.grid(axis="y", color="#e6e6e6", lw=.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#666666", length=0)
    axes[0, 0].set_ylabel("%", color="#666666")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center", labelcolor="#191919", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(path)


if __name__ == "__main__":
    with lzma.open(os.path.join(DATA, "painter.pkl.xz")) as f:
        data = pickle.load(f)
    shown = [r for r in data["runs"] if r["solution"]][:4]
    rows(dict(first=data["first"], runs=shown), os.path.join(IMAGES, "painter-steps.png"))
    grid, laws = shown[0]["solution"]
    animation(check(grid, laws, examine=False)[0], grid, os.path.join(IMAGES, "painter.gif"))
    curve(data["runs"], os.path.join(IMAGES, "painter-learning.png"))
