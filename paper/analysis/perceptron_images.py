"""
Images of the spatial perceptron for the README: two rows of four grids, the learning curve and an animation, from
data/perceptron_example.pkl.xz. `python paper/analysis/perceptron_images.py collect` first repeats those runs.
"""
import lzma, os, pickle, sys

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
from paths import DATA, ROOT  # noqa: E402

sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
from backend.neural import perceptron as P  # noqa: E402
from backend.neural.perceptron_solution import CASES, cases_of, check  # noqa: E402
from backend.vocabulary import PERCEPTRON_COLORS as COLORS  # noqa: E402

FILE = os.path.join(DATA, "perceptron_example.pkl.xz")
IMAGES = os.path.join(ROOT, "docs", "images")
# The runs that are shown: consecutive seeds from 0, the first four that succeed
SHOWN = {"relaxed": ((), (0, 5, 9, 11)), "strict": ((2, 2), (0, 1, 2, 3))}
N = 24


def first_steps(layers, seed=0, count=4):
    """The first episodes that the untrained network of a seed plays: (step, right cases, grid)."""
    level, sizes = P.PerceptronConfig(layers=layers).level, P.head_sizes(N)
    net, start = P.new_network(P.num_features(N), sizes, seed), np.random.default_rng(seed).integers(1 << 24)
    out = []
    for k in range(1, count + 1):                           # episode k is the last one of a chunk with k episodes
        s = P.blank(N)
        P.play_batch(net, N, 4, level, sizes, P.new_buffer(100_000, P.ACTIVE), 8 * k, 2000, s, .2, .5, .25, start)
        out.append((k, int(P.answers(*s[1:], 4, bool((s[0] == P.OUT).any()))), s[0]))
    return out


def learn(job):
    layers, seed = job
    log = []
    ok, episodes, _, solution = P.train(P.strict_config(layers, seed=seed) if layers else P.PerceptronConfig(seed=seed),
                                        lambda u: log.append((u.episodes, u.tally, u.share)))
    return dict(seed=seed, solved=ok, episodes=episodes, solution=solution, log=log)


def collect():
    from multiprocessing import get_context
    out = {}
    with get_context("spawn").Pool(4) as pool:
        for name, (layers, seeds) in SHOWN.items():
            runs = pool.map(learn, [(layers, s) for s in seeds], chunksize=1)
            out[name] = dict(first=first_steps(layers), runs=runs)
    with lzma.open(FILE, "wb") as f:
        pickle.dump(out, f)


def font(size):
    import matplotlib
    from PIL import ImageFont
    return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf"), size)


def draw(d, grid, x0, y0, px, changed=None):
    n = len(grid)
    d.rectangle([x0, y0, x0 + n * px, y0 + n * px], fill=(43, 48, 59))
    for y in range(n):
        for x in range(n):
            box = [x0 + x * px, y0 + y * px, x0 + x * px + px - 2, y0 + y * px + px - 2]
            d.rectangle(box, fill=COLORS[int(grid[y, x])])
            if changed is not None and changed[y, x]:
                d.rectangle(box, outline=(255, 255, 255))


def rows(example, path, px=12, gap=24, top=34):
    """First row: what the untrained network draws first. Second row: learned grids."""
    from PIL import Image, ImageDraw
    side = N * px
    im = Image.new("RGB", (4 * side + 5 * gap, 2 * (side + top) + gap), (15, 17, 21))
    d = ImageDraw.Draw(im)
    tiles = [(f"step {k}: {c} of 4 right", g) for k, c, g in example["first"]]
    tiles += [(f"seed {r['seed']}, step {round(r['episodes'] / 1000)}k: 4 of 4", r["solution"][0]) for r in example["runs"]]
    for i, (text, grid) in enumerate(tiles):
        x, y = gap + i % 4 * (side + gap), top + i // 4 * (side + top)
        d.text((x, y - 23), text, fill=(220, 224, 230), font=font(15))
        draw(d, grid, x, y, px)
    im.save(path)


def animation(ca, grid, path, px=11, gap=22, top=30):
    from PIL import Image, ImageDraw
    side, images, out = N * px, [], tuple(np.argwhere(grid == P.OUT)[0])
    frames = [cases_of(f, N) for f in ca.history]
    letter = {P.TRUE: "T", P.FALSE: "F"}
    for t, f in enumerate(frames):
        im = Image.new("RGB", (2 * side + 3 * gap, 2 * (side + top) + 2 * gap), (15, 17, 21))
        d = ImageDraw.Draw(im)
        for c in range(4):
            x, y = gap + c % 2 * (side + gap), gap // 2 + top + c // 2 * (side + top + gap // 2)
            draw(d, f[c], x, y, px, f[c] != frames[t - 1][c] if t else None)
            answer = letter.get(int(f[c][out]))
            d.text((x, y - 22), f"A={letter[CASES[c][0]]}  B={letter[CASES[c][1]]}", fill=(220, 224, 230), font=font(15))
            d.text((x + side, y - 22), f"output {answer or '–'}", fill=(129, 201, 149) if answer else (125, 130, 136),
                   font=font(15), anchor="ra")
        images.append(im)
    palette = images[len(images) // 2].quantize(128)
    images = [i.quantize(palette=palette, dither=0) for i in images]
    images[0].save(path, save_all=True, append_images=images[1:], loop=0,
                   duration=[900] + [110] * (len(images) - 2) + [2500])


def curve(log, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.array([e for e, _, _ in log]) / 1000
    share = np.array([100 * t.sum(axis=0) / t.sum() for _, t, _ in log])
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=200)
    ax.plot(x, share[:, 3], color="#f47230", lw=2, label="3 of 4 cases right (all that one layer can do)")
    ax.plot(x, share[:, 4], color="#257de0", lw=2, label="4 of 4: XOR")
    ax.set_xlabel("episodes played (thousands)", color="#666666")
    ax.set_ylabel("% of episodes", color="#666666")
    ax.set_ylim(0, 100)
    ax.set_xlim(0, x[-1])
    ax.grid(axis="y", color="#e6e6e6", lw=.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666", length=0)
    ax.legend(frameon=False, loc="upper left", labelcolor="#191919")
    fig.tight_layout()
    fig.savefig(path)


if __name__ == "__main__":
    if sys.argv[1:] == ["collect"]:
        collect()
    with lzma.open(FILE) as f:
        data = pickle.load(f)
    for name, suffix in (("relaxed", ""), ("strict", "-strict")):
        rows(data[name], os.path.join(IMAGES, f"perceptron{suffix}-steps.png"))
        solution = data[name]["runs"][0]["solution"]
        animation(check(solution, 4)[0], solution[0], os.path.join(IMAGES, f"perceptron{suffix}.gif"))
    curve(data["relaxed"]["runs"][0]["log"], os.path.join(IMAGES, "perceptron-learning.png"))
