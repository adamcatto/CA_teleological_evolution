"""
Videos of the initial grids that one run tries, from outs/plasticity/NAME.npz (see record.py).

  python paper/plasticity/render.py                    # docs/plasticity/NAME.mp4, .jpg (still) and .gif (short, for the README)
  python paper/plasticity/render.py particles          # some of them
  python paper/plasticity/render.py --stills FOLDER    # only a few frames, to look at

Left: the initial grid of one trial. Right: all initial grids of the last WINDOW trials on top of each other; a pixel is the
brighter the more of them have something there. The first trials come one by one, then the video skips more and more of them.
"""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from backend.vocabulary import PERCEPTRON_COLORS, PARTICLE_COLORS  # noqa: E402

DATA, DOCS = os.path.join(ROOT, "outs", "plasticity"), os.path.join(ROOT, "docs", "plasticity")
TITLES = {
    "circuits": "Evolved circuits", "pixels": "Evolved pixels and 3x3 rules", "particles": "Evolved particles",
    "blank": "Learning from a blank grid", "strict": "Learned perceptron, strict layers",
    "relaxed": "Learned perceptron, relaxed", "painter": "Learning to paint every pixel",
}
EMPTY, TRUE, INPUT = 1, 2, 5
WINDOW = 2000
RATE, SECONDS = 10, 42                      # trials shown per second, and for how long
W, H, SIDE, LEFT, TOP = 1280, 720, 528, 74, 92
RIGHT = W - LEFT - SIDE
BACK, INK, SOFT, GREEN = (15, 17, 21), (230, 233, 238), (150, 156, 164), (129, 201, 149)

PALETTE = np.zeros((32, 3), dtype=np.uint8)
for token, colour in {**PARTICLE_COLORS, **PERCEPTRON_COLORS}.items():
    PALETTE[token] = colour


def font(size):
    import matplotlib
    return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf"), size)


BIG, SMALL, TINY = font(25), font(18), font(14)


def with_inputs(name, grids):
    """The places of the two truth values, which differ from case to case, in blue."""
    n = grids.shape[-1]
    if name == "circuits":                                  # there the whole input neuron holds the value
        grids[grids == INPUT] = TRUE
    elif name == "pixels":
        grids[..., [31 * n // 64, 33 * n // 64], 2] = TRUE
    else:
        grids[..., 2, [n // 4, n - 1 - n // 4]] = TRUE
    return grids


def schedule(count, first):
    """Trials to show (from 0): one by one, then further and further apart; always the first that solves XOR."""
    frames = RATE * SECONDS
    f = np.arange(frames)
    shown = np.round(f + (count - frames) * (f / (frames - 1)) ** 2).astype(int)
    return np.unique(np.append(shown, first))


def tile(rgb, n):
    """Pixels with thin gaps, as an image of SIDE pixels."""
    px = SIDE // n
    big = np.repeat(np.repeat(rgb, px, axis=0), px, axis=1)
    big[px - 1::px], big[:, px - 1::px] = (30, 33, 40), (30, 33, 40)
    return Image.fromarray(big)


def overlay(grids):
    there = grids != EMPTY
    share = there.mean(axis=0)[..., None]
    colour = (PALETTE[grids] * there[..., None]).sum(axis=0, dtype=np.uint32) / np.maximum(there.sum(axis=0), 1)[..., None]
    return (PALETTE[EMPTY] + (colour - PALETTE[EMPTY]) * share ** 0.6).astype(np.uint8)


def frames(name):
    """(image, how many frames it stays) in order."""
    data = np.load(os.path.join(DATA, f"{name}.npz"))
    grids, correct = with_inputs(name, data["grids"]), data["correct"]
    final = with_inputs(name, data["final"].copy())
    count, n = len(grids), grids.shape[-1]
    solved = correct == 4
    first = int(np.argmax(solved))
    side = SIDE // n * n

    base = Image.new("RGB", (W, H), BACK)
    d = ImageDraw.Draw(base)
    d.text((LEFT, 20), TITLES[name], fill=INK, font=BIG)
    d.text((RIGHT, 62), f"last {WINDOW:,} trials on top of each other", fill=SOFT, font=SMALL)
    x0, x1, y0, y1 = LEFT, W - LEFT, 652, 690               # how many trials solve XOR, over the whole run
    bins = np.array_split(solved, 200)
    height = [b.mean() for b in bins]
    for i, h in enumerate(height):
        a, b = x0 + (x1 - x0) * i / 200, x0 + (x1 - x0) * (i + 1) / 200
        d.rectangle([a, y1 - h * (y1 - y0), b, y1], fill=(66, 112, 80))
    d.line([x0, y1, x1, y1], fill=(70, 76, 86))
    d.text((x0, 634), "share of trials that solve XOR, over the run (full height: all)", fill=SOFT, font=TINY)
    d.text((x0, 695), "trial 1", fill=SOFT, font=TINY)
    d.text((x1, 695), f"{count:,}", fill=SOFT, font=TINY, anchor="ra")

    def image(k, grid, text, colour, note=None, when="trial"):
        im = base.copy()
        d = ImageDraw.Draw(im)
        d.text((W - LEFT, 20), f"{when} {k + 1:,}{' trials' if when == 'after' else ''}", fill=INK, font=BIG, anchor="ra")
        d.text((LEFT, 62), note or "initial grid", fill=GREEN if note else SOFT, font=SMALL)
        d.text((LEFT + side, 62), text, fill=colour, font=SMALL, anchor="ra")
        im.paste(tile(PALETTE[grid], n), (LEFT, TOP))
        im.paste(tile(overlay(grids[max(0, k + 1 - WINDOW):k + 1]), n), (RIGHT, TOP))
        if colour == GREEN:
            d.rectangle([LEFT - 4, TOP - 4, LEFT + side + 2, TOP + side + 2], outline=GREEN, width=3)
        x = x0 + (x1 - x0) * (k + 1) / count
        d.line([x, y0 - 2, x, y1 + 4], fill=INK, width=2)
        return im

    for k in schedule(count, first):
        ok = solved[k]
        yield image(k, grids[k], f"{correct[k]} of 4 right", GREEN if ok else SOFT,
                    "first one that solves XOR" if k == first else None), 2 * RATE if k == first else 1
    yield image(count - 1, final, "4 of 4 right", GREEN, "where the run ends", "after"), 4 * RATE


def render(name):
    os.makedirs(DOCS, exist_ok=True)
    path = os.path.join(DOCS, name)
    video = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                              "-r", str(RATE), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "24", "-pix_fmt",
                              "yuv420p", "-movflags", "+faststart", path + ".mp4"], stdin=subprocess.PIPE)
    small = []
    for i, (im, hold) in enumerate(frames(name)):
        for _ in range(hold):
            video.stdin.write(im.tobytes())
        if hold > 1 or i % 3 == 0:                          # the GIF has a third of the trials
            small.append((im.resize((W // 2, H // 2), Image.BOX), hold))
    video.stdin.close()
    assert video.wait() == 0
    im.save(path + ".jpg", quality=88)
    palette = small[-1][0].quantize(96)
    images = [s.quantize(palette=palette, dither=0) for s, _ in small]
    images[0].save(path + ".gif", save_all=True, append_images=images[1:], loop=0,
                   duration=[100 * h if h > 1 else 120 for _, h in small])
    print(name, *(f"{e} {os.path.getsize(path + e) / 1e6:.1f} MB" for e in (".mp4", ".gif", ".jpg")), flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--stills"]:
        for name in args[2:] or TITLES:
            shown = [im for im, _ in frames(name)]
            picked = [shown[int(p * (len(shown) - 1))] for p in (0.02, 0.35, 0.6, 0.8, 0.93, 1)]
            sheet = Image.new("RGB", (3 * W // 2, H))
            for i, im in enumerate(picked):
                sheet.paste(im.resize((W // 2, H // 2)), (i % 3 * W // 2, i // 3 * H // 2))
            sheet.save(os.path.join(args[1], f"{name}.png"))
    else:
        from multiprocessing import Pool
        with Pool(3) as pool:
            pool.map(render, args or list(TITLES), chunksize=1)
