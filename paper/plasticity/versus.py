"""
A video of two runs side by side: the initial grid of the same trial in both, and below it what changed since the last frame.

  python paper/plasticity/versus.py LEFT.bin "Title" RIGHT.bin "Title" NAME     # docs/plasticity/NAME.mp4, .jpg

The files are the painted grids that painter_runs.py or paint.py saved. Frames are single trials, one per batch or fewer, so
what changes between two frames is chance and learning together. Tissue that stayed is shown in its colour, and pixels that
changed since the last frame are marked in white in the lower row.
"""
import os, subprocess, sys

from render import BACK, BIG, DOCS, EMPTY, GREEN, INK, PALETTE, ROOT, SMALL, SOFT, TINY, with_inputs
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, ROOT)
from backend.neural import painter as Q  # noqa: E402

W, H, RATE, SIDE, HALF, FRAMES = 1280, 720, 10, 408, 168, 420


def load(path):
    first = [(u.episodes, u.grids[0].copy(), int(u.facts[0, Q.RIGHT]) % 5) for u in Q.EpisodeFile(path)
             if u.episodes <= Q.PainterConfig().max_episodes]
    return [f[0] for f in first], with_inputs("painter", np.array([f[1] for f in first])), [f[2] for f in first]


def tile(rgb, side):
    px = side // len(rgb)
    big = np.repeat(np.repeat(rgb, px, axis=0), px, axis=1)
    big[px - 1::px], big[:, px - 1::px] = (30, 33, 40), (30, 33, 40)
    return Image.fromarray(big)


def frames(runs, titles):
    length = max(len(r[0]) for r in runs)
    shown = np.unique(np.round(np.linspace(0, length - 1, FRAMES)).astype(int))
    last = [None, None]
    counts = [[], []]
    for k in shown:
        im = Image.new("RGB", (W, H), BACK)
        d = ImageDraw.Draw(im)
        for side, ((episodes, grids, right), title) in enumerate(zip(runs, titles)):
            x, i = 60 + side * 620, min(k, len(grids) - 1)
            grid = grids[i]
            d.text((x, 18), title, fill=INK, font=BIG)
            d.text((x, 54), f"grid {episodes[i] - Q.PainterConfig().batch + 1:,}" + ("  (run has ended)" if k > i else ""), fill=SOFT, font=SMALL)
            d.text((x + SIDE, 54), f"{right[i]} of 4 right", fill=GREEN if right[i] == 4 else SOFT, font=SMALL, anchor="ra")
            im.paste(tile(PALETTE[grid], SIDE), (x, 84))
            changed = np.zeros_like(grid, dtype=bool) if last[side] is None else grid != last[side]
            rgb = np.where(changed[..., None], 235, PALETTE[EMPTY] + (PALETTE[grid].astype(int) - PALETTE[EMPTY]) // 3).astype(np.uint8)
            im.paste(tile(rgb, HALF), (x, 520))
            last[side] = grid
            if k > i:                                       # a run that has ended has no next grid
                d.text((x + HALF + 18, 536), "no further trials", fill=SOFT, font=TINY)
                continue
            counts[side].append(int(changed.sum()))
            recent = np.mean(counts[side][-20:])
            d.text((x + HALF + 18, 536), "changed since the last frame", fill=SOFT, font=TINY)
            d.text((x + HALF + 18, 560), f"{int(changed.sum())} pixels", fill=INK, font=BIG)
            d.text((x + HALF + 18, 604), f"average of the last 20: {recent:.0f}", fill=SOFT, font=TINY)
        yield im


if __name__ == "__main__":
    a, ta, b, tb, name = sys.argv[1:]
    path = os.path.join(DOCS, name)
    video = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(RATE), "-i", "-",
                              "-c:v", "libx264", "-preset", "slow", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path + ".mp4"],
                             stdin=subprocess.PIPE)
    for im in frames([load(a), load(b)], [ta, tb]):
        video.stdin.write(im.tobytes())
    video.stdin.close()
    assert video.wait() == 0
    im.save(path + ".jpg", quality=88)
    print(path, os.path.getsize(path + ".mp4"))
