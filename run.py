"""Plays the patrol and scores the five memories.
    .venv/bin/python run.py play [episodes]     writes results/episodes.jsonl (one line per episode and setting)
    .venv/bin/python run.py report              prints the table, writes results/summary.json and results/chart.png"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from memory import METHODS
from world import F, GONE, H, HZ, LAP_S, NAMES, W, Room

OUT = Path(__file__).resolve().parent / "results"
MIN_PIXELS = 25
DEPTH_NOISE = .015                       # metres, per pixel, in every setting
BLOCK = 2 * HZ                           # a "run" of misses lasts 2 s
# setting: (chance the detector misses an object, do misses come in runs, position error in metres, heading error in degrees)
SETTINGS = {"perfect detector": (0, False, 0, 0), "30% missed, at random": (.3, False, 0, 0), "30% missed, in 2 s runs": (.3, True, 0, 0),
            "30% in runs, pose 2 cm / 0.5 deg": (.3, True, .02, .5), "30% in runs, pose 5 cm / 1.5 deg": (.3, True, .05, 1.5)}
MAIN = "30% missed, in 2 s runs"


def believed_pose(pos, rot, sp, sa, rng):
    if not sp and not sa:
        return pos, rot
    a = np.radians(rng.normal(0, sa))
    c, s = np.cos(a), np.sin(a)
    return pos + np.r_[rng.normal(0, sp, 2), 0], np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ rot


def detect(seg, depth, gid, pos, rot):
    """Pixel masks to 3D centres, using the pose the robot believes it has."""
    found = {}
    for i, g in enumerate(gid):
        v, u = np.nonzero(seg == g)
        if len(u) < MIN_PIXELS:
            continue
        z = np.median(depth[v, u])
        c = np.array([(u.mean() + .5 - W / 2) * z / F, -(v.mean() + .5 - H / 2) * z / F, -z])
        found[i] = rot @ c + pos
    return found


def episode(seed, makers=None, settings=None):
    """`makers` maps a label to a function that builds a memory; by default the five methods."""
    makers = makers or {M.name: M for M in METHODS}
    settings = settings or SETTINGS
    room = Room(seed)
    noise = np.random.default_rng([seed, 99])
    rngs = {s: np.random.default_rng([seed, k]) for k, s in enumerate(SETTINGS)}
    mem = {s: [make(len(NAMES)) for make in makers.values()] for s in settings}
    score = {s: np.zeros((len(makers), 3), int) for s in settings}          # right, wrong, don't know (object is there)
    false_left = {s: np.zeros(len(makers), int) for s in settings}
    n_log = {s: [0] * len(makers) for s in settings}
    blocks = {s: rngs[s].random((room.n_frames // BLOCK + 1, len(NAMES))) for s in settings}
    visible = set()
    for f in range(room.n_frames):
        t = f / HZ
        room.step(t, visible)
        pos, rot, depth, seg = room.look(t)
        visible = {i for i, g in enumerate(room.gid) if (seg == g).any()}
        depth = depth + noise.normal(0, DEPTH_NOISE, depth.shape)
        for s in settings:
            miss, runs, sp, sa = SETTINGS[s]
            rng = rngs[s]
            p, r = believed_pose(pos, rot, sp, sa, rng)
            draw = blocks[s][f // BLOCK] if runs else rng.random(len(NAMES))
            det = {i: q for i, q in detect(seg, depth, room.gid, p, r).items() if draw[i] >= miss}
            for k, m in enumerate(mem[s]):
                m.update(t, det, depth, p, r)
                for (_, i, what, table) in m.log[n_log[s][k]:]:
                    false_left[s][k] += what == "left" and room.table[i] == table
                n_log[s][k] = len(m.log)
            if t >= LAP_S and f % (5 * HZ) == 0:
                for k, m in enumerate(mem[s]):
                    for i in range(len(NAMES)):
                        a, g = m.where(i), room.table[i]
                        score[s][k, 0 if a == g else (2 if a == GONE else 1)] += 1
    return [{"seed": seed, "setting": s, "changes": len(room.changes),
             "score": {n: score[s][k].tolist() for k, n in enumerate(makers)},
             "false_left": {n: int(false_left[s][k]) for k, n in enumerate(makers)}} for s in settings]


def play(n):
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as ex, (OUT / "episodes.jsonl").open("w") as f:
        for k, rows in enumerate(ex.map(episode, range(n)), 1):
            f.writelines(json.dumps(r) + "\n" for r in rows)
            f.flush()
            if k % 5 == 0:
                print(k, "/", n, flush=True)


def report():
    rows = [json.loads(x) for x in (OUT / "episodes.jsonl").read_text().splitlines()]
    rng = np.random.default_rng(0)
    names = [M.name for M in METHODS]
    out = {}
    for s in SETTINGS:
        e = [r for r in rows if r["setting"] == s]
        share = np.array([[np.array(r["score"][n]) / sum(r["score"][n]) for n in names] for r in e]) * 100
        pick = rng.integers(len(e), size=(5000, len(e)))
        ci = lambda v: [round(float(x), 1) for x in np.percentile(v[pick].mean(1), [2.5, 97.5])]
        st, nd, ls = names.index("seen through"), names.index("not detected"), names.index("last seen")
        out[s] = {"episodes": len(e), "changes": sum(r["changes"] for r in e),
                  **{n: {"right": round(share[:, k, 0].mean(), 1), "wrong": round(share[:, k, 1].mean(), 1), "dont_know": round(share[:, k, 2].mean(), 1),
                         "said_left_but_there": sum(r["false_left"][n] for r in e)} for k, n in enumerate(names)},
                  "right: seen through - not detected": [round((share[:, st, 0] - share[:, nd, 0]).mean(), 1), ci(share[:, st, 0] - share[:, nd, 0])],
                  "wrong: last seen - seen through": [round((share[:, ls, 1] - share[:, st, 1]).mean(), 1), ci(share[:, ls, 1] - share[:, st, 1])]}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=150, sharey=True)
    for ax, s in zip(axes, (MAIN, "30% in runs, pose 5 cm / 1.5 deg")):
        left = np.zeros(len(names))
        for key, col, lab in (("right", "#3d7a5a", "right"), ("dont_know", "#d9d4c7", "don't know"), ("wrong", "#c8452f", "wrong place")):
            v = np.array([out[s][n][key] for n in names])
            ax.barh(names, v, left=left, color=col, label=lab)
            for y, (x, w) in enumerate(zip(left, v)):
                if w > 4:
                    ax.text(x + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=9, color="black" if key == "dont_know" else "white")
            left += v
        ax.set_title(s, fontsize=11)
        ax.set_xlim(0, 100)
        ax.set_xlabel("% of answers to 'where is it?'")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(OUT / "chart.png")


if __name__ == "__main__":
    play(int(sys.argv[2]) if len(sys.argv) > 2 else 40) if sys.argv[1] == "play" else report()
