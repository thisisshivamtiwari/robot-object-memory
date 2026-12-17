"""Picks the patience of "not detected" and "seen through", and the depth margin, on ten trial episodes (seeds 1000-1009).
Each rule gets the value with the most right answers, averaged over the three settings without pose error."""
import json
from functools import partial
from pathlib import Path

import numpy as np

from memory import NotDetected, SeenThrough
from run import SETTINGS, episode

makers = {f"not detected, {k}": partial(NotDetected, strikes=k) for k in (3, 6, 10, 16, 24, 32, 48)}
makers |= {f"seen through, {k}, {m}": partial(SeenThrough, strikes=k, margin=m) for k in (3, 6, 10, 16) for m in (.02, .03, .04, .06)}
settings = [s for s in SETTINGS if "pose" not in s]
acc = {n: [] for n in makers}
for seed in range(1000, 1010):
    for r in episode(seed, makers, settings):
        for n, v in r["score"].items():
            acc[n].append(100 * v[0] / sum(v))
    print(seed, flush=True)
table = {n: round(float(np.mean(v)), 1) for n, v in acc.items()}
print(json.dumps(table, indent=1))
Path("results").mkdir(exist_ok=True)
Path("results/tuning.json").write_text(json.dumps(table, indent=1))
