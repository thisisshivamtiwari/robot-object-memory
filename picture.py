"""Draws media/robot-view.png: the first patrol moment with the most objects in view."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from world import NAMES, Room

room = Room(4)
t = max(np.arange(0, 40, .25), key=lambda s: sum((room.look(s)[3] == g).sum() > 60 for g in room.gid))
_, _, depth, seg = room.look(t)
room.r.update_scene(room.d, camera="eye")
rgb = np.clip(room.r.render().astype(float) * 2.2, 0, 255).astype("uint8")
label = np.full(seg.shape, np.nan)
for i, g in enumerate(room.gid):
    label[seg == g] = i
fig, ax = plt.subplots(1, 3, figsize=(11, 3), dpi=130)
for a, im, title, kw in zip(ax, (rgb, np.clip(depth, 0, 4), rgb // 2 + 110), ("the room", "depth camera", "detected objects"), ({}, {"cmap": "viridis"}, {})):
    a.imshow(im, **kw)
    a.set_title(title, fontsize=10)
    a.axis("off")
ax[2].imshow(label, cmap="tab10", vmin=0, vmax=9)
for i, g in enumerate(room.gid):
    v, u = np.nonzero(seg == g)
    if len(u) > 25:
        ax[2].text(u.mean(), v.min() - 4, NAMES[i], fontsize=8, ha="center")
fig.tight_layout()
fig.savefig("media/robot-view.png")
