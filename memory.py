"""Five ways for a robot to remember where things are. Each gets the same detections, depth image and believed camera pose."""
import numpy as np
from world import F, GONE, H, TABLES, W, project


def nearest_table(p):
    d = np.linalg.norm(TABLES - p[:2], axis=1)
    return int(d.argmin())


class Memory:
    """Keeps the last position of each object. `drop` decides when a memory is no longer trusted."""
    name = "last seen"

    def __init__(self, n):
        self.pos = np.full((n, 3), np.nan)
        self.seen = np.full(n, -1e9)
        self.strikes = np.zeros(n, int)
        self.log = []                                    # (time, object, "left" | "moved" | "found", table)

    def update(self, t, det, depth, pos, rot):
        for i, p in det.items():
            known = not np.isnan(self.pos[i, 0])
            if not known:
                self.log.append((t, i, "found", nearest_table(p)))
            elif nearest_table(p) != nearest_table(self.pos[i]):
                self.log.append((t, i, "moved", nearest_table(p)))
            self.pos[i], self.seen[i], self.strikes[i] = p, t, 0
        for i in self.drop(t, det, depth, pos, rot):
            self.log.append((t, i, "left", nearest_table(self.pos[i])))
            self.pos[i], self.strikes[i] = np.nan, 0

    def drop(self, t, det, depth, pos, rot):
        return []

    def where(self, i):
        return GONE if np.isnan(self.pos[i, 0]) else nearest_table(self.pos[i])


class NowOnly(Memory):
    name = "now only"

    def drop(self, t, det, depth, pos, rot):
        return [i for i in range(len(self.pos)) if i not in det and not np.isnan(self.pos[i, 0])]


class Forget(Memory):
    name = "forget after 30 s"

    def drop(self, t, det, depth, pos, rot):
        return [i for i in range(len(self.pos)) if not np.isnan(self.pos[i, 0]) and t - self.seen[i] > 30]


class Strikes(Memory):
    """Needs `strikes` looks in a row that say "it isn't there" before it drops a memory."""
    strikes_needed, margin = 3, .03                       # picked in tune.py on episodes that are never scored

    def __init__(self, n, strikes=None, margin=None):
        super().__init__(n)
        self.strikes_needed = strikes or self.strikes_needed
        self.margin = margin or self.margin

    def drop(self, t, det, depth, pos, rot):
        ids = [i for i in range(len(self.pos)) if i not in det and not np.isnan(self.pos[i, 0])]
        if not ids:
            return []
        u, v, z = project(self.pos[ids], pos, rot)
        out = []
        for k, i in enumerate(ids):
            if not (z[k] > .2 and 8 <= u[k] < W - 8 and 8 <= v[k] < H - 8):
                continue                                  # its place is out of view: no evidence either way
            verdict = self.evidence(depth, int(u[k]), int(v[k]), z[k])
            if verdict is None:
                continue
            self.strikes[i] = self.strikes[i] + 1 if verdict else 0
            if self.strikes[i] >= self.strikes_needed:
                out.append(i)
        return out


class NotDetected(Strikes):
    name = "not detected"
    strikes_needed = 24

    def evidence(self, depth, u, v, z):
        return True


class SeenThrough(Strikes):
    name = "seen through"

    def evidence(self, depth, u, v, z):
        r = max(1, int(F * .02 / z))                      # a 4 cm patch around the remembered centre
        d = np.median(depth[v - r:v + r + 1, u - r:u + r + 1])
        if d > z + self.margin:
            return True                                   # we see past it: the spot is empty
        if d < z - self.margin:
            return None                                   # something stands in front: can't tell
        return False                                      # something is still there


METHODS = [NowOnly, Memory, Forget, NotDetected, SeenThrough]
