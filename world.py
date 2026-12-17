"""A small simulated room (MuJoCo): four tables, eight objects, two occluding boxes, and a camera on a patrol loop.
Objects are moved or taken away at random times, but only while the robot can't see them. Every change is logged."""
import numpy as np
import mujoco

W, H, FOVY = 320, 240, 60.0
HZ, LAP_S, LAPS = 4, 40, 5
TABLE_TOP = 0.75
TABLES = np.array([[2.2, 0.0], [0.0, 2.2], [-2.2, 0.0], [0.0, -2.2]])
# name, MuJoCo shape, half sizes in metres
OBJECTS = [("mug", "cylinder", (.045, .05)), ("bowl", "cylinder", (.08, .035)), ("bottle", "cylinder", (.035, .12)),
           ("book", "box", (.10, .07, .02)), ("toy", "box", (.05, .05, .05)), ("can", "cylinder", (.033, .06)),
           ("box", "box", (.09, .06, .07)), ("lamp", "cylinder", (.05, .16))]
NAMES = [o[0] for o in OBJECTS]
HALF_H = np.array([o[2][-1] for o in OBJECTS])
RADIUS = np.array([max(o[2][:-1]) for o in OBJECTS])
GONE = -1
F = (H / 2) / np.tan(np.radians(FOVY) / 2)


def build():
    parts = ['<mujoco><visual><global offwidth="320" offheight="240"/><map znear="0.02" zfar="20"/></visual><worldbody>',
             '<light pos="0 0 4"/><geom type="plane" size="5 5 .1" rgba=".6 .6 .6 1"/>']
    for s, (x, y) in (("e", (4, 0)), ("w", (-4, 0)), ("n", (0, 4)), ("s", (0, -4))):
        size = ".05 4 1.5" if x else "4 .05 1.5"
        parts.append(f'<geom name="wall_{s}" type="box" pos="{x} {y} 1.5" size="{size}" rgba=".8 .8 .75 1"/>')
    for i, (x, y) in enumerate(TABLES):
        size = ".3 .6 .02" if x else ".6 .3 .02"
        parts.append(f'<geom name="table{i}" type="box" pos="{x} {y} {TABLE_TOP - .02}" size="{size}" rgba=".5 .35 .2 1"/>')
    for i in range(2):
        parts.append(f'<body name="occ{i}" mocap="true" pos="0 0 -3"><geom type="box" size=".08 .08 .15" rgba=".2 .2 .2 1"/></body>')
    for n, shape, size in OBJECTS:
        parts.append(f'<body name="{n}" mocap="true" pos="0 0 -3"><geom name="g_{n}" type="{shape}" '
                     f'size="{" ".join(map(str, size))}" rgba=".9 .3 .2 1"/></body>')
    parts.append(f'<body name="cam" mocap="true"><camera name="eye" fovy="{FOVY}"/></body></worldbody></mujoco>')
    return mujoco.MjModel.from_xml_string("".join(parts))


def camera_pose(t):
    """Walks a 0.7 m circle, looking outwards and down, with a slow side-to-side sweep. Returns position and 3x3 rotation."""
    a = 2 * np.pi * t / LAP_S
    yaw = a + 0.45 * np.sin(2 * np.pi * t / 9.0)
    pos = np.array([0.7 * np.cos(a), 0.7 * np.sin(a), 1.35])
    fwd = np.array([np.cos(yaw) * np.cos(.38), np.sin(yaw) * np.cos(.38), -np.sin(.38)])
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    return pos, np.column_stack([right, np.cross(right, fwd), -fwd])      # MuJoCo cameras look along -z


def project(p, pos, rot):
    """World points (n,3) to pixel column, row and distance along the viewing axis."""
    c = (p - pos) @ rot
    z = -c[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return W / 2 + F * c[:, 0] / z, H / 2 - F * c[:, 1] / z, z


class Room:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.m, self.d = build(), None
        self.d = mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, H, W)
        self.gid = np.array([self.m.geom(f"g_{n}").id for n in NAMES])
        self.mid = {n: self.m.body(n).mocapid[0] for n in [*NAMES, "cam", "occ0", "occ1"]}
        self.table = np.full(len(NAMES), GONE)
        self.pos = np.full((len(NAMES), 3), -3.0)
        self.occ = {}
        for i, t in enumerate(self.rng.choice(4, 2, replace=False)):
            xy = self.spot(t, .08, free=False)
            self.occ[i] = np.r_[xy, TABLE_TOP + .15]
            self.d.mocap_pos[self.mid[f"occ{i}"]] = self.occ[i]
        for i in range(len(NAMES)):
            self.put(i, self.rng.integers(4))
        self.n_frames = HZ * LAP_S * LAPS
        # 10 changes, none in the first lap, so every method has had one full look round
        self.due = sorted(self.rng.uniform(LAP_S, LAP_S * LAPS - 15, 10))
        self.changes = []

    def spot(self, table, radius, free=True):
        c = TABLES[table]
        half = np.array([.3, .6] if c[0] else [.6, .3]) - radius - .02
        for _ in range(500):
            xy = c + self.rng.uniform(-half, half)
            others = [(self.pos[j, :2], RADIUS[j]) for j in range(len(NAMES)) if self.table[j] != GONE] if free else []
            others += [(p[:2], .11) for p in self.occ.values()]
            if all(np.linalg.norm(xy - q) > radius + r + .03 for q, r in others):
                return xy
        return None

    def put(self, i, table):
        xy = self.spot(table, RADIUS[i])
        if xy is None:
            return False
        self.table[i], self.pos[i] = table, np.r_[xy, TABLE_TOP + HALF_H[i]]
        self.d.mocap_pos[self.mid[NAMES[i]]] = self.pos[i]
        return True

    def step(self, t, visible):
        """Applies one due change to an object the camera can't see now. 7 in 10 move to another table, 3 in 10 leave (or come back)."""
        if not self.due or t < self.due[0]:
            return
        hidden = [i for i in range(len(NAMES)) if i not in visible]
        if not hidden:
            return
        i = int(self.rng.choice(hidden))
        pos, rot = camera_pose(t)
        old = int(self.table[i])
        if old != GONE and self.rng.random() < .3:
            self.table[i], self.pos[i] = GONE, -3.0
            self.d.mocap_pos[self.mid[NAMES[i]]] = self.pos[i]
        else:
            # never appears in front of the camera: choose a table the robot isn't facing
            away = [k for k in range(4) if k != old and (TABLES[k] - pos[:2]) @ (-rot[:2, 2]) < 0]
            if not away or not self.put(i, int(self.rng.choice(away))):
                return
        self.due.pop(0)
        self.changes.append((t, NAMES[i], old, int(self.table[i])))

    def look(self, t):
        pos, rot = camera_pose(t)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, rot.ravel())
        self.d.mocap_pos[self.mid["cam"]], self.d.mocap_quat[self.mid["cam"]] = pos, q
        mujoco.mj_forward(self.m, self.d)
        self.r.enable_depth_rendering()
        self.r.update_scene(self.d, camera="eye")
        depth = self.r.render().copy()
        self.r.disable_depth_rendering()
        self.r.enable_segmentation_rendering()
        self.r.update_scene(self.d, camera="eye")
        seg = self.r.render()[..., 0].copy()
        self.r.disable_segmentation_rendering()
        return pos, rot, depth, seg
