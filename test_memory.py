import numpy as np

from memory import Forget, Memory, NotDetected, SeenThrough
from run import detect
from world import GONE, NAMES, TABLE_TOP, TABLES, Room, camera_pose, project

POS, ROT = camera_pose(0)                         # faces table 0
SPOT = np.array([2.0, 0.0, TABLE_TOP + .05])


def wall(distance):
    return np.full((240, 320), float(distance))


def spot_distance():
    return project(SPOT[None], POS, ROT)[2][0]


def feed(m, depth, n=3):
    m.update(0, {0: SPOT}, depth, POS, ROT)
    for k in range(n):
        m.update(k + 1, {}, depth, POS, ROT)
    return m.where(0)


def test_detection_lands_on_the_object():
    room = Room(3)
    errors = []
    for t in np.arange(0, 40, .5):
        pos, rot, depth, seg = room.look(t)
        for i, p in detect(seg, depth, room.gid, pos, rot).items():
            errors.append(np.linalg.norm(p[:2] - room.pos[i, :2]))
    assert len(errors) > 50 and np.median(errors) < .06


def test_seen_through_drops_only_when_the_spot_is_empty():
    z = spot_distance()
    assert feed(SeenThrough(1), wall(z + 1)) == GONE      # we see the wall behind it
    assert feed(SeenThrough(1), wall(z)) == 0             # missed by the detector, still there
    assert feed(SeenThrough(1), wall(z - .5)) == 0        # hidden behind something


def test_not_detected_is_fooled_by_misses_and_by_hiding():
    z = spot_distance()
    assert feed(NotDetected(1), wall(z), 24) == GONE
    assert feed(NotDetected(1), wall(z - .5), 24) == GONE


def test_last_seen_never_forgets_and_timeout_does():
    far = wall(9)
    assert feed(Memory(1), far, 50) == 0
    assert feed(Forget(1), far, 50) == GONE


def test_things_only_change_out_of_sight():
    room, visible = Room(5), set()
    for f in range(0, room.n_frames, 2):
        before = room.table.copy()
        room.step(f / 4, visible)
        changed = set(np.nonzero(before != room.table)[0].tolist())
        assert not (changed & visible)
        _, _, _, seg = room.look(f / 4)
        now = {i for i, g in enumerate(room.gid) if (seg == g).any()}
        assert not (changed & now)                        # and nothing pops up in front of the camera
        visible = now
    assert len(room.changes) >= 5
    assert len(NAMES) == 8 and len(TABLES) == 4
