"""Breathing: ribs that turn on their own axes, a diaphragm, a belly, and lungs that hold exactly the air that went in.

`Chest` knows how the body changes with the air in it. How fast and deep somebody breathes is in breath.py.

    upper ribs   swing up and forward like the handle of a pump
    lower ribs   swing out and up like the handle of a bucket
    diaphragm    goes down and pushes the belly out
    skin         grows by the volume of the air: chest and belly together, checked on the closed skin

Published figures: at rest pump and bucket turn about equally far, in a full breath the pump four times as far (Luu et al. 2021,
doi 10.1152/japplphysiol.01046.2020); about 0.5 litres a breath at rest."""

import numpy as np
from scipy.spatial import cKDTree

from .shape import SEGMENTS, measure, ramp, volume

QUIET = 0.5e-3  # cubic metres, a breath at rest of a person of 1.70 m
FULL = 2.8e-3  # what can go in on top of a quiet breath out (inspiratory capacity, 1.70 m)
DEEPER = 0.65  # with twice the air, breaths are 2 ** 0.65 times as deep and 2 ** 0.35 times as fast; our own choice
RIBS_SHARE = 0.45  # of a quiet breath is made by the ribs, the rest by the diaphragm; deep breaths use the ribs more
# 0 to 1 for ribs 1 to 12: how much a rib swings like a pump and like a bucket
PUMP = np.array([0.75, 1.0, 1.0, 0.95, 0.85, 0.72, 0.60, 0.48, 0.38, 0.30, 0.2, 0.1])
BUCKET = np.array([0.25, 0.5, 0.62, 0.72, 0.82, 0.9, 1.0, 1.0, 0.95, 0.85, 0.5, 0.25])
RIB_POINTS = 25


class Chest:
    """
    set(air)       cubic metres on top of a quiet breath out -> metres every point of the skin (Shape) moves, axes of the common pose
    ribs()         24 ribs as lines (24 x 25 x 3), where they are now
    lungs()        [(points, faces), (points, faces)], closed
    diaphragm()    points, faces
    down, pump, bucket   how far the diaphragm went down (metres), how far the ribs turned (radians, the strongest rib)
    """

    def __init__(self, character):
        s = self.shape = measure(character)
        self.size = s.scale**3
        self.air = 0.0
        up, half, back, front = s.cage()
        y = s.low[1] + up * (s.top[1] - s.low[1])
        self.levels, self.half, self.back, self.front = y, half, back, front
        # a rib starts beside the spine, goes round and ends in front, lower than it began
        fall = np.array([0.036, 0.055, 0.068, 0.078, 0.086, 0.092, 0.094, 0.090, 0.082, 0.072, 0.05, 0.03]) * s.scale
        droop = (
            np.array([0.004, 0.012, 0.018, 0.024, 0.030, 0.036, 0.040, 0.042, 0.040, 0.036, 0.02, 0.01]) * s.scale
        )  # the side hangs below both ends
        reach = np.array([1, 1, 1, 1, 1, 1, 0.97, 0.93, 0.87, 0.80, 0.62, 0.45])  # the lower ones end before the middle
        t = np.linspace(0, 1, RIB_POINTS)
        self.rib = np.zeros((12, RIB_POINTS, 3))
        for k in range(12):
            a = np.pi * (0.10 + 0.86 * reach[k] * t)  # from the spine (0) round the side (pi/2) to the front (pi)
            mid, deep = 0.5 * (back[k] + front[k]), 0.5 * (front[k] - back[k])
            self.rib[k] = np.stack(
                (half[k] * np.sin(a) ** 0.9, y[k] + fall[k] * (0.5 - t) + droop[k] * (1 - np.sin(np.pi * t)), mid - deep * np.cos(a)), 1
            )
        # the axes: pump, straight sideways through the joint at the spine; bucket, from that joint to the end in front
        self.joint = self.rib[:, 0]
        end = self.rib[:, -1] - self.rib[:, 0]
        self.bucket_axis = end / np.linalg.norm(end, axis=1, keepdims=True)
        self.on_trunk = np.isin(s.segment, [SEGMENTS.index(k) for k in ("hips", "spine", "chest")])
        self.fields()

    def turned(self, pump, bucket):
        """the left ribs after so many radians of both"""
        out = np.empty_like(self.rib)
        for k in range(12):
            d = self.rib[k] - self.joint[k]
            d = _about(d, np.array([-1.0, 0, 0]), pump * PUMP[k])  # the front goes up
            d = _about(d, self.bucket_axis[k], bucket * BUCKET[k])  # the side goes up and out
            out[k] = self.joint[k] + d
        return out

    def fields(self):
        """how the skin follows the ribs and the belly, worked out once for eleven fillings of the lungs"""
        s = self.shape
        x, n = s.points, s.normal
        ribs = self.rib[:10].reshape(-1, 3)
        both = np.concatenate((ribs, ribs * [-1, 1, 1]))
        tree = cKDTree(both * [1, 1.0, 1])
        d, i = tree.query(x, 12)
        w = np.exp(-((d / (d[:, :1] + 0.02)) ** 2))
        w /= w.sum(1, keepdims=True)
        top, low = self.levels[0], self.levels[9]
        cover = self.on_trunk * ramp(x[:, 1], low - 0.07 * s.scale, low + 0.02) * (1 - ramp(x[:, 1], top, top + 0.09 * s.scale))

        slide = 0.35 + 0.65 * ramp(d[:, :1], 0.025 * s.scale, 0.050 * s.scale)  # thin skin slides on the ribs, deep soft tissue goes with them

        def ride(pump, bucket):
            """how the skin follows ribs that turned so far"""
            move = (self.turned(pump, bucket) - self.rib)[:10].reshape(-1, 3)
            move = np.concatenate((move, move * [-1, 1, 1]))
            v = np.einsum("nk,nka->na", w, move[i])
            across = (v * n).sum(1, keepdims=True) * n
            return (across + slide * (v - across)) * cover[:, None]

        z0, z1 = np.interp(s.up, s.levels, s.back), np.interp(s.up, s.levels, s.front)
        ahead = (x[:, 2] - z0) / np.maximum(z1 - z0, 1e-6)
        belly = self.on_trunk * ramp(s.up, 0.02, 0.20) * (1 - ramp(s.up, 0.44, 0.60)) * ramp(ahead, 0.25, 0.75)
        out = belly[:, None] * (n * [0.8, 0.1, 1] + [0, -0.05, 0])
        # a table over the air in the lungs: ribs and belly so far out that the closed skin has grown by exactly this much
        self.steps = np.linspace(0, 1.25, 11) * FULL * self.size
        self.table, self.pose = np.zeros((len(self.steps), len(x), 3), np.float32), np.zeros((len(self.steps), 3))
        nothing = volume(x, s.faces)
        grown = lambda o: volume(x + o, s.faces) - nothing
        bucket, far = 0.03, 0.005
        for k, air in enumerate(self.steps[1:], 1):
            full = air / (FULL * self.size)
            share = RIBS_SHARE + 0.05 * ramp(full, 0.15, 1.0)
            more = 0.8 + 3.2 * ramp(full, 0.18, 1.0)  # pump against bucket: 0.8 at rest, 4 in a full breath
            for _ in range(12):
                bucket *= np.clip(share * air / grown(ride(more * bucket, bucket)), 0.5, 2)
            chest = ride(more * bucket, bucket)
            for _ in range(8):
                far *= np.clip((air - share * air) / (grown(chest + far * out) - share * air), 0.5, 2)
            self.table[k], self.pose[k] = chest + far * out, (more * bucket, bucket, far)

    def set(self, air):
        self.air = float(np.clip(air, 0, self.steps[-1]))
        t = self.air / self.steps[1]
        k = min(int(t), len(self.steps) - 2)
        self.pump, self.bucket, self.out = self.pose[k] + (t - k) * (self.pose[k + 1] - self.pose[k])
        self.offset = self.table[k] + np.float32(t - k) * (self.table[k + 1] - self.table[k])
        self.down = None
        return self.offset

    def ribs(self):
        r = self.turned(self.pump, self.bucket) if self.air else self.rib
        return np.concatenate((r, r * [-1, 1, 1]))

    def lungs(self, rings=18, sides=20):
        """each lung fills its half of the rib cage from the dome of the diaphragm to above the first rib. The diaphragm goes down until the
        lungs hold what they held before and the air on top"""
        if not hasattr(self, "empty"):
            now, self.empty = self.air, 0.0
            self.set(0.0)
            self.empty = sum(volume(p, f) for p, f in self._lungs(0.0, rings, sides))
            self.set(now)
        want = self.empty + self.air
        a, b = -0.03, 0.14 * self.shape.scale
        for _ in range(26):
            m = 0.5 * (a + b)
            a, b = (m, b) if sum(volume(p, f) for p, f in self._lungs(m, rings, sides)) < want else (a, m)
        self.down = 0.5 * (a + b)
        return self._lungs(self.down, rings, sides)

    def _lungs(self, down, rings, sides):
        s = self.shape
        r = self.turned(self.pump, self.bucket) if self.air else self.rib
        side = r[:, RIB_POINTS // 2, 1]  # how high the sides of the ribs are
        order = np.argsort(side)
        half, front, back = r[:, :, 0].max(1), r[:, :, 2].max(1), self.back
        back = back.copy()
        for q in (half, front, back):
            q[9:] = q[8]  # below the ninth rib the lung slides down along the same wall
        out = []
        for m, dome in ((1, 0.0), (-1, 0.012)):  # the right side of the diaphragm stands higher, on the liver
            low = self.levels[8] + (0.008 + dome) * s.scale
            top = self.levels[0] + 0.022 * s.scale
            P = []
            for k in range(rings + 1):
                u = k / rings
                h = low + (top - low) * u - down * (1 - u) ** 3
                b, z0, z1 = (np.interp(h, side[order], q[order]) for q in (half, back, front))
                wall = 0.005 * s.scale
                b, z0, z1 = b - wall, z0 + 1.4 * wall, z1 - wall
                inner = 0.014 * s.scale + (0.018 * s.scale if m > 0 else 0.005 * s.scale) * np.exp(
                    -(((u - 0.3) / 0.25) ** 2)
                )  # room for the heart, more on the left
                close = np.sqrt(max(1 - max(0, (u - 0.72) / 0.28) ** 2, 0.02))  # the tip is round
                mid, half_deep = 0.55 * inner + 0.45 * b, 0.5 * (z1 - z0)
                a = np.arange(sides) * 2 * np.pi / sides
                c, d = np.cos(a), np.sin(a)
                # from the middle outwards until the ribs, inwards until the heart
                A, B, C = (c / b) ** 2 + (d / half_deep) ** 2, mid * c / b**2, (mid / b) ** 2 - 1
                far = (-B + np.sqrt(B * B - A * C)) / A
                far = np.where(c < 0, np.minimum(far, (inner - mid) / np.minimum(c, -1e-9)), far) * close
                x, z = mid + far * c, 0.5 * (z0 + z1) + far * d
                # the diaphragm is a dome: the floor of the lung is lowest at the wall
                floor = 0.030 * s.scale * (1 - u) ** 4 * (((x - 0.03 * s.scale) / max(b, 1e-6)) ** 2 + ((z - 0.5 * (z0 + z1)) / half_deep) ** 2)
                P.append(np.stack((m * x, h - np.minimum(floor, 0.034 * s.scale), z), 1))
            P = np.concatenate(P)
            i = np.arange(sides)
            j = (i + 1) % sides
            F = [np.c_[k * sides + i, k * sides + j, (k + 1) * sides + j] for k in range(rings)] + [
                np.c_[k * sides + i, (k + 1) * sides + j, (k + 1) * sides + i] for k in range(rings)
            ]
            n, last = len(P), rings * sides
            P = np.concatenate((P, P[:sides].mean(0, keepdims=True), P[last:].mean(0, keepdims=True)))
            F += [np.c_[np.full(sides, n), j, i], np.c_[np.full(sides, n + 1), last + i, last + j]]
            F = np.concatenate(F)
            out.append((P, F if volume(P, F) > 0 else F[:, ::-1]))
        return out

    def diaphragm(self, rings=8, sides=28):
        """a dome between the lower ribs; its middle is `down` lower than at rest"""
        s = self.shape
        if self.down is None:
            self.lungs()
        low = self.levels[8] + 0.012 * s.scale
        b, z0, z1 = self.half[8] - 0.005 * s.scale, self.back[8], self.front[8] - 0.005 * s.scale
        a = np.arange(sides) * 2 * np.pi / sides
        P = [[0, low - self.down, 0.5 * (z0 + z1)]]
        for k in range(1, rings + 1):
            u = k / rings
            y = low - self.down * (1 - 0.8 * u**3) - 0.085 * s.scale * u**3
            P += [[b * u * np.cos(q), y, 0.5 * (z0 + z1) + 0.5 * (z1 - z0) * u * np.sin(q)] for q in a]
        F = [[0, 1 + (i + 1) % sides, 1 + i] for i in range(sides)]
        for k in range(rings - 1):
            for i in range(sides):
                p, q = 1 + k * sides + i, 1 + k * sides + (i + 1) % sides
                F += [[p, q, q + sides], [p, q + sides, p + sides]]
        return np.array(P), np.array(F)


def _about(v, axis, a):
    c, s = np.cos(a), np.sin(a)
    return v * c + np.cross(axis, v) * s + axis * (v @ axis)[:, None] * (1 - c)


# The home of this class is breath.py, which needs NumPy only. NeuralStudio still takes it from here and has no breath.py beside it, so it stays until
# that has changed over; then `from .breath import FULL, Breath` is enough. The test sees to it that both breathe the same.
class Breath:
    """How somebody breathes, from how hard the muscles work.

    Work needs oxygen at once, but heart and lungs follow slowly (tau 35 s). What is missing meanwhile is a debt; it is paid back afterwards, a
    quick part (tau 50 s) and a slow one (15 min). Air follows oxygen: 25 litres for one of oxygen, more when the work is hard. Breaths get
    deeper and faster from the start, a little more of the one than of the other; once a breath takes half of what fits, only faster.

    step(power, dt)   power: watts the muscles burn, or work as 0..1 of the most this body can do for minutes
    air               cubic metres in the lungs on top of a quiet breath out
    rate, depth       breaths a minute, cubic metres
    strain            0..1, how much neck, shoulders and belly help
    """

    REST = 3.5e-6 / 60  # cubic metres of oxygen a second for every kg at rest
    MOST = 42e-6 / 60  # and the most, an ordinary adult

    def __init__(self, weight=70.0, scale=1.0, seed=0):
        self.weight, self.size = weight, scale**3
        self.dice = np.random.default_rng(seed)
        self.rest, self.most = self.REST * weight, self.MOST * weight
        self.oxygen, self.quick, self.slow = self.rest, 0.0, 0.0
        self.phase, self.uneven, self.air, self.hold = 0.0, np.ones(2), 0.0, 0.0
        self.time = 0.0
        self._pattern(self.rest)
        self.now = [self.rate, self.depth]

    def _pattern(self, oxygen):
        hard = np.clip((oxygen - self.rest) / (self.most - self.rest), 0, 1.15)
        self.hard = float(hard)
        dead = 1.3e-3 / 60 * self.size
        ventilation = dead + 26 * oxygen * (1 + 0.55 * max(0.0, hard - 0.55) / 0.45)  # cubic metres of air a second
        small, big = QUIET * self.size, 0.5 * (FULL + 1.6e-3) * self.size
        # deeper and faster from the start; once a breath takes half of what fits, only faster
        depth = small * (ventilation / (dead + 26 * self.rest)) ** DEEPER
        depth /= (1 + (depth / big) ** 8) ** (1 / 8)
        self.rate, self.depth = float(np.clip(60 * ventilation / depth, 8, 60)), float(depth)
        self.strain = float(ramp(hard, 0.35, 0.95))

    def step(self, work, dt):
        need = self.rest + np.clip(work, 0, 2.5) * (self.most - self.rest)  # what the muscles want now
        pay = (self.quick / 50 + self.slow / 900) * (1 - ramp(work, 0.05, 0.3))  # a debt is paid when the work is over
        goal = min(need + pay, 1.05 * self.most)
        self.oxygen += (goal - self.oxygen) * (1 - np.exp(-dt / 35))
        missing = need - self.oxygen
        if missing > 0:
            late = 0.15 + 0.4 * self.hard  # hard work leaves more behind that takes long
            self.quick += (1 - late) * missing * dt
            self.slow += late * missing * dt
        else:  # what is taken in beyond the need pays
            given = -missing * dt
            q = min(self.quick, given * self.quick / 50 / max(pay, 1e-12))
            self.quick -= q
            self.slow = max(0.0, self.slow - (given - q))
        self.debt = self.quick + self.slow
        self._pattern(self.oxygen)
        k = 1 - np.exp(-dt / 6)
        self.now[0] += k * (self.rate - self.now[0])
        self.now[1] += k * (self.depth - self.now[1])
        self.phase += dt * self.now[0] / 60 * self.uneven[0]
        if self.phase >= 1:
            self.phase -= 1
            self.uneven = 1 + np.clip(self.dice.normal(0, 0.05, 2), -0.12, 0.12)  # no breath like the last
        p, into = self.phase, 0.40 + 0.08 * self.hard  # in a little faster than out; out is quick when it is hard
        pause = 0.10 * (1 - self.hard)
        s = ramp(p, 0, into) if p < into else 1 - ramp(p, into, 1 - pause) ** (1 - 0.2 * self.hard)
        goal = self.now[1] * self.uneven[1] * s
        self.time += dt
        self.air = float(goal * min(1.0, self.time / 1.0))  # softly from the start
        self.inward = p < into
        return self.air

    def helpers(self):
        """muscles that help when it is hard: {muscle: activation}, for Muscles.step(extra=...)"""
        a = self.strain
        if a < 0.02:
            return {}
        if self.inward:
            return {"sternocleidomastoid": 0.45 * a, "scalenes": 0.6 * a, "trapezius": 0.2 * a, "pectoralis upper": 0.12 * a}
        return {"external oblique": 0.35 * a, "internal oblique": 0.4 * a, "rectus abdominis": 0.25 * a}
