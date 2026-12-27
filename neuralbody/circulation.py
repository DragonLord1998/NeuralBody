"""The laws of blood.py (heart, warmth, blood in the skin, sweat, pressed skin) for every point of a character.

Works alone: Circulation(character).step(work, dt).values"""

import numpy as np
from scipy.sparse import csr_matrix, diags

from .blood import SIDES, ZONES, Blood
from .shape import SEGMENTS, measure, ramp

# mg of sweat per cm2 and minute: resting in the heat (whole body about 0.4 l an hour), working (about 1 l an hour)
SWEAT = dict(
    head=(0.489, 2.450), chest=(0.393, 1.403), belly=(0.346, 1.053), back=(0.564, 1.658), seat=(0.400, 0.553), thigh=(0.179, 0.706), shin=(0.189, 0.886),
    foot=(0.372, 0.932), sole=(0.240, 0.464), upper_arm=(0.250, 0.606), forearm=(0.370, 0.927), hand=(0.495, 1.851), palm=(0.312, 1.461), armpit=(0.312, 0.850),
)  # fmt: skip

SOFT = 0.020  # metres over which one zone goes over into the next


class Circulation(Blood):
    """
    as Blood, but `values` has one number for every point of the file, and it needs a character
    press(where, kPa), wet(where, how_much)    where: point numbers of the file, a value for each point, or a name (`places`)
    """

    def __init__(self, character, age=35, resting=65.0, seed=0):
        s = self.shape = measure(character)
        self.n = len(s.points)
        self.dice = np.random.default_rng(seed)
        self.find()
        maps = dict(area=s.area)  # the others are there since `find`
        super().__init__(s.weight, s.points[:, 1].max() - s.points[:, 1].min(), age, resting, maps)

    # ---- where things are ----
    def find(self):
        s = self.shape
        p, n, k, z = s.points, s.normal, s.segment, s.scale
        is_ = lambda *names: np.isin(k, [SEGMENTS.index(q) for q in names]).astype(float)
        both = lambda name: is_(f"{name}_l", f"{name}_r")
        spot = lambda q, r: np.exp(-(((p - q) ** 2).sum(1)) / (2 * r * r))
        head = p[k == SEGMENTS.index("head")]
        low, top, wide = head[:, 1].min(), head[:, 1].max(), np.abs(head[:, 0]).max()
        tall = min(top - low, 0.24 * z)  # hair on top does not count
        front = head[(np.abs(head[:, 0]) < 0.02) & (head[:, 1] < low + 0.6 * tall)][:, 2].max()
        face = ramp(n[:, 2], 0.1, 0.6) * is_("head")
        at = lambda x, y, back: np.array([x, low + y * tall, front - back * z])
        cheeks = sum(spot(at(m * 0.036 * z, 0.40, 0.022), 0.016 * z) for m in (1, -1)) * face
        nose = spot(at(0, 0.44, 0.0), 0.011 * z) * is_("head")
        chin = spot(at(0, 0.10, 0.015), 0.016 * z) * face
        brow = spot(at(0, 0.74, 0.020), 0.032 * z) * face
        ears = ramp(np.abs(p[:, 0]), wide - 0.014 * z, wide - 0.004 * z) * is_("head") * (p[:, 1] < low + 0.7 * tall)
        J = s.joint
        knees = sum(spot(J[f"shin_{q}"] + [0, 0, 0.05 * z], 0.045 * z) for q in "lr") * ramp(n[:, 2], 0, 0.5)
        elbows = sum(spot(J[f"forearm_{q}"] + [0, 0, -0.04 * z], 0.035 * z) for q in "lr") * ramp(-n[:, 2], 0, 0.5)
        knuckles = np.zeros(self.n)
        for q in "lr":
            hand = k == SEGMENTS.index(f"hand_{q}")
            far = np.abs(p[:, 0] - J[f"hand_{q}"][0]) / z
            knuckles += hand * np.exp(-(((far - 0.095) / 0.012) ** 2)) * ramp(n[:, 1], 0.2, 0.7)
        neck = is_("neck")
        upper = is_("chest") * ramp(s.up, 0.70, 0.95) * ramp(n[:, 2], 0, 0.5)
        # how much of a flush each place shows; and what of it is always there
        self.shows = np.clip(
            0.42 + 0.58 * cheeks + 0.45 * ears + 0.30 * nose + 0.18 * chin + 0.10 * face + 0.16 * neck + 0.14 * upper + 0.1 * knees, 0, 1
        ).astype(np.float32)
        self.always = (0.20 * cheeks + 0.16 * ears + 0.14 * nose + 0.13 * knees + 0.12 * elbows + 0.17 * knuckles).astype(np.float32)
        self.places = dict(cheeks=cheeks, ears=ears, nose=nose, knees=knees, elbows=elbows, knuckles=knuckles, neck=neck, brow=brow)
        # fingers, toes, nose and ears cool first (degrees C against the mean of the skin)
        ends = both("hand") + both("foot")
        self.cool = (
            1.2 * is_("head", "neck", "chest", "spine") - 1.0 * both("forearm") - 1.0 * both("shin") - 2.6 * ends - 2.0 * np.maximum(nose, ears)
        ).astype(np.float32)
        self.far = (0.25 + 0.75 * ends + 0.35 * (both("forearm") + both("shin")) + 0.6 * np.maximum(nose, ears)).astype(np.float32)
        # sweat
        side = ramp(n[:, 2], -0.3, 0.3)
        w = dict(
            head=is_("head", "neck"), foot=both("foot"), shin=both("shin"), upper_arm=both("upper_arm"), forearm=both("forearm"), hand=both("hand")
        )
        w["chest"], w["back"] = is_("chest") * side, (is_("chest") + is_("spine")) * (1 - side)
        w["belly"], w["thigh"] = (is_("spine") + is_("hips")) * side, both("thigh")
        w["seat"] = is_("hips") * (1 - side)
        w["palm"], w["sole"] = w["hand"] * ramp(-n[:, 1], 0, 0.5), w["foot"] * ramp(-n[:, 1], 0.3, 0.8)
        w["hand"], w["foot"] = w["hand"] - w["palm"], w["foot"] - w["sole"]
        pit = sum(spot(J[f"upper_arm_{q}"] + [0, -0.055 * z, 0], 0.035 * z) for q in "lr") * ramp(-n[:, 1], 0, 0.5)
        w = {q: v * (1 - pit) for q, v in w.items()} | dict(armpit=pit)
        spots = dict(face=face, upper_chest=upper, brow=brow, cheeks=cheeks, nose=nose, ears=ears, chin=chin)
        spots |= dict(armpit=pit, elbow=elbows, knuckles=knuckles, knee=knees)
        self.parts = {k: v for k, v in w.items() if k not in ("head", "armpit")} | dict(head=is_("head"), neck=neck), spots
        total = sum(w.values())
        rest, work = (sum(w[q] * SWEAT[q][i] for q in w) / np.maximum(total, 1e-9) for i in (0, 1))
        rest, work = rest * (1 + 0.35 * brow), work * (1 + 0.35 * brow + 0.2 * chin)
        mean = lambda v: v / (v * s.area).sum() * s.area.sum()
        self.sweat_rest, self.sweat_work = mean(rest).astype(np.float32), mean(work).astype(np.float32)  # against the mean of the body
        # glands are not spread evenly: patches about 2 cm wide
        q = self.dice.normal(0, 60 / z, (24, 3))
        patch = np.sin(p @ q.T + self.dice.uniform(0, 6.28, 24)).mean(1)
        self.patch = np.clip(1 + 1.1 * patch, 0.4, 1.8).astype(np.float32)
        # where drops run: to the lowest neighbour, on the standing body
        f = s.faces
        a = np.concatenate((f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]))
        b = np.concatenate((f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]))
        o = np.lexsort((p[b, 1], a))
        first = np.flatnonzero(np.r_[True, np.diff(a[o]) > 0])
        self.below = np.arange(self.n)
        self.below[a[o][first]] = b[o][first]
        self.below = np.where(p[self.below, 1] < p[:, 1] - 1e-4, self.below, self.n)  # those with nothing below let it drip
        self.gives = (s.area / np.r_[s.area, 1][self.below]).astype(np.float32)

    def zones(self):
        """how much every zone of blood.py counts at each closed point (points x ZONES, together 1)"""
        s, (parts, spots) = self.shape, self.parts
        out = np.zeros((self.n, len(ZONES)))
        left = s.points[:, 0] > 0
        for z, v in parts.items():
            if z in SIDES:
                out[:, ZONES.index(f"{z}_l")], out[:, ZONES.index(f"{z}_r")] = v * left, v * ~left
            else:
                out[:, ZONES.index(z)] = v
        f = s.faces
        i, k = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]], f[:, [1, 0]], f[:, [2, 1]], f[:, [0, 2]])).T
        near = csr_matrix((np.ones(len(i)), (i, k)), (self.n, self.n))
        near = diags(1 / np.maximum(np.asarray(near.sum(1)).ravel(), 1)) @ near
        edge = np.sqrt((((s.points[i] - s.points[k]) ** 2).sum(1)).mean())
        for _ in range(round(2 * (SOFT / edge) ** 2)):  # no zone ends with a hard line
            out = 0.5 * (out + near @ out)
        for z, v in spots.items():
            v = np.clip(v, 0, 1)[:, None]
            if z in SIDES:
                v = v * np.c_[left, ~left]
            at = [ZONES.index(q) for q in ((f"{z}_l", f"{z}_r") if z in SIDES else (z,))]
            out *= 1 - v.sum(1, keepdims=True)
            out[:, at] += v
        return out / np.maximum(out.sum(1, keepdims=True), 1e-9)

    # ---- what is meant, and in which form it is given ----
    def points(self, where):
        """points of the file, a mask over them, or a place by name (cheeks, knees ...) -> how much each closed point is meant"""
        if isinstance(where, str):
            return np.clip(self.places[where], 0, 1).astype(np.float32)
        where, out = np.asarray(where), np.zeros(self.n, np.float32)
        if where.dtype == bool or (where.ndim == 1 and len(where) == len(self.shape.one) and where.dtype.kind == "f"):
            np.maximum.at(out, self.shape.one, where.astype(np.float32))
        else:
            out[self.shape.one[where]] = 1
        return out

    def out(self, v):
        return v.astype(np.float32)[self.shape.one]

    def runs(self, over):
        return np.bincount(self.below, over * self.gives, self.n + 1)[:-1].astype(np.float32)

    def mean(self, name, place):
        """the mean of a value on a named place (cheeks, ears, knees ...)"""
        w = self.places[place][self.shape.one]
        return float((self.values[name] * w).sum() / w.sum())
