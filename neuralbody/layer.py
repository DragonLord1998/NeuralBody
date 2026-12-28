"""The soft layer of a body: which parts of it are soft, points 10 to 15 mm apart on them, how deep the flesh is there and how firm.

The slow simulation (train/simulate.py) and the small network that learned from it (tissue.py) both stand on this."""

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.spatial import cKDTree

from .shape import NEXT, SEGMENTS, bars, measure, ramp

APART = 0.0105  # metres: no two points are nearer; the nearest neighbour is then 11 mm away, the six around a point 15 mm on average
NEAR = 6  # neighbours of every point
# region: how firm the flesh between fat and bone is when nothing is tensed (shear modulus, Pa), and how deep it can be at most (metres)
REGIONS = dict(
    belly=(1500, 0.060), chest=(1700, 0.120), seat=(2300, 0.070), thighs=(3300, 0.070), upper_arms=(3000, 0.045),
    calves=(3800, 0.050), flanks=(1800, 0.045), back=(4000, 0.035), forearms=(4000, 0.030),
)  # fmt: skip
USUAL = ("belly", "chest", "seat", "thighs", "upper_arms", "calves")
FAT_FIRM = 900.0  # Pa, shear modulus of fat with its fine walls
CHEST_SOFT = 500.0  # Pa, shear modulus of the fat and gland in front of the chest muscle; published values lie far apart, this is our own choice
CHEST_MUSCLE = 0.010  # metres, how thick the muscle on the ribs is
SOFTEST = 1.7  # times softer than the table; beyond that a suit holds it
LINKED = 0.03  # the part by which a suit that goes straight from one breast to the other makes both firmer; ours: with it they hang and swing as in one that does not


def regions(shape, points, normal, segment):
    """{region: how much each point belongs to it, 0 to 1}, for points in the common pose"""
    s, J = shape.scale, shape.joint
    x, y, z = points.T
    up = (y - shape.low[1]) / (shape.top[1] - shape.low[1])
    name = np.array(SEGMENTS)[segment]
    trunk = np.isin(name, ["hips", "spine", "chest"])
    z0, z1 = np.interp(up, shape.levels, shape.back), np.interp(up, shape.levels, shape.front)
    ahead = (z - z0) / (z1 - z0)  # 0 at the back, 1 at the front
    out = {}

    def limb(r, a0, a1, b0, b1):
        w = np.zeros(len(points))
        for side in "lr":
            on = name == f"{r}_{side}"
            p, q = J[f"{r}_{side}"], J[f"{NEXT[r]}_{side}"]
            t = (points[on] - p) @ (q - p) / ((q - p) @ (q - p))
            w[on] = ramp(t, a0, a1) * (1 - ramp(t, b0, b1))
        return w

    out["thighs"] = limb("thigh", 0.02, 0.18, 0.70, 0.88)
    out["upper_arms"] = limb("upper_arm", 0.22, 0.42, 0.72, 0.90)
    out["forearms"] = limb("forearm", 0.08, 0.2, 0.5, 0.72)
    behind = np.zeros(len(points))
    for side in "lr":
        on = name == f"shin_{side}"
        behind[on] = 1 - ramp(z[on] - J[f"shin_{side}"][2], -0.005 * s, 0.025 * s)
    out["calves"] = limb("shin", 0.06, 0.18, 0.55, 0.75) * behind
    out["belly"] = trunk * ramp(up, 0.0, 0.10) * (1 - ramp(up, 0.40, 0.50)) * ramp(ahead, 0.45, 0.70)
    out["flanks"] = trunk * ramp(up, 0.10, 0.18) * (1 - ramp(up, 0.40, 0.50)) * ramp(np.abs(x), 0.06 * s, 0.10 * s) * (1 - ramp(ahead, 0.5, 0.75))
    out["chest"] = trunk * ramp(up, 0.50, 0.60) * (1 - ramp(up, 0.78, 0.90)) * ramp(ahead, 0.60, 0.80) * (1 - ramp(np.abs(x), 0.13 * s, 0.17 * s))
    if shape.full:  # much soft tissue: all that lies in front of the ribs, wherever it hangs
        far = trunk * ramp(shape.under_ribs(points), 0.022 * s, 0.040 * s) * (ahead > 0.7) * ramp(up, 0.32, 0.40) * (1 - ramp(up, 0.82, 0.92))
        out["chest"] = np.maximum(out["chest"], shape.full * far)
        out["belly"] = out["belly"] * (1 - shape.full * far)
    out["back"] = trunk * ramp(up, 0.3, 0.42) * (1 - ramp(up, 0.75, 0.88)) * (1 - ramp(ahead, 0.18, 0.36))
    low = (y - shape.low[1]) / s
    hip = trunk | np.isin(name, ["thigh_l", "thigh_r"])
    out["seat"] = hip * ramp(low, -0.15, -0.07) * (1 - ramp(low, 0.07, 0.14)) * (1 - ramp(ahead if trunk.any() else 0 * z, 0.25, 0.48))
    return out


class Layer:
    """
    points, normal, along   places on the skin in the common pose, the way out, and the way down the limb
    file_points, frame      the same places in the file, and axes for each there: along, across, outwards (columns)
    bones, weights          what they hang on
    soft                    0 at the border of a region to 1 inside
    depth, fat, firm        metres to the bone, metres of fat, shear modulus below the fat
    muscle                  0 to 1, how much of what a place gives way is muscle, which gets firmer when it is tensed
    near                    the neighbours of every point
    of, share               for every point of the skin: the points of this layer that carry it, and how much
    """

    def __init__(self, character, use=USUAL, softer=None, apart=APART, seed=0, half=False, shallow=False):
        """softer: {region: number}, 1 is usual for this body, 2 is twice as soft. half: only the left side, for training.
        shallow: a chest that is as firm as the table says and 45 mm deep at most, as in the first clips for the training"""
        s = self.shape = measure(character)
        dice = np.random.default_rng(seed)
        w = regions(s, s.points, s.normal, s.segment)
        unknown = set(use) - set(w)
        if unknown:
            raise ValueError(f"no such region: {', '.join(unknown)}; there are {', '.join(w)}")
        whole = np.max([w[k] for k in use], 0)
        f = s.faces[whole[s.faces].max(1) > 0.02]
        a, b, c = (s.points[f[:, k]] for k in range(3))
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        many = int(area.sum() / (0.27 * apart) ** 2)
        k = dice.choice(len(f), many, p=area / area.sum())
        q = dice.random((many, 2))
        q[q.sum(1) > 1] = 1 - q[q.sum(1) > 1]
        q = np.c_[1 - q.sum(1), q]
        mix = lambda v: np.einsum("nk,nk...->n...", q, v[f[k]])
        x = mix(s.points)
        keep = np.flatnonzero((mix(whole) > 0.03) & (~half | (x[:, 0] > -0.03)))
        near = cKDTree(x[keep]).query_ball_point(x[keep], apart, return_sorted=False)
        free, take = np.ones(len(keep), bool), []
        n = mix(s.normal)[keep]

        def strew(order):
            for i in order:
                if free[i]:
                    take.append(i)
                    j = np.asarray(near[i])
                    free[j[n[j] @ n[i] > 0]] = False  # skin that looks the other way is another limb

        if half:
            strew(range(len(keep)))
        else:  # the right side gets the mirrored points of the left one, as far as the body is the same there, so that both sides swing alike
            left, right = np.flatnonzero(x[keep, 0] >= 0), np.flatnonzero(x[keep, 0] < 0)
            strew(left)
            strew(right[cKDTree(x[keep[right]]).query(x[keep[take]] * [-1, 1, 1])[1]])
            strew(right)  # what is still empty
        keep = keep[take]
        k, q = k[keep], q[keep]
        mix = lambda v: np.einsum("nk,nk...->n...", q, v[f[k]])
        self.points, self.file_points, self.fat = mix(s.points), mix(s.file_points), mix(s.fat)
        self.normal = unit(mix(s.normal))
        flat = np.ones(len(self.points))
        if not shallow:
            self.normal, flat = self.around()
        self.root = mix(s.roots()) if s.full else None
        self.segment = s.segment[f[k, q.argmax(1)]]
        # up to twelve bones hang on the corners of a triangle; the four strongest stay
        B, W = s.bones[f[k]].reshape(len(k), -1), (s.weights[f[k]] * q[..., None]).reshape(len(k), -1)
        full = np.zeros((len(k), len(character.parent)))
        np.add.at(full, (np.arange(len(k))[:, None], B), W)
        self.bones = np.argsort(-full, 1)[:, :4]
        self.weights = np.take_along_axis(full, self.bones, 1)
        self.weights /= self.weights.sum(1, keepdims=True)
        self.region = regions(s, self.points, self.normal, self.segment)
        r = np.array([self.region[k] for k in use])
        legs, chest = np.zeros((2, len(self.points))) if shallow else self.across(flat)
        r = r * flat * (1 - chest)  # deep in a fold, where skin faces skin, it is held
        self.soft = r.max(0)
        part = r / np.maximum(r.sum(0), 1e-6)
        self.firm = np.exp(sum(part[i] * np.log(REGIONS[k][0]) for i, k in enumerate(use)))
        self.softer = np.exp(sum(part[i] * np.log((softer or {}).get(k, 1.0)) for i, k in enumerate(use)))
        most = sum(part[i] * (0.045 if shallow and k == "chest" else REGIONS[k][1]) for i, k in enumerate(use)) * s.scale
        self.deep(most)
        self.depth -= np.maximum(legs, chest) * np.maximum(self.depth - 0.006, 0)  # cloth that is held moves as if the bone were near
        self.fat = np.minimum(self.fat, 0.6 * self.depth)
        self.own = 1 + self.region["chest"] * (self.deep_chest() - 1) if "chest" in use and not shallow else np.ones(len(self.points))
        if "chest" in use and not shallow:
            self.own = self.own * (1 - LINKED * s.full * self.spans() * self.region["chest"])
        self.softer = self.softer * self.own
        self.muscle = self.of_muscle(self.region["chest"] if "chest" in use and not shallow else 0.0)
        self.axes(character)
        near6 = np.c_[self.points, 0.02 * self.normal]
        # left and right do not look at each other: the simulation knows only one half of a body, and that is what the network learned from
        self.side = np.ones(len(self.points), int) if half else np.where(self.points[:, 0] < 0, -1, 1)
        self.near = np.zeros((len(self.points), NEAR), int)
        for q in np.unique(self.side):
            on = np.flatnonzero(self.side == q)
            self.near[on] = on[cKDTree(near6[on]).query(near6[on], NEAR + 1)[1][:, 1:]]
        # the skin above
        skin = np.flatnonzero((whole > 0.03) & (s.points[:, 0] > (0.0 if half else -9.0)))
        d, i = cKDTree(near6).query(np.c_[s.points[skin], 0.02 * s.normal[skin]], 4)
        g = np.exp(-((d / (0.75 * apart)) ** 2)) + 1e-9
        self.skin, self.of, self.share = skin, i, g / g.sum(1, keepdims=True) * ramp(whole[skin], 0.03, 0.25)[:, None]

    def around(self):
        """the way out, evened over 15 mm: at the hem of a suit the skin makes a small step, and the way to the bone must not turn there.
        And how flat the skin is: 0 where it faces itself, as between the thighs"""
        n, many = self.normal, len(self.points)
        d = cKDTree(self.points).sparse_distance_matrix(cKDTree(self.points), 0.028, output_type="coo_matrix")
        i, j = np.r_[d.row, np.arange(many)], np.r_[d.col, np.arange(many)]
        w = np.exp(-((np.r_[d.data, np.zeros(many)] / 0.014) ** 2))
        mean = lambda w: np.stack([np.bincount(i, w * n[j, k], many) for k in range(3)], 1)
        flat = np.linalg.norm(mean(w), axis=1) / np.bincount(i, w, many)
        return unit(mean(w * ((n[i] * n[j]).sum(1) > -0.2))), ramp(flat, 0.35, 0.65)

    def across(self, flat):
        """0 to 1, how much a place lies in the middle of a suit that goes straight across a fold: between the legs, and between the breasts. No skin
        faces skin there, but the cloth is held as the fold behind it is. flat: see around"""
        s = self.shape
        aside, high, low = np.abs(self.points[:, 0]) / s.scale, self.points[:, 1] / s.scale, s.low[1] / s.scale
        legs = np.isin(np.array(SEGMENTS)[self.segment], ["hips", "thigh_l", "thigh_r"]) & (high < low - 0.03)
        lowest = high[legs & (aside < 0.006)].min(initial=np.inf)  # where the legs part
        if np.isfinite(lowest):
            free = flat[legs & (aside < 0.006) & (high < lowest + 0.02)].mean()  # near 0 where a suit follows the fold, 1 where it goes across
            legs = ramp(free, 0.6, 0.9) * legs * ramp(high, lowest - 0.045, lowest - 0.004) * (1 - ramp(high, low - 0.06, low - 0.03))
        chest = s.full * self.region["chest"] * ramp(s.under_ribs(self.points) / s.scale, 0.012, 0.022)
        return legs * (1 - ramp(aside, 0.006, 0.018)), chest * (1 - ramp(aside, 0.004, 0.014))

    def spans(self):
        """0 to 1, whether the suit goes straight from one breast to the other, or into the fold between them"""
        s = self.shape
        on = (np.abs(self.points[:, 0]) < 0.006 * s.scale) & (self.region["chest"] > 0.2)
        return ramp(np.median(s.under_ribs(self.points[on])) / s.scale, 0.012, 0.024) if on.any() else 0.0

    def deep(self, most):
        """how far it is to the bone, and which way"""
        s = self.shape
        far, place = np.full(len(self.points), 9.0), self.points.copy()
        name = np.array(SEGMENTS)[self.segment]
        trunk = np.isin(name, ["hips", "spine", "chest"])
        for part, a, b, ra, rb in s.cores():
            on = trunk | np.char.startswith(name, "thigh") if part in ("hips", "spine") else name == part
            d, p = bars(self.points[on], a, b, ra, rb)
            better = d < far[on]
            i = np.flatnonzero(on)[better]
            far[i], place[i] = d[better], p[better]
        out = s.under_ribs(self.points)
        up = (self.points[:, 1] - s.low[1]) / (s.top[1] - s.low[1])
        ribs = trunk & (up > 0.46)
        far[ribs] = np.minimum(far[ribs], np.maximum(out[ribs], 0.008))
        inward = place - self.points
        inward = np.where(
            (ribs | (far > most * 1.3))[:, None], -self.normal, inward / np.maximum(np.linalg.norm(inward, axis=1, keepdims=True), 1e-9)
        )
        inward = unit(inward - 0.6 * self.normal)
        if s.full:
            deep = s.full * trunk * ramp(self.region["chest"], 0, 0.1) * ramp(out, 0.012 * s.scale, 0.022 * s.scale)
            to = self.root - self.points
            far = far + deep * (np.linalg.norm(to, axis=1) - far)
            inward = unit(inward * (1 - deep[:, None]) + unit(to) * deep[:, None])
        self.depth, self.far = np.clip(np.minimum(far, most), 0.006, None), far
        self.fat = np.minimum(self.fat, 0.6 * self.depth)
        self.inward = inward

    def spread(self, even=0.0):
        """a thin matrix: ways of the layer's points -> ways of all points of the closed skin. even: metres over which every point of the skin goes
        along with those round it (along the skin, so not from one side of a fold to the other), one number or one for each point of the layer"""
        rows, n = np.repeat(self.skin, self.of.shape[1]), len(self.shape.points)
        a = csr_matrix((self.share.ravel(), (rows, self.of.ravel())), (n, len(self.points)))
        most = np.max(even)
        if most > 0:
            f = self.shape.faces
            i, k = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])).T
            moves = np.diff(a.indptr) > 0
            edge = np.linalg.norm(self.shape.points[i] - self.shape.points[k], axis=1)[moves[i] & moves[k]]
            next_to = csr_matrix((np.ones(2 * len(i)), (np.r_[i, k], np.r_[k, i])), (n, n))
            next_to.data[:] = 1
            wide = np.full(n, 1.0) if np.ndim(even) == 0 else a @ (even / most) / np.maximum(np.asarray(a.sum(1)).ravel(), 1e-9)
            some = 0.6 * wide**2  # of its way a point takes from its neighbours, each time
            mix = diags(some / np.maximum(np.diff(next_to.indptr), 1)) @ next_to + diags(1 - some)
            for _ in range(max(1, round(2 * most**2 / (0.6 * (edge**2).mean())))):
                a = mix @ a
            whole = np.asarray(a.sum(1)).ravel()
            a.data[a.data < 0.01] = 0  # what hardly counts only costs time
            a.eliminate_zeros()
            a = diags(whole / np.maximum(np.asarray(a.sum(1)).ravel(), 1e-9)) @ a
        return a.astype(np.float32).tocsr()

    def deep_chest(self):
        """how many times softer the chest is than the table says. What is deeper there than muscle is fat and gland. Both are taken as
        a sheet that hangs from the ribs by its own weight: how far it sinks, against the same sheet of what the table says"""
        real, table = sum(self.sinks(True)), sum(self.sinks())
        return 1 + (SOFTEST - 1) * np.tanh(np.maximum(real / table - 1, 0) / (SOFTEST - 1))  # gently up to the softest

    def sinks(self, chest=False):
        """how far such a sheet sinks because its soft part gives way, and because the muscle below it does; without the weight, which both share"""
        if chest:
            muscle = CHEST_MUSCLE * self.shape.scale
            soft, firm = np.maximum(self.far - muscle, 0), CHEST_SOFT
        else:
            soft, muscle, firm = self.fat, self.depth - self.fat, FAT_FIRM
        return soft**2 / (2 * firm), (muscle * soft + muscle**2 / 2) / self.firm

    def of_muscle(self, chest):
        (soft, meat), (deep, under) = self.sinks(), self.sinks(True)
        return (1 - chest) * meat / (soft + meat) + chest * under / (deep + under)

    def axes(self, character):
        s = self.shape
        way = np.zeros((len(self.points), 3))
        for k, r in enumerate(SEGMENTS):
            root = r.rsplit("_", 1)[0] if r[-2:] in ("_l", "_r") else r
            to = s.joint[f"{NEXT[root]}{r[-2:]}"] - s.joint[r] if root in NEXT else np.array([0, -1.0, 0])
            way[self.segment == k] = to
        a = unit(way - self.normal * (way * self.normal).sum(1, keepdims=True))
        self.along = a
        f = np.stack((a, np.cross(self.normal, a), self.normal), 2)
        self.made = np.einsum("nk,nkab->nab", self.weights, character.made[self.bones])
        self.frame = square(np.einsum("nba,nbc->nac", self.made, f))  # in the file

    def frame_now(self):
        """the same axes in the common pose"""
        return np.stack((self.along, np.cross(self.normal, self.along), self.normal), 2)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def square(m):
    """the nearest axes that stand upright on each other, quickly: the last column keeps its way"""
    n = unit(m[..., 2])
    a = m[..., 0]
    a = unit(a - n * (a * n).sum(-1, keepdims=True))
    return np.stack((a, np.cross(n, a), n), -1)
