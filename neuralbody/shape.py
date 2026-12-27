"""What is measured on a character once: closed skin, weight of every part, how thick its fat is, and how deep its bones lie.

Everything here is in the common pose of the series (upright, facing +z, its left at +x, arms level), in metres."""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

DENSITY = 985.0  # kg/m3 of a whole body with air in its lungs
FAT = 900.0  # kg/m3
USUAL = 1.70  # metres: lengths in our tables belong to a person this tall
SEGMENTS = ["hips", "spine", "chest", "neck", "head", *(f"{r}_{s}" for s in "lr" for r in ("upper_arm", "forearm", "hand", "thigh", "shin", "foot"))]
ABOVE = dict(spine="hips", chest="spine", neck="chest", head="neck")
for _s in "lr":
    ABOVE |= {f"upper_arm_{_s}": "chest", f"forearm_{_s}": f"upper_arm_{_s}", f"hand_{_s}": f"forearm_{_s}"}
    ABOVE |= {f"thigh_{_s}": "hips", f"shin_{_s}": f"thigh_{_s}", f"foot_{_s}": f"shin_{_s}"}
NEXT = dict(upper_arm="forearm", forearm="hand", thigh="shin", shin="foot")
CELL = 0.015  # the body is weighed in columns of this width
# how thick the fat under the skin is, compared with the mean of the whole body (our own rough choice)
FAT_AT = dict(hips=1.7, spine=1.5, chest=1.0, neck=0.6, head=0.35, upper_arm=1.0, forearm=0.5, hand=0.25, thigh=1.3, shin=0.7, foot=0.3)


def ramp(x, a, b):
    """0 up to a, 1 from b on"""
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def solid(v, f, cell=CELL):
    """points spread evenly through a closed body: where columns along z go in and out of its surface"""
    a, b, c = (v[f[:, k]] for k in range(3))
    lo = v.min(0) - cell
    n = np.ceil((v.max(0) - lo) / cell).astype(int) + 1
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    good = np.abs(det) > 1e-12
    a, b, c, det = a[good], b[good], c[good], det[good]
    i0 = np.ceil((np.minimum(np.minimum(a, b), c)[:, :2] - lo[:2]) / cell).astype(int)
    i1 = np.floor((np.maximum(np.maximum(a, b), c)[:, :2] - lo[:2]) / cell).astype(int)
    hits = []
    for dx in range(int((i1 - i0)[:, 0].max()) + 1):
        for dy in range(int((i1 - i0)[:, 1].max()) + 1):
            k = np.flatnonzero((i0[:, 0] + dx <= i1[:, 0]) & (i0[:, 1] + dy <= i1[:, 1]))
            x, y = lo[0] + (i0[k, 0] + dx) * cell + 1e-7, lo[1] + (i0[k, 1] + dy) * cell + 1e-7
            s = ((x - a[k, 0]) * (c[k, 1] - a[k, 1]) - (c[k, 0] - a[k, 0]) * (y - a[k, 1])) / det[k]
            t = ((b[k, 0] - a[k, 0]) * (y - a[k, 1]) - (x - a[k, 0]) * (b[k, 1] - a[k, 1])) / det[k]
            on = (s >= 0) & (t >= 0) & (s + t <= 1)
            z = a[k, 2] + s * (b[k, 2] - a[k, 2]) + t * (c[k, 2] - a[k, 2])
            hits.append(np.stack(((i0[k, 0] + dx) * n[1] + i0[k, 1] + dy, z, np.sign(det[k])), 1)[on])
    h = np.concatenate(hits)
    h = h[np.lexsort((h[:, 1], h[:, 0]))]
    zs = lo[2] + (np.arange(n[2]) + 0.5) * cell
    out, starts = [], np.flatnonzero(np.r_[True, np.diff(h[:, 0]) > 0, True])
    for s, e in zip(starts, starts[1:]):
        inside = -np.cumsum(h[s:e, 2])  # +1 between going in and coming out
        k = np.searchsorted(h[s:e, 1], zs)
        z = zs[(k > 0) & (np.abs(np.r_[0, inside])[k] > 0.5) & (k < e - s)]
        ix, iy = divmod(int(h[s, 0]), n[1])
        out.append(np.stack((np.full(len(z), lo[0] + ix * cell), np.full(len(z), lo[1] + iy * cell), z), 1))
    return np.concatenate(out)


def volume(points, faces):
    """what a closed skin holds, in cubic metres"""
    a, b, c = (points[faces[:, k]] for k in range(3))
    return float(np.einsum("ij,ij->", a, np.cross(b, c))) / 6


def normals(points, faces):
    """of every point, and how much skin belongs to it"""
    a, b, c = (points[faces[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    out, area = np.zeros_like(points), np.zeros(len(points))
    for k in range(3):
        np.add.at(out, faces[:, k], n)
        np.add.at(area, faces[:, k], np.linalg.norm(n, axis=1) / 6)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12), area


class Shape:
    """
    points, faces     the skin without doubled points (a file repeats a point where its picture has a seam); one[i]: which of them point i of the file is
    normal, area      of these points, in the common pose; file_normal: the same in the pose of the file
    segment           which part of the body (SEGMENTS) a point belongs to
    mass, middle, inertia   of every part, from its own volume
    fat               metres of fat under every point
    """

    def __init__(self, character):
        c = self.character = character
        _, first, one = np.unique(np.round(c.file_points, 6), axis=0, return_index=True, return_inverse=True)
        self.first, self.one = first, one.ravel()
        f = self.one[c.faces]
        self.faces = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        self.points, self.file_points = c.points[first], c.file_points[first]
        self.bones, self.weights = c.bones[first], c.weights[first]
        self.normal, self.area = normals(self.points, self.faces)
        self.file_normal, _ = normals(self.file_points, self.faces)
        self.scale = c.height / USUAL
        self.joint = {r: c.joints[i] for r, i in c.roles.items()}
        # which part every bone goes with
        part = {c.roles[r]: k for k, r in enumerate(SEGMENTS)}
        own = np.zeros(len(c.parent), int)
        for j, p in enumerate(c.parent):
            own[j] = part.get(j, own[p] if p >= 0 else 0)
        self.own = own
        self.segment = own[self.bones[np.arange(len(first)), self.weights.argmax(1)]]
        self.neck()
        self.weigh()
        self.trunk()
        self.fatten()

    def neck(self):
        """skeletons for animation often turn the neck in its middle; the vertebrae lie in its back third, and the muscles hold on to them"""
        J, z = self.joint["neck"], self.points[:, 2]
        near = (np.abs(self.points[:, 1] - J[1] - 0.02 * self.scale) < 0.010 * self.scale) & (np.abs(self.points[:, 0] - J[0]) < 0.02 * self.scale)
        near &= np.isin(self.segment, [SEGMENTS.index(k) for k in ("chest", "neck")])
        if near.sum() > 3:
            back, deep = z[near].min(), np.ptp(z[near])
            self.joint["neck"] = np.array([J[0], J[1], np.clip(J[2], back + 0.22 * deep, back + 0.36 * deep)])

    def weigh(self):
        x = solid(self.points, self.faces)
        part = self.segment[cKDTree(self.points).query(x)[1]]
        n = len(SEGMENTS)
        true = volume(self.points, self.faces)
        each = true / len(x) * DENSITY  # the columns are only as good as their width: the closed skin says how much it is in all
        self.volume, self.mass, self.middle, self.inertia = true, np.zeros(n), np.zeros((n, 3)), np.zeros((n, 3, 3))
        for k in range(n):
            p = x[part == k]
            if len(p) == 0:
                self.middle[k] = self.joint[SEGMENTS[k]]
                continue
            d = p - p.mean(0)
            self.mass[k], self.middle[k] = len(p) * each, p.mean(0)
            self.inertia[k] = (np.eye(3) * (d**2).sum() - d.T @ d) * each + np.eye(3) * len(p) * each * CELL**2 / 12
        self.weight = float(self.mass.sum())

    def trunk(self):
        """the outline of the trunk at every height: front and back in the middle, and how wide it is without the arms"""
        J = self.joint
        self.low = 0.5 * (J["thigh_l"] + J["thigh_r"])  # between the hips
        self.top = J["neck"]
        t = (self.points[:, 1] - self.low[1]) / (self.top[1] - self.low[1])
        self.up = t  # 0 between the hips, 1 where the neck begins
        on = np.isin(self.segment, [0, 1, 2])
        levels = np.linspace(-0.12, 1.0, 29)
        front, back, wide = np.zeros(29), np.zeros(29), np.zeros(29)
        for k, h in enumerate(levels):
            if h > 0.95:  # some skins belong to the neck already here
                on = np.isin(self.segment, [0, 1, 2, SEGMENTS.index("neck")])
            near = on & (np.abs(t - h) < 0.04)
            mid = near & (np.abs(self.points[:, 0]) < 0.035 * self.scale)
            front[k], back[k] = self.points[mid, 2].max(), self.points[mid, 2].min()
            wide[k] = np.abs(self.points[near, 0]).max()
        # soft tissue on the chest is no part of the rib cage: a breastbone lies at most about 3 cm in front of the line from belly to throat
        low, high = np.interp([0.38, 0.94], levels, front)
        way = np.clip((levels - 0.38) / 0.56, 0, 1)
        over = front - low - (high - low) * way - 4 * way * (1 - way) * 0.034 * self.scale
        front -= over * ramp(over, 0.008 * self.scale, 0.020 * self.scale)
        self.full = float(ramp(over.max(), 0.008 * self.scale, 0.020 * self.scale))  # 1: a chest with much soft tissue
        self.levels, self.front, self.back, self.wide = levels, front, back, wide

    def inside(self, up, side, deep):
        """a place in the trunk: up 0 (hips) to 1 (neck), side in metres outwards for a person of 1.70 m, deep 0 (skin of the back) to 1 (skin of the front)"""
        z = np.interp(up, self.levels, self.back) * (1 - deep) + np.interp(up, self.levels, self.front) * deep
        return np.array([side * self.scale, self.low[1] + up * (self.top[1] - self.low[1]), z])

    def fatten(self):
        """how much fat: from weight and height, after Deurenberg et al. 1991 (30 years old, midway between women and men);
        four fifths of it lie under the skin"""
        bmi = self.weight / self.character.height**2
        self.fat_share = float(np.clip(1.20 * bmi + 0.23 * 30 - 10.8 * 0.5 - 5.4, 6, 50)) / 100
        at = np.array([FAT_AT[SEGMENTS[k].rsplit("_", 1)[0] if SEGMENTS[k][-2:] in ("_l", "_r") else SEGMENTS[k]] for k in range(len(SEGMENTS))])
        share = np.zeros(len(self.points))
        for k in range(self.bones.shape[1]):  # softly from one part to the next
            share += self.weights[:, k] * at[self.own[self.bones[:, k]]]
        self.fat = share * (0.8 * self.fat_share * self.weight / FAT) / (share * self.area).sum()

    def cage(self):
        """the rib cage: for 12 levels, from the first rib down, how high its side is (as in `inside`), half its breadth, and where its back and front lie.
        A person of 1.70 m has ribs about 27 cm wide; they never come nearer to the skin than fat and a thin muscle need"""
        up = np.interp(np.arange(12), [0, 11], [0.92, 0.42])
        breadth = np.array([0.42, 0.62, 0.76, 0.86, 0.93, 0.97, 1.0, 1.0, 0.97, 0.90, 0.80, 0.66])
        fat = float(np.median(self.fat[(self.segment == 2) | (self.segment == 1)]))
        low = (self.levels > 0.42) & (self.levels < 0.62)
        most = min(0.135 * self.scale, float((self.wide[low] - fat - 0.010).min()) / 0.97)
        front, back = np.interp(up, self.levels, self.front), np.interp(up, self.levels, self.back)
        return up, breadth * most, back + fat + 0.030 * self.scale, front - fat - 0.007 * self.scale

    def under_ribs(self, points, place=False):
        """how far points of the trunk lie outside the rib cage; place: also where they meet it on the way to the middle of the trunk"""
        up, half, back, front = self.cage()
        t = (points[:, 1] - self.low[1]) / (self.top[1] - self.low[1])
        b, z0, z1 = (np.interp(t, up[::-1], a[::-1]) for a in (half, back, front))
        x, z = points[:, 0] / b, (points[:, 2] - (z0 + z1) / 2) / ((z1 - z0) / 2)
        far = np.sqrt(x * x + z * z)
        out = np.hypot(points[:, 0], points[:, 2] - (z0 + z1) / 2) * (1 - 1 / np.maximum(far, 1e-6))
        if not place:
            return out
        middle = np.stack((0 * t, points[:, 1], (z0 + z1) / 2), 1)
        return out, middle + (points - middle) / np.maximum(far, 1e-6)[:, None]

    def roots(self):
        """where on the ribs the soft tissue in front of them begins, for every point of the skin. At the edge that is straight behind the skin; in
        between, the places are spread like a net that is held at this edge, so that the ways from the skin to them never cross, not even where
        the tissue hangs over its own fold"""
        if not hasattr(self, "_roots"):
            trunk = np.isin(self.segment, [0, 1, 2])
            out, place = self.under_ribs(self.points, place=True)
            free = trunk & (out > 0.012 * self.scale) & (self.up > 0.32) & (self.up < 0.93) & (self.points[:, 2] > self.joint["chest"][2])
            f, n = self.faces, len(self.points)
            a, b = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])).T
            near = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), (n, n)).tocsr()
            near.data[:] = 1
            i, held = np.flatnonzero(free), np.flatnonzero(~free)
            many = np.maximum(np.asarray(near.sum(1)).ravel(), 1)
            L = diags(many[i] + 1e-6) - near[i][:, i]
            place[i] = splu(L.tocsc()).solve(near[i][:, held] @ place[held] + 1e-6 * place[i])
            self._roots = self.under_ribs(place, place=True)[1]
        return self._roots

    def cores(self):
        """the bones as round bars: (part, from, to, thickness at both ends). Ribs are left out here, they breathe"""
        s, J = self.scale, self.joint
        out = []
        for side in "lr":
            for r, a, b in (("upper_arm", 0.022, 0.016), ("forearm", 0.019, 0.017), ("thigh", 0.024, 0.022), ("shin", 0.026, 0.017)):
                p, q = J[f"{r}_{side}"], J[f"{NEXT[r]}_{side}"]
                m = 0.5 * (p + q)
                if r == "shin":
                    m = m + [0, 0, 0.012 * s]
                thin = dict(upper_arm=0.012, forearm=0.014, thigh=0.015, shin=0.017)[r]
                out += [(f"{r}_{side}", p, m, a * s, thin * s), (f"{r}_{side}", m, q, thin * s, b * s)]
        out.append(("hips", self.inside(0.02, 0, 0.45) + [0.08 * s, 0, 0], self.inside(0.02, 0, 0.45) - [0.08 * s, 0, 0], 0.045 * s, 0.045 * s))
        out.append(("spine", self.inside(0.0, 0, 0.26), self.inside(0.5, 0, 0.30), 0.028 * s, 0.026 * s))
        return out


def measure(character):
    """the Shape of a character; measured only once"""
    if getattr(character, "_shape", None) is None:
        character._shape = Shape(character)
    return character._shape


def bars(points, a, b, ra, rb):
    """how far points are from a round bar, and the nearest place on it"""
    d = b - a
    t = np.clip((points - a) @ d / max(d @ d, 1e-12), 0, 1)
    way = points - a - t[:, None] * d
    far = np.linalg.norm(way, axis=1)
    thick = ra + (rb - ra) * t
    return far - thick, points - way * (1 - thick / np.maximum(far, 1e-9))[:, None]
