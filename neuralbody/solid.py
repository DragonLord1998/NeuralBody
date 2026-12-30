"""The inside of a body as solid blocks (tetrahedra), for a slow and exact simulation, and to look at.

    python -m neuralbody solid alex.glb --out alex.blocks [--mesh alex.msh]

Every block fills its piece of the body, shares its corners with its neighbours, and says what it is made of: bone, rib, muscle (which of the 132,
and which way its fibres run), fat, gland, or organs. Where bone, muscle and fat lie comes from what this repo knows of the character already:
Shape (fat, bones, rib cage), Chest (ribs) and Muscles. Only what is special about a breast is new: the gland, and the ligaments that hold it.

The skin is far thinner than a block (1.5 mm), so it is no block: it is the outer faces, for a simulation a shell. Ligaments are thinner still, so
they are cables from corner to corner that only pull, as in the breast model of Mira et al. 2018 (arxiv.org/abs/1811.10221).

Making blocks needs more than the rest of this repo: pip install "neuralbody[solid]". Reading them (`load`) needs numpy only."""

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .breathing import Chest
from .layer import CHEST_MUSCLE, regions, unit
from .muscles import Muscles
from .shape import SEGMENTS, bars, measure, ramp

NU = 0.46  # as in train/simulate.py: nearly nothing changes its volume, and simple blocks do not lock yet
KINDS = ["bone", "rib", "muscle", "fat", "gland", "organs"]
BONE, RIB, MUSCLE, FAT, GLAND, ORGANS = range(6)
# For the simulation. dense: kg/m3; shear: Pa, at rest; Young's modulus is three times that, as nearly nothing changes its volume.
# Breast: published Young's moduli run from 0.3 to 30 kPa (table 1 of PMC10106631), and what was fitted to how real breasts hang when their owner turns lies at the
# soft end, 0.2 to 0.3 kPa (Mira et al. 2018). Ours, 1.5 kPa for fat and 2.5 for gland, lie between: a start, to be tuned against pictures of how flesh hangs and swings.
# Muscle: gastrocnemius 16.5 kPa at rest, 225 pulling (PMC5769952), Young's modulus: `tense` is how many times firmer it gets along its fibres.
STUFF = dict(
    bone=dict(dense=1300, shear=None),  # None: goes with the skeleton and does not give way
    rib=dict(dense=1300, shear=None),
    muscle=dict(dense=1060, shear=5500, tense=13.6),
    fat=dict(dense=900, shear=900),  # as in layer.py: fat with its fine walls, under the skin of the whole body
    gland=dict(dense=1040, shear=820),
    organs=dict(dense=700, shear=1500),  # lungs and belly together; our own choice
breast_fat=dict(dense=900, shear=500),  # fat blocks with `breast` set; CHEST_SOFT of layer.py
    skin=dict(dense=1100, young=60e3, thick=1.5e-3),
    ligament=dict(young=120e3),  # that of the fascia (Mira et al. 2018); pulls only
)
CELL = 0.003  # metres: the body is looked at in a grid so fine before its skin is made anew
FINE, COARSE, SMALL = 0.0075, 0.020, 0.0068  # metres, edges of blocks: in the breasts, elsewhere, at hands and feet
MEAT = 1.1  # the muscles of the table, and a tenth for those that are not in it: so much muscle there is in every part, the rest of the room is fat
THIN = 0.0016  # metres: a layer of fat is never made thinner
GLAND_PART = 0.25  # part of a breast that is gland. Measured on 80 women: 1 to 76 %, 21 % on average (PMC5052327); more in the young


# ---- the skin made anew: closed, without eyes and mouth, its triangles as large as the blocks shall be ----
def crust(s):
    """a closed surface round the body -> points, faces"""
    from skimage.measure import marching_cubes

    f = s.faces
    a, b, c = (s.points[f[:, k]] for k in range(3))
    # the skin as close dots, with the way out at each
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1) / 2
    many = np.ceil(area / (0.35 * CELL) ** 2).astype(int).clip(1)
    k = np.repeat(np.arange(len(f)), many)
    q = np.random.default_rng(0).random((len(k), 2))
    q[q.sum(1) > 1] = 1 - q[q.sum(1) > 1]
    dots = a[k] + q[:, :1] * (b - a)[k] + q[:, 1:] * (c - a)[k]
    tree = cKDTree(dots)
    lo = s.points.min(0) - np.array([4, 4, 3.5]) * CELL  # so that `solid` looks at the same places
    size = np.ceil((s.points.max(0) + 4 * CELL - lo) / CELL).astype(int)
    inside = filled(s.points, f, lo, size)
    near = np.zeros(size, bool)
    i = ((dots - lo) / CELL).astype(int)
    near[tuple(i.T)] = True
    from scipy.ndimage import binary_closing, binary_dilation, binary_fill_holes, distance_transform_edt, gaussian_filter, label

    inside = binary_fill_holes(inside)
    band = np.argwhere(binary_dilation(near, iterations=3))
    d, _ = tree.query(lo + band * CELL, workers=-1)
    field = np.where(inside, 1.0, -1.0) * 4 * CELL
    t = tuple(band.T)
    field[t] = np.sign(field[t]) * np.minimum(d, 4 * CELL)
    # the head as if under a tight cap: the gap behind an ear, nostrils and the bag of the mouth are too fine for blocks
    chin = int((s.joint["head"][1] - lo[1]) / CELL)
    cap = inside[:, chin:]
    ball = np.linalg.norm(np.stack(np.meshgrid(*[np.arange(-4, 5)] * 3, indexing="ij")), axis=0) <= 4
    cap = binary_closing(np.pad(cap, 5), ball)[5:-5, 5:-5, 5:-5]
    cap = binary_fill_holes(np.pad(cap, ((0, 0), (1, 1), (0, 0)), constant_values=((0, 0), (0, 0), (0, 0))))[:, 1:-1]
    far = distance_transform_edt(cap) - distance_transform_edt(~cap)
    blend = ramp(np.arange(size[1]) * 1.0, chin, chin + 8)[None, :, None]
    capped = gaussian_filter(np.clip(far, -4, 4) * CELL, 1.6)
    field = gaussian_filter(field, 0.8)
    field[:, chin:] = field[:, chin:] * (1 - blend[:, chin:]) + capped * blend[:, chin:]
    parts, _ = label(field > 0)
    main = np.bincount(parts.ravel())[1:].argmax() + 1
    field[(parts != main) & (field > 0)] = -CELL
    field = np.where(field > 0, 1, -1) * np.maximum(np.abs(field), 0.2 * CELL)  # no triangle without a size
    v, f, _, _ = marching_cubes(field, 0.0)
    f = f[:, ::-1] if signed(v, f) < 0 else f
    return lo + v * CELL, f


def anew(v, f, size):
    """the same surface with triangles of these sizes"""
    import mmgpy

    m = mmgpy.MmgMeshS(1000 * np.asarray(v, float), np.asarray(f, np.int32))  # millimetres: it takes what is tiny for nothing
    m.set_field("metric", 1000 * np.asarray(size, float)[:, None])
    m.remesh(hausd=2.5, hgrad=1.25, hmin=4.0, hmax=22.0, ar=80.0, verbose=-1)
    return np.asarray(m.get_vertices()) / 1000, np.asarray(m.get_triangles()).astype(int)


def signed(v, f):
    a, b, c = (v[f[:, k]] for k in range(3))
    return np.einsum("ij,ij->", a, np.cross(b, c)) / 6


def filled(v, f, lo, size):
    """which places of the grid lie in the body: columns along z that go in and out of the skin"""
    from .shape import solid

    out = np.zeros(size, bool)
    x = solid(v, f, CELL)
    i = np.round((x - lo) / CELL).astype(int)
    out[tuple(np.clip(i, 0, size - 1).T)] = True
    return out


class Breasts:
    """The two breasts of a full chest: all that lies in front of the chest muscle there"""

    def __init__(self, s):
        self.s, self.muscle = s, CHEST_MUSCLE * s.scale
        w = regions(s, s.points, s.normal, s.segment)["chest"]
        out = s.under_ribs(s.points)
        tips = []
        for m in (1, -1):
            on = np.flatnonzero((w > 0.5) & (m * s.points[:, 0] > 0.02) & (out > 0.03))
            if len(on):
                tips.append(s.points[on[s.points[on, 2].argmax()]])
        self.there = s.full > 0.5 and len(tips) == 2
        if not self.there:
            return
        t = (tips[0] + tips[1] * [-1, 1, 1]) / 2  # alike on both sides
        self.tips = np.array([t, t * [-1, 1, 1]])
        self.roots = s.under_ribs(self.tips, place=True)[1]
        # how far a breast reaches round its axis, in 24 directions: where the skin comes down to the chest wall
        on = (w > 0.3) & (out > self.muscle + 0.012 * s.scale)
        self.skin = s.points[on]
        t, r, a = self.about(self.skin)
        self.wide = np.array([np.quantile(r[np.abs((a - q + np.pi) % (2 * np.pi) - np.pi) < 0.25], 0.97) for q in self.turns()])

    @staticmethod
    def turns():
        return np.arange(24) * np.pi / 12

    def axes(self, side):
        z = unit(self.tips[side] - self.roots[side])
        x = unit(np.cross([0, 1.0, 0], z))
        return x, np.cross(z, x), z

    def about(self, x):
        """round the axis of the nearer breast: 0 on the ribs to 1 at the tip; metres from the axis; angle, 0 outwards, a quarter turn up"""
        side = (x[:, 0] < 0).astype(int)
        t, r, a = np.zeros((3, len(x)))
        for k in range(2):
            on = side == k
            ex, ey, ez = self.axes(k)
            d = x[on] - self.roots[k]
            t[on] = d @ ez / np.linalg.norm(self.tips[k] - self.roots[k])
            u, v = d @ ex * (1 - 2 * k), d @ ey
            r[on], a[on] = np.hypot(u, v), np.arctan2(v, u)
        return t, r, a

    def reach(self, a):
        q = self.turns()
        return np.interp(a % (2 * np.pi), np.r_[q, 2 * np.pi], np.r_[self.wide, self.wide[0]])

    def far(self, x):
        """metres from what is certainly a breast, for the size of blocks"""
        return cKDTree(self.skin).query(x)[0]

    def gland(self, x):
        """the smaller, the more surely gland: a cone from a wide foot on the chest muscle to the tip, a little further up and outwards, as in life"""
        t, r, a = self.about(x)
        more = 1 + 0.18 * np.cos(a - 0.8)
        return r / (self.reach(a) * more * np.maximum(1.0 - 0.80 * np.clip(t, 0, 1), 0.05)) + 9 * (t > 0.965)


def right(x, T):
    """corners in the order that gives every block a volume above 0"""
    T = T.copy()
    turned = volumes(x, T) < 0
    T[turned] = T[turned][:, [0, 2, 1, 3]]
    return T


def volumes(x, T):
    a, b, c, d = (x[T[:, k]] for k in range(4))
    return np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) / 6


def angles(x, T):
    """the smallest and the largest angle between two faces of every block, in degrees"""
    p = x[T]
    n = [unit(np.cross(p[:, j] - p[:, i], p[:, k] - p[:, i]) * s) for i, j, k, s in ((1, 2, 3, 1), (0, 2, 3, -1), (0, 1, 3, 1), (0, 1, 2, -1))]
    a = np.degrees([np.arccos(np.clip(-(n[i] * n[j]).sum(1), -1, 1)) for i in range(4) for j in range(i)])
    return a.min(0), a.max(0)


def prisms(f, inner, outer):
    """each prism between two layers makes three blocks; sorted corners, so neighbours agree. inner, outer: what is added to the numbers of the points"""
    q = np.sort(f, 1)
    l, o = q + inner, q + outer
    return np.concatenate((np.c_[o, l[:, 2]], np.c_[o[:, 0], o[:, 1], l[:, 1], l[:, 2]], np.c_[o[:, 0], l]))


def cutting(v, f):
    """which faces are cut by an edge of another one"""
    e = np.unique(np.sort(np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])), 1), axis=0)
    p, d = v[e[:, 0]], v[e[:, 1]] - v[e[:, 0]]
    mid, size = v[f].mean(1), np.linalg.norm(v[f] - v[f].mean(1, keepdims=True), axis=2).max(1)
    bad = np.zeros(len(f), bool)
    half = np.linalg.norm(d, axis=1) / 2
    for lo, hi in ((0, 0.006), (0.006, 0.012), (0.012, 1)):  # by size, or the largest would make many pairs of the small
        on = np.flatnonzero((half > lo) & (half <= hi))
        if not len(on):
            continue
        near = cKDTree(mid).query_ball_point(p[on] + d[on] / 2, half[on] + np.quantile(size, 0.999), workers=-1)
        i = np.repeat(on, [len(q) for q in near])
        j = np.concatenate([np.asarray(q, int) for q in near])
        free = ~(f[j][:, :, None] == e[i][:, None, :]).any((1, 2))
        i, j = i[free], j[free]
        a, u, w = v[f[j, 0]], v[f[j, 1]] - v[f[j, 0]], v[f[j, 2]] - v[f[j, 0]]
        h = np.cross(d[i], w)
        det = (u * h).sum(1)
        det = np.where(np.abs(det) < 1e-18, 1e-18, det)
        s = p[i] - a
        b = (s * h).sum(1) / det
        q = np.cross(s, u)
        c = (d[i] * q).sum(1) / det
        t = (w * q).sum(1) / det
        hit = (b >= 0) & (c >= 0) & (b + c <= 1) & (t >= 0) & (t <= 1)
        bad[j[hit]] = True
    return bad


class Blocks:
    """
    points      n x 3 metres in the common pose of the series; file_points: in the pose of the file
    blocks      m x 4 corners each
    kind        of every block, see KINDS; breast: belongs to a breast; muscle: which of Muscles.names (255: none); fibre: which way it pulls
    skin        k x 3, the outer faces, looking out
    cables      l x 2 corners, ligaments; cable_area: square metres of each; cable_kind: 0 inside a breast, 1 the ring that holds it to the chest
    bones, weights     what every corner hangs on, like the points of a skin
    three, by   the three points of the closed skin nearest to every corner and how much each counts; follows: 1 on the skin to 0 on bone
    held        corners of bone and rib: they go with the skeleton
    """

    def __init__(self, character, say=lambda *_: None):
        s = self.shape = measure(character)
        self.character = character
        self.muscles = Muscles(character)
        self.breasts = Breasts(s)
        self.make(say)
        self.nearest()
        self.hang()
        say("what every corner hangs on")
        self.name()
        say("what every block is made of")
        self.fasten()
        say(f"{len(self.cables)} pieces of ligament")

    # ---- shape ----
    def wide(self, x):
        """how long the edges of blocks shall be there"""
        s, J = self.shape, self.shape.joint
        size = np.full(len(x), COARSE)
        head = ramp(x[:, 1], J["head"][1] - 0.02, J["head"][1] + 0.03)
        ends = [J[f"{r}_{q}"] for q in "lr" for r in ("hand", "foot")]
        hand = ramp(np.abs(x[:, 0]), ends[0][0] - 0.03, ends[0][0] + 0.05)
        foot = 1 - ramp(x[:, 1], ends[1][1] * 0.8, ends[1][1] * 1.6)
        size += (SMALL - COARSE) * np.max([0.45 * head, hand, 0.75 * foot], 0)
        arm = ramp(np.abs(x[:, 0]), J["upper_arm_l"][0], J["forearm_l"][0])
        size = np.minimum(size, COARSE - 0.004 * arm)
        size = np.minimum(size, COARSE - 0.005 * (1 - ramp(x[:, 1], J["shin_l"][1] - 0.1, J["shin_l"][1])))
        if self.breasts.there:
            size = np.minimum(size, FINE + (COARSE - FINE) * ramp(self.breasts.far(x), 0.012, 0.075))
        return size

    def make(self, say):
        import pyvista as pv
        import tetgen
    
        s = self.shape
        v, f = crust(s)
        say(f"closed skin, {len(v)} points, {1000 * signed(v, f):.1f} litres")
        v, f = anew(v, f, self.wide(v))
        say(f"skin made anew, {len(v)} points, {1000 * signed(v, f):.1f} litres")
        far, i = cKDTree(s.points).query(v, 3)
        g = 1 / np.maximum(far, 1e-4)
        fat = (s.fat[i] * g).sum(1) / g.sum(1)
        if self.breasts.there:  # a wall of fat round the gland: at least one layer of it, thicker than elsewhere
            fat = np.maximum(fat, 0.006 * (1 - ramp(self.breasts.far(v), 0.0, 0.02)))
        n = vertex_normals(v, f)
        # an ear or a finger has no room for a layer as elsewhere
        fat = np.minimum(np.maximum(fat, THIN), 0.22 * through(v, f, n))
        a = round_(f, len(v))
        for _ in range(3):
            fat = np.minimum(fat, 0.5 * fat + 0.5 * (a @ fat))
        for tries in range(60):
            way = n = vertex_normals(v, f)
            for _ in range(2):  # ways inward that do not cross in a fold
                way = unit(0.4 * n + 0.6 * (a @ way))
            inner = v - fat[:, None] * way
            made = prisms(f, 0, len(v))
            ref = volumes(np.concatenate((v - 1e-5 * n, v)), made)
            good = volumes(np.concatenate((inner, v)), made) / ref * 1e-5
            bad = np.zeros(len(v), bool)
            on = np.tile(f, (3, 1))
            bad[on[~(good > 0.2 * fat[on].min(1))]] = True
            bad[f[cutting(inner, f)]] = True
            if not bad.any():
                break
            bad = (a @ bad.astype(float)) > 0
            fat = np.where(bad, 0.8 * fat, fat)
            if tries > 5:  # a rim of an ear, a corner of the mouth: too fine for blocks, so it is rounded off
                v = np.where(bad[:, None], 0.5 * v + 0.5 * (a @ v), v)
                fat = np.where(bad, np.maximum(fat, 0.0003), fat)
        assert not bad.any(), "the layer under the skin runs through itself"
        say(f"layer under the skin after {tries + 1} tries, {1000 * fat.min():.2f} to {1000 * fat.max():.1f} mm")
        t = tetgen.TetGen(pv.make_tri_mesh(inner, f))
        t.tetrahedralize(switches="pq1.3/14O4/7YmQ", bgmesh=self.sizes(inner))
        x, T = np.asarray(t.node), np.asarray(t.elem)[:, :4].astype(int)
        m = len(v)
        assert np.abs(x[:m] - inner).max() < 1e-9, "the layer and the inside must share their corners"
        wall = prisms(f, 0, len(x))
        self.skin = f + len(x)
        self.points, self.blocks = np.concatenate((x, v)), np.concatenate((T, wall))
        self.blocks = right(self.points, self.blocks)
        self.under = np.arange(m)  # the corners between that layer and the inside
        self.wall = np.arange(len(self.blocks)) >= len(T)
        self.middle = self.points[self.blocks].mean(1)
        self.volume = volumes(self.points, self.blocks)
        say(f"{len(self.blocks)} blocks, {len(self.points)} corners, {1000 * self.volume.sum():.1f} litres")

    def sizes(self, x):
        """a coarse net of blocks round the body that says how large the real ones shall be"""
        import pyvista as pv
        from scipy.spatial import Delaunay

        step, lo, hi = 0.02, x.min(0) - 0.03, x.max(0) + 0.05
        g = np.stack(np.meshgrid(*(np.arange(a, b, step) for a, b in zip(lo, hi)), indexing="ij"), -1).reshape(-1, 3)
        d, _ = cKDTree(x).query(g)
        g = g[self.near_body(g, d)]
        g = g + np.random.default_rng(0).uniform(-1e-4, 1e-4, g.shape)
        g = np.concatenate((g, [[a, b, c] for a in (lo[0] - 1, hi[0] + 1) for b in (lo[1] - 1, hi[1] + 1) for c in (lo[2] - 1, hi[2] + 1)]))
        T = right(g, Delaunay(g).simplices)
        size = self.wide(g)
        s = self.shape
        out, up = s.under_ribs(g), (g[:, 1] - s.low[1]) / (s.top[1] - s.low[1])
        trunk = (np.abs(g[:, 0]) < s.joint["upper_arm_l"][0]) & (up > 0.36) & (up < 1.0)
        shell = trunk * (1 - ramp(np.abs(out), 0.012, 0.035))
        size = np.minimum(size, COARSE - (COARSE - 0.0105) * shell)
        size = np.where(trunk & (out < -0.035), 0.026, size)  # lungs
        grid = pv.UnstructuredGrid(np.c_[np.full(len(T), 4), T].ravel(), np.full(len(T), 10), g)
        grid.point_data["target_size"] = size
        return grid

    @staticmethod
    def near_body(g, d):
        return d < 0.16

    # ---- where every corner lies, and what it hangs on ----
    def nearest(self):
        """the place on the closed skin nearest to every corner"""
        import igl

        s = self.shape
        # eyes and the bag of the mouth lie inside: a corner of the skin looks outwards as the skin does
        _, i, p = igl.point_mesh_squared_distance(self.points, s.points, s.faces.astype(np.int64))
        i = np.asarray(i).ravel()
        self.three = s.faces[i]
        a, b, c = (s.points[self.three[:, k]] for k in range(3))
        self.by = np.clip(np.asarray(igl.barycentric_coordinates(p.copy(), a.copy(), b.copy(), c.copy())), 0, 1)
        self.by = np.nan_to_num(self.by, nan=1 / 3)
        self.by /= self.by.sum(1, keepdims=True)
        self.away = np.linalg.norm(self.points - p, axis=1)

    def hang(self):
        """bones pull on the skin as they do in the file, on their own middle as a whole, and in between it goes over evenly, as heat would"""
        import igl
        from scipy.sparse.linalg import splu

        s, x, n = self.shape, self.points, len(self.points)
        J = len(self.character.parent)
        L = -igl.cotmatrix(x, self.blocks.astype(np.int64)).tocsr()
        W = np.zeros((n, J))
        rim = np.unique(self.skin)
        for k in range(3):
            q = self.three[rim, k]
            for m in range(s.bones.shape[1]):
                np.add.at(W, (rim, s.bones[q, m]), self.by[rim, k] * s.weights[q, m])
        known = np.zeros(n, bool)
        known[rim] = True
        for name, a, b, ra, rb in self.bars():
            part = name.split(":")[0]
            if part in ("hips", "spine") or ":" in name:
                continue
            d, _ = bars(x, a, b, ra, rb)
            t = (x - s.joint[part]) @ (s.joint[self.next(part)] - s.joint[part]) / ((s.joint[self.next(part)] - s.joint[part]) ** 2).sum()
            on = (d < 0) & (t > 0.12) & (t < 0.88) & ~known
            # an arm for the animation often turns by a second bone half way down: as the skin there does
            W[on] = 0
            near = cKDTree(x[rim]).query(x[on])[1]
            W[on] = W[rim[near]]
            known[on] = True
        free = np.flatnonzero(~known)
        fix = np.flatnonzero(known)
        solve = splu(L[free][:, free].tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        W[free] = solve.solve(-(L[free][:, fix] @ W[fix]))
        W = np.maximum(W, 0)
        self.whole = W / W.sum(1, keepdims=True)
        self.bones = np.argsort(-W, 1)[:, :4]
        self.weights = np.take_along_axis(W, self.bones, 1)
        self.weights /= self.weights.sum(1, keepdims=True)
        part = np.zeros((n, len(SEGMENTS)))
        for j in range(J):
            part[:, s.own[j]] += W[:, j]
        self.part = part
        self.L = L
        # in the pose of the file: on the skin as the skin is, inside by undoing what the bones do
        c = self.character
        M = np.einsum("nk,nkab->nab", self.weights, c.made[self.bones])
        t = np.einsum("nk,nka->na", self.weights, (c.joints - np.einsum("jab,jb->ja", c.made, c.file_joints))[self.bones])
        self.file_points = np.linalg.solve(M, (x - t)[:, :, None])[:, :, 0]

    @staticmethod
    def next(part):
        from .shape import NEXT

        root, q = part.rsplit("_", 1)
        return f"{NEXT[root]}_{q}"

    def bars(self):
        """all bones as bars: those of Shape, and those it leaves out as they matter little to flesh: neck, collar bones, hands and feet, upper spine"""
        s, J, k = self.shape, self.shape.joint, self.shape.scale
        out = list(s.cores())
        top = s.inside(0.5, 0, 0.30)
        high = s.inside(0.80, 0, 0.22)
        out += [("spine:upper", top, high, 0.024 * k, 0.020 * k), ("spine:top", high, J["neck"], 0.020 * k, 0.014 * k), ("neck:", J["neck"], J["head"], 0.014 * k, 0.014 * k)]
        for q in "lr":
            m = 1 if q == "l" else -1
            out.append((f"collar:{q}", s.inside(0.93, 0.018 * m, 0.80), J[f"upper_arm_{q}"] + [0, 0.012 * k, 0.012 * k], 0.006 * k, 0.007 * k))
            out.append((f"pelvis:{q}", s.inside(0.02, 0.05 * m, 0.40), s.inside(0.20, 0.105 * m, 0.42), 0.022 * k, 0.012 * k))
            out.append((f"hip:{q}", s.inside(0.02, 0.05 * m, 0.45), J[f"thigh_{q}"], 0.026 * k, 0.024 * k))
            hand, foot, toes = J[f"hand_{q}"], J[f"foot_{q}"], J[f"toes_{q}"]
            for r in ("thumb", "index", "middle", "ring", "little"):
                w = [hand] + [J[f"{r}_{i}_{q}"] for i in (1, 2, 3) if f"{r}_{i}_{q}" in J]
                w.append(w[-1] + 0.8 * (w[-1] - w[-2]))
                out += [(f"finger:{q}", a, b, 0.0045 * k, 0.004 * k) for a, b in zip(w, w[1:])]
            heel = foot * [1, 0.35, 1] + [0, 0, -0.025 * k]
            out += [(f"foot:{q}", foot, heel, 0.018 * k, 0.016 * k), (f"foot:{q}", foot, toes + [0, 0.012 * k, 0], 0.017 * k, 0.008 * k)]
        return out

    # ---- what every block is made of ----
    def name(self):
        s, x, k = self.shape, self.middle, self.shape.scale
        part = self.part[self.blocks].mean(1)
        seg = part.argmax(1)
        name = np.array(SEGMENTS)[seg]
        trunk = np.isin(name, ["hips", "spine", "chest"])
        head = name == "head"
        up = (x[:, 1] - s.low[1]) / (s.top[1] - s.low[1])
        out = s.under_ribs(x)
        away = self.away[self.blocks].mean(1)
        fat = (s.fat[self.three] * self.by).sum(1)[self.blocks].mean(1)
        kind = np.full(len(x), MUSCLE)
        # the trunk: ribs, what is in them, the wall of the belly and what is in it
        caged = trunk & (up > 0.42) & (up < 0.945)
        ribs = Chest(self.character).ribs().reshape(-1, 3)
        near = cKDTree(ribs).query(x)[0]
        shell = caged & (out > -0.010 * k) & (out <= 0.001)
        kind[caged & (out <= -0.010 * k)] = ORGANS
        z = np.interp(up, s.levels, s.front)
        breastbone = caged & (up > 0.56) & (np.abs(x[:, 0]) < 0.019 * k) & (x[:, 2] > 0) & (out > -0.011 * k) & (out < 0.002)
        belly = trunk & ~caged & (up <= 0.43) & (up > -0.10)
        near_by, way = self.meat(x)
        which = near_by.argmin(1)
        meat = near_by.min(1)
        kind[belly & (away > fat + 0.014 * k) & (meat > 1.0)] = ORGANS
        self.shell = shell
        for bar, a, b, ra, rb in self.bars():
            kind[bars(x, a, b, ra, rb)[0] < 0] = BONE
        kind[(shell & (near < 0.0062 * k)) | breastbone] = RIB
        # the head: skin and thin muscle, skull, brain. The jaw and the face are taken as bone below their flesh
        brow = s.joint["head"][1] + 0.075 * k
        flesh = np.where(x[:, 1] > brow, 0.006, 0.013) * k
        kind[head & (away > flesh)] = BONE
        kind[head & (away > flesh + 0.008 * k) & (x[:, 1] > brow - 0.02 * k)] = ORGANS
        kind[self.wall] = FAT
        self.breast = np.zeros(len(x), bool)
        if self.breasts.there:
            b = self.breasts
            t, r, a = b.about(x)
            chest = regions(s, s.points, s.normal, s.segment)["chest"]
            chest = (chest[self.three] * self.by).sum(1)[self.blocks].mean(1)
            on = self.breast = trunk & (out > b.muscle) & (r < 1.12 * b.reach(a)) & (chest > 0.12) & (x[:, 2] > s.joint["chest"][2]) & (kind != BONE)
            kind[on] = FAT
            can = on & ~self.wall & (out > b.muscle + 0.004 * k)
            i = np.flatnonzero(can)
            i = i[np.argsort(b.gland(x[i]))]
            some = np.searchsorted(np.cumsum(self.volume[i]), GLAND_PART * self.volume[on].sum())
            kind[i[:some]] = GLAND
        wall = belly & (away > fat + 0.003 * k) & (away < fat + 0.013 * k)  # of the belly: three flat muscles, about a centimetre
        wall |= caged & (out > 0) & (out < 0.008 * k)  # and what lies on the ribs
        self.fatten(kind, np.where(wall, 1.0, away), meat, seg)
        self.even(kind)
        self.kind = kind
        known = ~np.isin(np.char.partition(name, "_")[:, 0], ["head", "hand", "foot"]) | (meat < 1.3)  # muscles of face, hands and feet are not in the table
        self.balance((kind == MUSCLE) & known, near_by, which)
        fibre = way[np.arange(len(x)), which]
        self.muscle = np.where((kind == MUSCLE) & known, which, 255)
        self.fibre = np.where((self.muscle < 255)[:, None], fibre, 0)
        held = np.zeros(len(self.points), bool)
        held[self.blocks[kind == BONE]] = held[self.blocks[kind == RIB]] = True
        held[self.skin] = False
        self.held = held
        # how far each corner goes along with the skin above it, for a picture of the blocks while the flesh moves
        from scipy.sparse.linalg import splu

        rim = np.zeros(len(self.points), bool)
        rim[self.skin] = True
        inside = np.zeros(len(self.points), bool)
        inside[self.blocks[shell | (caged & (out < 0))]] = True
        still = (held | inside) & ~rim
        free = ~(rim | still)
        u = rim.astype(float)
        A = self.L[free]
        u[free] = np.clip(splu(A[:, free].tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)).solve(-(A[:, rim] @ np.ones(rim.sum()))), 0, 1)
        self.follows = u

    def fatten(self, kind, away, meat, seg):
        """Muscles would fill all the room between fat and bone, twice what they measure. So the room that is left over goes to fat, where it is in people:
        near the skin first, and between the muscles"""
        group = np.array([0, 1, 2, 3, -1] + [-1 if r[:4] in ("hand", "foot") else i for i, r in enumerate(SEGMENTS) if i > 4])
        m, c = self.muscles, self.character
        P, _, _ = m.ways(np.broadcast_to(np.eye(3), (len(c.parent), 3, 3)), c.joints)
        tree, want = cKDTree(self.middle), np.zeros(len(SEGMENTS))
        for i in range(m.n):
            p = P[m.start[i] : m.end[i]]
            at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            u = (np.arange(20) + 0.5) / 20
            spots = at[-1] * (m.meat[i, 0] + u * (m.meat[i, 1] - m.meat[i, 0]))
            g = group[seg[tree.query(np.stack([np.interp(spots, at, p[:, k]) for k in range(3)], 1))[1]]]
            np.add.at(want, np.maximum(g, 0), MEAT * m.volume[i] * 1.5 * (1 - (2 * u - 1) ** 2) / 20)
        for g in np.unique(group[group >= 0]):
            on = np.flatnonzero((group[seg] == g) & (kind == MUSCLE))
            all_of_it = self.volume[on].sum()
            on = on[away[on] < 0.035]
            on = on[np.argsort(away[on] / 0.010 - 0.8 * np.minimum(meat[on], 2.0))]
            much = np.cumsum(self.volume[on])
            kind[on[: np.searchsorted(much, max(all_of_it - want[g], 0))]] = FAT

    def even(self, kind):
        """a single block between others that are all of one stuff becomes that"""
        near = self.beside()
        for _ in range(3):
            k = np.where(near >= 0, kind[near], -1)
            for q in (MUSCLE, FAT, GLAND, ORGANS):
                on = ((k == q).sum(1) >= 3) & np.isin(kind, (MUSCLE, FAT, GLAND, ORGANS)) & ~self.wall & (kind != q)
                kind[on & ~((q == GLAND) & ~self.breast)] = q

    def beside(self):
        """the four blocks that share a face with each (-1: none). Face i is the one without corner i"""
        T, m = self.blocks, len(self.blocks)
        f = np.sort(np.concatenate([np.delete(T, i, 1) for i in range(4)]), 1)
        order = np.lexsort(f.T)
        same = (f[order[1:]] == f[order[:-1]]).all(1)
        near = np.full(4 * m, -1)
        a, b = order[:-1][same], order[1:][same]
        near[a], near[b] = b % m, a % m
        return near.reshape(4, m).T

    def meat(self, x):
        """the muscle every place belongs to: that whose spindle it is nearest to, measured by how thick that is there -> how near (below 1: inside), which, fibres"""
        m, c = self.muscles, self.character
        P, _, line = m.ways(np.broadcast_to(np.eye(3), (len(c.parent), 3, 3)), c.joints)
        near, way = np.full((len(x), m.n), 1e9, np.float32), np.zeros((len(x), m.n, 3), np.float32)
        for i in range(m.n):
            p = P[m.start[i] : m.end[i]]
            d = np.diff(p, axis=0)
            long = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
            at = np.r_[0, np.cumsum(long)]
            meat = at[-1] * (m.meat[i, 1] - m.meat[i, 0])
            thick = np.sqrt(1.5 * m.volume[i] / (np.pi * max(meat, 0.02)))
            mid = 0.5 * (m.meat[i, 0] + m.meat[i, 1]) * at[-1]
            for k in range(len(d)):
                t = np.clip((x - p[k]) @ d[k] / long[k] ** 2, 0, 1)
                far = np.linalg.norm(x - p[k] - t[:, None] * d[k], axis=1)
                r = thick * np.sqrt(np.maximum(1 - ((at[k] + t * long[k] - mid) / (0.5 * meat)) ** 2, 0.06))
                on = far / r < near[:, i]
                near[on, i], way[on, i] = (far / r)[on], d[k] / long[k]
        return near, way

    def balance(self, on, near, which):
        """a muscle that got more than its part gives to its neighbours, until all have about what they measure"""
        on = np.flatnonzero(on)
        m, v = self.muscles, self.volume[on]
        d, w = np.log(near[on] + 0.05), np.zeros(m.n)
        want = m.volume * v.sum() / m.volume.sum()
        for k in range(60):
            q = (d + w).argmin(1)
            got = np.bincount(q, v, minlength=m.n)
            w = np.clip(w + 0.15 * np.log((got + 2e-6) / (want + 2e-6)), -1.0, 1.0)
        which[on] = q

    # ---- what holds the breasts ----
    def fasten(self):
        """Ligaments. Inside a breast, Cooper's: from the fascia of the chest muscle to the skin, between the lobes. Round its foot a ring: below to the sixth
        rib (the fold), inwards to the breastbone, outwards to the side, upwards towards the collar bone"""
        self.cables, self.cable_area, self.cable_kind = np.zeros((0, 2), int), np.zeros(0), np.zeros(0, int)
        b, s = self.breasts, self.shape
        if not b.there:
            return
        x = self.points
        soft = np.zeros(len(x), bool)
        soft[self.blocks[self.breast]] = True
        wall = np.zeros(len(x), bool)
        wall[self.blocks[(self.kind == MUSCLE) & ~self.wall]] = True
        root = np.flatnonzero(soft & wall & (np.abs(s.under_ribs(x) - b.muscle) < 0.012))
        fine = cKDTree(x)
        lines, area, kinds = [], [], []

        def line(a, z, size, kind):
            """from corner to corner, near a straight line"""
            many = max(1, round(np.linalg.norm(x[z] - x[a]) / 0.013))
            t = np.linspace(0, 1, many + 1)[1:-1, None]
            i = np.r_[a, fine.query(x[a] + t * (x[z] - x[a]))[1].astype(int), z]
            i = i[np.r_[True, np.diff(i) != 0]]
            for p, q in zip(i, i[1:]):
                lines.append((p, q)), area.append(size), kinds.append(kind)

        # the skin side: corners under the layer of fat, spread evenly
        ends = self.under[soft[self.under] & (s.under_ribs(x[self.under]) > b.muscle + 0.02 * s.scale)]
        take, free = [], np.ones(len(ends), bool)
        near = cKDTree(x[ends]).query_ball_point(x[ends], 0.021)
        for i in range(len(ends)):
            if free[i]:
                take.append(ends[i])
                free[near[i]] = False
        t, r, a = b.about(x[take])
        base, ways = cKDTree(x[root]), []
        for i, z in enumerate(take):
            k = int(x[z, 0] < 0)
            ex, ey, ez = b.axes(k)
            to = min(r[i], 0.80 * b.reach(a[i : i + 1])[0])  # spread over the foot like the skin above
            foot = b.roots[k] + to * 0.92 * (np.cos(a[i]) * (1 - 2 * k) * ex + np.sin(a[i]) * ey)
            foot = s.under_ribs(foot[None], place=True)[1][0]
            line(root[base.query(foot)[1]], z, 2.0e-6, 0)
        # the ring
        hard = np.zeros(len(x), bool)
        hard[self.blocks[self.kind == RIB]] = hard[self.blocks[self.kind == BONE]] = True
        hard = np.flatnonzero(hard & (np.abs(s.under_ribs(x)) < 0.02))
        bones, rim = cKDTree(x[hard]), np.flatnonzero(soft)
        tree = cKDTree(x[rim])
        for k in range(2):
            ex, ey, ez = b.axes(k)
            for q in np.arange(0, 2 * np.pi, np.pi / 15):
                w = np.cos(q) * (1 - 2 * k) * ex + np.sin(q) * ey
                p = b.roots[k] + 0.97 * b.reach(np.array([q]))[0] * w
                p, _ = s.under_ribs(p[None], place=True)[1][0], None
                n = unit(p - [0, p[1], 0])
                a = rim[tree.query(p + 0.016 * n)[1]]
                z = hard[bones.query(p + 0.012 * w)[1]]
                if a != z:
                    line(z, a, 4.0e-6, 1)
        self.cables, first = np.unique(np.sort(np.array(lines), 1), axis=0, return_index=True)
        self.cable_area, self.cable_kind = np.array(area)[first], np.array(kinds)[first]

    # ---- for the simulation ----
    def stuff(self):
        """of every block: kg/m3 and Pa (shear, at rest; bone: 1e6, as it does not give way anyway)"""
        dense, shear = np.zeros((2, len(self.kind)))
        for i, k in enumerate(KINDS):
            dense[self.kind == i], shear[self.kind == i] = STUFF[k]["dense"], STUFF[k]["shear"] or 1e6
        on = self.breast & (self.kind == FAT)
        dense[on], shear[on] = STUFF["breast_fat"]["dense"], STUFF["breast_fat"]["shear"]
        return dense, shear


    def forces(self, on=None):
        """how blocks answer to small movements: a thin matrix (3 n x 3 n), N/m, with skin and ligaments. on: only these blocks"""
        T, x = self.blocks, self.points
        on = np.arange(len(T)) if on is None else np.flatnonzero(on)
        T, v = T[on], self.volume[on]
        shear = self.stuff()[1][on]
        squeeze = shear * 2 * NU / (1 - 2 * NU)
        D = np.stack([x[T[:, k]] - x[T[:, 0]] for k in (1, 2, 3)], 2)
        inv = np.linalg.inv(D)
        g = np.concatenate((-inv.sum(1, keepdims=True), inv), 1)
        K = np.einsum("n,nij,ab->niajb", v * shear, np.einsum("nia,nja->nij", g, g), np.eye(3))
        K += np.einsum("n,nib,nja->niajb", v * shear, g, g) + np.einsum("n,nia,njb->niajb", v * squeeze, g, g)
        at = (T[:, :, None] * 3 + np.arange(3)).reshape(len(T), 12)
        n = 3 * len(x)
        A = sp.csr_matrix((K.ravel(), (np.repeat(at, 12, 1).ravel(), np.tile(at, (1, 12)).ravel())), (n, n))
        # skin: its edges as springs; ligaments
        f, q = self.skin, STUFF["skin"]
        e = np.unique(np.sort(np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])), 1), axis=0)
        long = lambda e: np.linalg.norm(x[e[:, 1]] - x[e[:, 0]], axis=1)
        both = np.concatenate((e, self.cables))
        firm = np.r_[np.full(len(e), np.sqrt(3) / 2 * q["young"] * q["thick"]), STUFF["ligament"]["young"] * self.cable_area / np.maximum(long(self.cables), 1e-4)]
        d = (x[both[:, 1]] - x[both[:, 0]]) / np.maximum(long(both), 1e-9)[:, None]
        k = firm[:, None, None] * d[:, :, None] * d[:, None, :]
        k = np.block([[k, -k], [-k, k]])
        at = (both[:, :, None] * 3 + np.arange(3)).reshape(len(both), 6)
        return A + sp.csr_matrix((k.ravel(), (np.repeat(at, 6, 1).ravel(), np.tile(at, (1, 6)).ravel())), (n, n))

    # ---- files ----
    def save(self, path):
        """all of it, as numpy has it (.npz), or blocks for other programs (.msh, Gmsh 2.2; `physical` is 1 + kind, 7 for fat of a breast)"""
        keep = "points file_points blocks kind breast muscle fibre skin cables cable_area cable_kind bones weights three by follows held".split()
        if str(path).endswith(".npz"):
            dense, shear = self.stuff()
            return np.savez_compressed(path, **{k: getattr(self, k) for k in keep}, dense=dense, shear=shear, kinds=KINDS, muscles=self.muscles.names)
        kind = 1 + np.where(self.breast & (self.kind == FAT), len(KINDS), self.kind)
        with open(path, "w") as f:
            f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n%d\n" % (len(KINDS) + 1))
            f.writelines(f'3 {i + 1} "{k}"\n' for i, k in enumerate([*KINDS, "breast_fat"]))
            f.write(f"$EndPhysicalNames\n$Nodes\n{len(self.points)}\n")
            np.savetxt(f, np.c_[np.arange(1, len(self.points) + 1), self.points], "%d %.7f %.7f %.7f")
            f.write(f"$EndNodes\n$Elements\n{len(self.blocks)}\n")
            i = np.arange(1, len(self.blocks) + 1)
            np.savetxt(f, np.c_[i, 0 * i + 4, 0 * i + 2, kind, kind, self.blocks + 1], "%d")
            f.write("$EndElements\n")

    def pack(self):
        """what a page needs to show them (js/tissue.js reads it): bytes. Corners in the pose of the file; the three points are those of the .glb"""
        from .tissue import pack

        x, s = self.file_points, self.shape
        # neighbours in the body become neighbours in the file: that packs to half
        order = morton(x)
        new = np.empty(len(x), int)
        new[order] = np.arange(len(x))
        T = new[self.blocks]
        row = np.argsort(T.min(1), kind="stable")
        T = T[row]
        turn = T.argmin(1)  # the smallest corner first, by swaps that keep what is right and left
        T = np.take_along_axis(T, np.array([[0, 1, 2, 3], [1, 2, 0, 3], [2, 0, 1, 3], [3, 0, 2, 1]])[turn], 1)
        steps = np.c_[np.diff(T[:, 0], prepend=0), T[:, 1:] - T[:, :1]]
        by = np.round(255 * self.by[order]).astype(np.uint8)
        a = dict(at=x[order], bones=self.bones[order].astype(np.uint8), weights=np.round(255 * self.weights[order]).astype(np.uint8))
        a |= dict(three=s.first[self.three[order]].astype(np.int32).T, by=by, follows=np.round(255 * self.follows[order]).astype(np.uint8))
        a |= dict(blocks=steps.T.astype(np.int32), kind=self.kind[row].astype(np.uint8), breast=self.breast[row].astype(np.uint8), muscle=self.muscle[row].astype(np.uint8))
        a |= dict(cables=new[self.cables].astype(np.int32), cable_kind=self.cable_kind.astype(np.uint8))
        about = dict(kinds=KINDS, bones=self.character.names, litres=[round(1000 * float(self.volume[self.kind == i].sum()), 2) for i in range(len(KINDS))], points=len(s.one))
        return pack(a, solid=1, **about)


def load(path):
    """a file of `pack` -> (what it says about itself, {name: numbers}); blocks with the numbers of their corners"""
    import gzip
    import json
    from pathlib import Path

    data = gzip.decompress(Path(path).read_bytes())
    end = data.index(b"\n") + 1
    about, out = json.loads(data[:end]), {}
    for name, (kind, at, shape, *_) in about.pop("arrays").items():
        kind = {"f": "<f4", "i": "<i4", "b": "u1"}[kind]
        out[name] = np.frombuffer(data, kind, int(np.prod(shape)), end + at).reshape(shape)
    first, *rest = out["blocks"].astype(int)
    first = np.cumsum(first)
    out["blocks"] = np.stack((first, *(first + r for r in rest)), 1)
    out["three"] = out["three"].T
    return about, out


def morton(x):
    """an order in which neighbours stay close"""
    q = ((x - x.min(0)) / np.ptp(x, axis=0).max() * 1023).astype(np.int64)
    key = np.zeros(len(x), np.int64)
    for b in range(10):
        for k in range(3):
            key |= ((q[:, k] >> b) & 1) << (3 * b + k)
    return np.argsort(key, kind="stable")


def vertex_normals(v, f):
    out = np.zeros_like(v)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(out, f[:, k], n)
    return unit(out)


def round_(f, n):
    """the mean of the neighbours"""
    i, j = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])).T
    a = sp.csr_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), (n, n))
    a.data[:] = 1
    return sp.diags(1 / np.maximum(np.asarray(a.sum(1)).ravel(), 1)) @ a


def through(v, f, n):
    """how thick the body is under every point: how far straight inwards the other side is"""
    import trimesh

    m = trimesh.Trimesh(v, f, process=False)
    far = np.full(len(v), 1.0)
    hit, ray, _ = m.ray.intersects_location(v - 1e-4 * n, -n, multiple_hits=False)
    far[ray] = np.linalg.norm(hit - v[ray], axis=1)
    return far
