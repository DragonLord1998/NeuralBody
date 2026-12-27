"""The slow, exact way: flesh as small blocks of rubbery material (tetrahedra) between skin and bone, solved implicitly.

Every node of three layers (skin, below the fat, in the middle of the muscle) moves freely, the fourth layer is fixed to the bone. The
material is nearly incompressible (neo-Hookean), the skin above is a thin net that gets stiffer the more it is stretched. One step is
1/120 second, second order in time (BDF2), and is repeated until the forces fit. What the skin does is written down 60 times a second.

    python train/simulate.py clips/       makes the training clips, one file each; those that exist are kept
"""

import argparse
import functools
import sys
import time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.interpolate import CubicSpline
from scipy.sparse.linalg import splu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nce  # noqa: E402
from nce.motion import matrices, spread  # noqa: E402
from neuralbody import example, movements  # noqa: E402
from neuralbody.layer import FAT_FIRM, USUAL, Layer, square, unit  # noqa: E402
from neuralbody.variant import vary  # noqa: E402

H, G, HEAVY = 1 / 120, 9.81, 1000.0  # step, gravity, kg/m3
NU = 0.46  # nearly incompressible; closer to 0.5 these simple blocks would lock
LOSS = 0.0105  # seconds: how much of its movement flesh swallows; about a sixth of critical damping at 5 swings a second
SKIN = 60e3 * 1.5e-3  # N/m: how firm the skin is at first; it is three times as firm when stretched by a fifth


def factor(A):
    """a solver for a matrix that stays the same"""
    return splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)).solve


def triangles(shape, layer):
    """a net between the points of the layer: where the areas nearest to three of them meet"""
    from scipy.spatial import cKDTree

    f = shape.faces
    tree = cKDTree(layer.points)
    d, _ = tree.query(shape.points[f].mean(1))
    p = shape.points[f[d < 0.05]]
    n = shape.normal[f[d < 0.05]]
    for _ in range(12):  # small enough to see where the areas meet
        long = np.linalg.norm(p - np.roll(p, -1, 1), axis=2)
        big = long.max(1) > 0.0035
        if not big.any():
            break
        q, m, k = p[big], n[big], long[big].argmax(1)
        r = np.arange(len(q))
        a, b, c = (q[r, (k + i) % 3] for i in range(3))
        na, nb, nc = (m[r, (k + i) % 3] for i in range(3))
        h, nh = (a + b) / 2, (na + nb) / 2
        p = np.concatenate((p[~big], np.stack((a, h, c), 1), np.stack((h, b, c), 1)))
        n = np.concatenate((n[~big], np.stack((na, nh, nc), 1), np.stack((nh, nb, nc), 1)))
    tree = cKDTree(np.c_[layer.points, 0.02 * layer.normal])
    d, i = tree.query(np.c_[p.reshape(-1, 3), 0.02 * unit(n.reshape(-1, 3))])
    i, d = i.reshape(-1, 3), d.reshape(-1, 3)
    three = (i[:, 0] != i[:, 1]) & (i[:, 1] != i[:, 2]) & (i[:, 2] != i[:, 0]) & (d.max(1) < 0.02)
    t = np.unique(np.sort(i[three], 1), axis=0)
    a, b, c = (layer.points[t[:, k]] for k in range(3))
    turned = (np.cross(b - a, c - a) * layer.normal[t].sum(1)).sum(1) < 0
    t[turned] = t[turned][:, [0, 2, 1]]
    return t


class Flesh:
    """hold: how firm each point is against what it was modelled with (1: hangs as in the file); softer flesh sags"""

    def __init__(self, character, layer, firmer=1.0):
        self.c, self.l = character, layer
        n = self.n = len(layer.points)
        t = self.net = triangles(layer.shape, layer)
        firmer = np.broadcast_to(np.asarray(firmer, float), (n,)) / layer.softer
        self.firmer = firmer
        depth, fat = layer.depth, layer.fat
        half = fat + 0.45 * (depth - fat)
        made = np.einsum("nba,nb->na", layer.made, layer.inward)  # inward, in the file
        made = unit(made)
        X = np.concatenate([layer.file_points + made * d[:, None] for d in (0 * depth, fat, half, depth)])
        self.X = X
        tets = []
        for k in range(3):  # each prism between two layers makes three tetrahedra; sorted corners, so neighbours agree
            s = np.sort(t, 1)
            a, b = s + k * n, s + (k + 1) * n
            tets += [np.c_[a, b[:, 2]], np.c_[a[:, 0], a[:, 1], b[:, 1], b[:, 2]], np.c_[a[:, 0], b]]
        T = np.concatenate(tets)
        kind = np.repeat([0, 1, 1], 3 * len(t))  # fat above, muscle below
        D = np.stack([X[T[:, k]] - X[T[:, 0]] for k in (1, 2, 3)], 2)
        det = np.linalg.det(D)
        T[det < 0] = T[det < 0][:, [0, 2, 1, 3]]
        good = np.abs(det) > 0.01 * np.median(np.abs(det))  # slivers only make the sums stiff
        T, kind = T[good], kind[good]
        D = np.stack([X[T[:, k]] - X[T[:, 0]] for k in (1, 2, 3)], 2)
        self.volume = np.linalg.det(D) / 6
        inv = np.linalg.inv(D)  # rows: how the three edges measure the place
        grad = np.concatenate((-inv.sum(1, keepdims=True), inv), 1)  # of the four corners
        firm = np.where(kind[:, None] == 0, FAT_FIRM, layer.firm[T % n]).mean(1) * firmer[T % n].mean(1)
        self.mu, self.la = firm, firm * 2 * NU / (1 - 2 * NU)
        self.free = 3 * n
        m = np.zeros(len(X))
        np.add.at(m, T, (HEAVY * self.volume / 4)[:, None])
        a, b, c = (X[t[:, k]] for k in range(3))
        np.add.at(m, t, (0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1) * 1100 * 1.5e-3 / 3)[:, None])  # the skin itself
        border = np.tile(layer.soft < 0.06, 3)  # the border of a region stays with the bone
        self.tie = 1e5 * border * m[: self.free].mean()
        self.m = np.maximum(m[: self.free], 1e-7)
        q, k = len(T), np.arange(len(T))
        rows = (3 * k[:, None, None] + np.arange(3)[None, None]).repeat(4, 1)
        cols = np.broadcast_to(T[:, :, None], (q, 4, 3))
        on = cols < self.free
        self.B = sp.csr_matrix((grad[on], (rows[on], cols[on])), (3 * q, self.free))
        self.Bt = self.B.T.tocsr()
        # skin
        e = np.unique(np.sort(np.concatenate((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]])), 1), axis=0)
        self.e = e
        self.ed = X[e[:, 1]] - X[e[:, 0]]
        self.el = np.linalg.norm(self.ed, axis=1)
        self.ek = np.sqrt(3) / 2 * SKIN * (0.5 + 0.5 * firmer[e].mean(1)) * np.ones(len(e))
        one, many = np.ones(len(e)), len(e)
        self.E = sp.csr_matrix((np.r_[-one, one], (np.tile(np.arange(many), 2), np.r_[e[:, 0], e[:, 1]])), (many, self.free))
        self.Et = self.E.T.tocsr()
        self.stiff = self.stiffness(T, grad)
        w = 9 / (4 * H * H)
        A = self.stiff * (1 + 1.5 * LOSS / H) + sp.diags(np.repeat(self.m * w, 3))
        self.solve = factor(A)
        self.hold = firmer.copy()
        self.bones = np.tile(layer.bones, (3, 1))
        self.weights = np.tile(layer.weights, (3, 1))
        self.x = X[: self.free]
        self.u = np.zeros((self.free, 3))

    def stiffness(self, T, grad):
        """how the forces answer to small movements, all 3 x 3 pieces of it"""
        g, v = grad, self.volume
        dot = np.einsum("nia,nja->nij", g, g)
        K = np.einsum("n,nij,ab->niajb", v * self.mu, dot, np.eye(3))
        K += np.einsum("n,nib,nja->niajb", v * self.mu, g, g) + np.einsum("n,nia,njb->niajb", v * self.la, g, g)
        idx = (T[:, :, None] * 3 + np.arange(3)).reshape(len(T), 12)
        i, j = np.repeat(idx, 12, 1).ravel(), np.tile(idx, (1, 12)).ravel()
        n3 = 3 * self.free
        on = (i < n3) & (j < n3)
        K = sp.csr_matrix((K.ravel()[on], (i[on], j[on])), (n3, n3))
        d = self.ed / self.el[:, None]
        k = self.ek[:, None, None] * d[:, :, None] * d[:, None, :]
        rows, cols, vals = [], [], []
        for a in range(2):
            for b in range(2):
                r = (3 * self.e[:, a, None, None] + np.arange(3)[:, None]).repeat(3, 2)
                c = (3 * self.e[:, b, None, None] + np.arange(3)[None, :]).repeat(3, 1)
                rows.append(r.ravel()), cols.append(c.ravel()), vals.append((k if a == b else -k).ravel())
        K = K + sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (n3, n3))
        return (K + sp.diags(np.repeat(self.tie, 3))).tocsr()

    def force(self, u):
        """what the flesh pulls with when it is displaced by u"""
        F = (self.B @ u).reshape(-1, 3, 3).transpose(0, 2, 1) + np.eye(3)  # F[a, b] = d x_a / d X_b
        a, b, c = F[:, :, 0], F[:, :, 1], F[:, :, 2]
        C = np.stack((np.cross(b, c), np.cross(c, a), np.cross(a, b)), 2)
        J = np.maximum((a * C[:, :, 0]).sum(1), 0.25)
        P = self.mu[:, None, None] * F + (self.la * (J - 1) - self.mu / J)[:, None, None] * C
        f = self.Bt @ (P * self.volume[:, None, None]).transpose(0, 2, 1).reshape(-1, 3)
        d = self.ed + self.E @ u
        long = np.linalg.norm(d, axis=1)
        s = long / self.el - 1
        pull = self.ek * self.el * s * (1 + 2 * (s / 0.2) ** 2) / long
        return f + self.Et @ (d * pull[:, None]) + self.tie[:, None] * u

    def place(self, turns, places):
        """where the nodes would be on stiff flesh, and how each is turned (from the file into the room)"""
        c = self.c
        R = turns @ c.made
        move = places - np.einsum("jab,jb->ja", R, c.file_joints)
        M = np.einsum("nk,nkab->nab", self.weights, R[self.bones])
        x = np.einsum("nab,nb->na", M, self.x) + np.einsum("nk,nka->na", self.weights, move[self.bones])
        return x, square(M)

    def rest(self, turns, places, many=60):
        """hang still in this pose"""
        X, R = self.place(turns, places)
        self.u[:] = 0
        load = self.load(R)
        if np.abs(load).max() > 1e-9:
            solve = factor(self.stiff + sp.diags(np.repeat(self.m * 40.0, 3)))
            for part in (0.3, 0.6, 1.0):  # soft flesh takes its weight little by little
                self.u, left = self.fit(lambda u: part * load - self.force(u), self.u, solve, many, 2e-3)
            if not left < 0.05:
                raise ArithmeticError(f"the flesh does not come to rest, forces are off by {left:.2f} of its weight")
        self.begin(X, R)

    def fit(self, off, u, solve, rounds, good, r=None):
        """moves the nodes until the forces fit; off(u): what is still too much -> places, and how badly it fits (part of the weight)"""
        size = np.linalg.norm(self.m) * G
        r = off(u) if r is None else r
        left, old = np.linalg.norm(r) / size, []
        for k in range(rounds):
            if left < good:
                break
            # the matrix is that of flesh at rest; the last few steps teach it how stretched flesh answers (L-BFGS)
            q, keep = r.ravel().copy(), []
            for ds, dy, rho in reversed(old):
                keep.append(rho * (ds @ q))
                q -= keep[-1] * dy
            way = solve(q)
            for (ds, dy, rho), al in zip(old, reversed(keep)):
                way += (al - rho * (dy @ way)) * ds
            way = way.reshape(-1, 3)
            part = min(1.0, 0.012 / max(np.sqrt((way**2).sum(1).max()), 1e-9))  # no node moves more than 12 mm at once
            for _ in range(5):
                r2 = off(u + part * way)
                now = np.linalg.norm(r2) / size
                if now < 1.5 * left:  # a little worse for once is allowed, that finds the way out of a corner
                    break
                part *= 0.4
            ds, dy = (part * way).ravel(), (r - r2).ravel()
            if ds @ dy > 1e-12 * (dy @ dy) ** 0.5 * (ds @ ds) ** 0.5:
                old = (old + [(ds, dy, 1 / (ds @ dy))])[-6:]
            else:
                old = []
            u, r, left = u + part * way, r2, now
        return u, left

    def begin(self, X, R):
        x = X + np.einsum("nab,nb->na", R, self.u)
        self.was, self.speed = [x, x], [np.zeros_like(x)] * 2
        self.before = [self.u.copy(), self.u.copy()]

    def load(self, R):
        g = -G * R[:, 1, :] * self.m[:, None]  # gravity as each place feels it
        g[:, 1] += G * self.m * np.tile(self.hold, 3)  # what it already bears in the file
        return g

    def step(self, turns, places, rounds=20, good=2e-3):
        """one step of H seconds -> how badly the forces still fit (part of the weight)"""
        X, R = self.place(turns, places)
        (x1, x0), (v1, v0), (u1, u0) = self.was, self.speed, self.before
        known = 9 / (4 * H * H) * X + (3 * x0 - 12 * x1) / (4 * H * H) + (v0 - 4 * v1) / (2 * H)
        push = self.load(R) - self.m[:, None] * np.einsum("nba,nb->na", R, known)
        w = self.m[:, None] * 9 / (4 * H * H)
        drag = self.stiff @ ((u0 - 4 * u1) * LOSS / (2 * H)).ravel()
        off = lambda u: push - w * u - self.force(u) - (drag + self.stiff @ (u * 1.5 * LOSS / H).ravel()).reshape(-1, 3)
        u, r = min(((q, off(q)) for q in (2 * u1 - u0, u1)), key=lambda q: np.linalg.norm(q[1]))
        u, left = self.fit(off, u, self.solve, rounds, good, r)
        if not left < 0.5:
            raise ArithmeticError(f"the flesh came apart, forces are off by {left:.2f} of its weight")
        x = X + np.einsum("nab,nb->na", R, u)
        v = (3 * x - 4 * x1 + x0) / (2 * H)
        self.was, self.speed, self.before, self.u = [x, x1], [v, v1], [u, u1], u
        return left


def play(character, motion, flesh, every=2):
    """the whole movement -> bones and skin displacements 60 times a second"""
    n = int(motion.seconds / H)
    flesh.rest(*pose(character, motion, 0))
    B, U, worst = [], [], 0
    for k in range(1, n + 1):
        R, at = pose(character, motion, k * H)
        worst = max(worst, flesh.step(R, at))
        if k % every == 0:
            B.append(character.matrices(R, at))
            U.append(flesh.u[: flesh.n].copy())
    return np.array(B, np.float32), np.array(U, np.float32), worst


class Smooth:
    """a movement with round curves between its pictures. Straight lines between them would hit the flesh 60 times a second"""

    def __init__(self, motion, still=None):
        """still: (from, to) in seconds: the movement stops there within a quarter of a second, waits, and goes on"""
        self.clock = lambda t: t
        if still:
            grid = np.arange(0, motion.seconds + 1, 1e-3)
            go = 1 - np.clip((grid - still[0]) / 0.25, 0, 1) + np.clip((grid - still[1]) / 0.25, 0, 1)
            run = np.cumsum(go * go * (3 - 2 * go)) * 1e-3
            self.clock = lambda t: float(np.interp(t, grid, run))
        t, q = np.arange(len(motion.hips)) / motion.fps, np.array(motion.turns, float)
        for k in range(1, len(q)):  # q and -q are the same turn: take the nearer one
            q[k] *= np.where((q[k] * q[k - 1]).sum(-1, keepdims=True) < 0, -1, 1)
        self.q, self.h, self.bones, self.seconds, self.end = CubicSpline(t, q), CubicSpline(t, motion.hips), motion.bones, motion.seconds, t[-1]

    def on(self, c, t):
        t = min(max(self.clock(t), 0.0), self.end)
        q = self.q(t)
        return spread(c, dict(zip(self.bones, matrices(q / np.linalg.norm(q, axis=-1, keepdims=True))))), self.h(t) * c.tall


def pose(c, motion, t, mirror=False):
    """mirror: the right side does what the left side does in the movement, and the other way round"""
    R, h = motion.on(c, t)
    if mirror:
        x, other = np.array([-1.0, 1, 1]), np.arange(len(R))
        for k, j in c.roles.items():
            other[j] = c.roles.get(k[:-2] + {"_l": "_r", "_r": "_l"}.get(k[-2:], k[-2:]), j)
        R, h = (x[:, None] * R * x)[other], h * x
    return R, c.places(R, h)


# ---- the clips ----
BODIES = dict(sam=(1.0, 1.0), heavy=(1.09, 1.25), small=(0.94, 1.08))  # height and girth against Sam; and Alex, a body of another build
# name: body, movement, its settings, seconds; the tests are never seen in training
CLIPS = dict(
    jumps=("sam", "jumps", {}, 3.5), mixed_0=("heavy", "shaken", dict(seed=0), 4.0), run=("sam", "run", {}, 3.5), squats=("heavy", "squats", dict(pace=0.7), 3.0),
    mixed_1=("sam", "shaken", dict(seed=1, strong=1.3), 4.0), jumps_heavy=("heavy", "jumps", dict(pace=1.9, height=0.06), 3.5),
    twists=("sam", "twists", dict(pace=0.9), 3.0), walk=("heavy", "walk", {}, 3.5), mixed_2=("sam", "shaken", dict(seed=2, strong=1.6), 4.0),
    curls=("sam", "curls", dict(pace=0.8), 2.5), mixed_3=("heavy", "shaken", dict(seed=3), 4.0), bends=("heavy", "bends", dict(pace=0.6), 3.0),
    test_jacks=("sam", "jacks", {}, 3.5), test_run=("heavy", "run", dict(pace=1.15), 3.5),
    alex_test_jacks=("alex", "jacks", {}, 3.5), alex_test_run=("alex", "run", dict(pace=1.15), 3.5),
    alex_jumps=("alex", "jumps", {}, 3.5), alex_mixed_0=("alex", "shaken", dict(seed=10), 4.0), alex_run=("alex", "run", dict(pace=0.95), 3.5),
    alex_stop=("alex", "jumps", dict(pace=1.7, still=(1.35, 2.7)), 3.0), alex_mixed_1=("alex", "shaken", dict(seed=11), 4.0),
    alex_walk=("alex", "walk", {}, 3.5), alex_twists=("alex", "twists", dict(pace=0.8), 3.0), alex_squats=("alex", "squats", dict(pace=0.8), 3.0),
    alex_mixed_2=("alex", "shaken", dict(seed=12, strong=1.2, still=(1.5, 2.6)), 3.6),
    test_mixed=("small", "shaken", dict(seed=100), 4.0), stop_1=("heavy", "jumps", dict(pace=1.7, still=(1.35, 2.7)), 3.0),
)  # fmt: skip
TABLE = (
    "jumps",
    "mixed_0",
    "run",
    "squats",
    "mixed_1",
    "jumps_heavy",
    "twists",
    "walk",
    "mixed_2",
    "curls",
    "mixed_3",
    "bends",
    "test_jacks",
    "test_run",
)


@functools.lru_cache
def body(name):
    if name == "alex":
        return nce.load(example.alex())
    sam = nce.load(example.sam())
    return sam if name == "sam" else vary(sam, *BODIES[name])


def scene(name):
    """the character, its layer, its movement and how firm it is, always the same for one name"""
    who, move, settings, seconds = CLIPS[name]
    c = body(who)
    layer = Layer(c, half=True, shallow=name in TABLE)  # some with a chest as firm as the table says, so that both kinds are learned
    settings = dict(settings)
    still = settings.pop("still", None)
    return c, layer, Smooth(movements.ALL[move](c, seconds, **settings), still), firmness(name, layer)


def firmness(name, layer):
    """some parts firmer (tensed), some softer than usual"""
    dice = np.random.default_rng(sum(map(ord, name)))
    firmer = np.ones(len(layer.points))
    if name not in ("test_jacks", "jumps", "alex_test_jacks", "alex_test_run", "alex_jumps", "alex_run"):
        for k in USUAL:
            firmer *= np.exp(dice.uniform(-0.5, 0.7) * layer.region[k])
    return firmer


def sample(folder, path, names=("test_jacks", "test_run", "alex_test_jacks", "alex_test_run")):
    """a few places of the clips that are only for tests, for tests/test_tissue.py. Kept as places on the skin and ways in the axes of the file, because the numbers
    of the layer's points change with the smallest change of the character"""
    out = {}
    for name in names:
        layer, clip = scene(name)[1], np.load(Path(folder) / f"{name}.npz")
        assert clip["moved"].shape[1] == len(layer.points), f"{name} was made with another version of the character: simulate it again"
        lay = layer.spread()
        places = np.flatnonzero(lay @ layer.soft > 0.3)[::16]
        moved = np.stack([(lay @ u)[places] for u in clip["moved"][::2]])
        out |= {f"{name}_places": layer.shape.file_points[places].astype(np.float32), f"{name}_moved": (1000 * moved).astype(np.float16)}
    np.savez_compressed(path, **out)


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("folder")
    a.add_argument("--minutes", type=float, default=12, help="do not begin another clip after so many minutes")
    a.add_argument("--only", nargs="*", default=list(CLIPS))
    a = a.parse_args()
    folder, start = Path(a.folder), time.time()
    folder.mkdir(parents=True, exist_ok=True)
    for name in a.only:
        if (folder / f"{name}.npz").exists():
            continue
        if time.time() - start > 60 * a.minutes:
            return print("time is up; run it again to go on")
        t = time.time()
        c, layer, motion, firmer = scene(name)
        flesh = Flesh(c, layer, firmer)
        try:
            bones, moved, left = play(c, motion, flesh)
        except ArithmeticError as e:
            print(f"{name}: left out, {e}", flush=True)
            continue
        if left > 0.03:  # shaken harder than the solver can follow: nothing to learn from
            print(f"{name}: left out, forces do not fit ({left:.2f})", flush=True)
            continue
        np.savez_compressed(folder / f"part_{name}.npz", bones=bones, moved=moved, firmer=firmer.astype(np.float32), left=left, points=layer.points)
        (folder / f"part_{name}.npz").rename(folder / f"{name}.npz")
        print(
            f"{name}: {len(layer.points)} points, {len(moved)} moments, up to {1000 * np.abs(moved).max():.0f} mm, {time.time() - t:.0f} s, forces fit to {left:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
