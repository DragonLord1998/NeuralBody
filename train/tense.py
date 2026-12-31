"""Muscles that pull, for the slow simulation.

Every muscle block pulls along its fibres, with the stress that neuralbody/muscles.py finds for its muscle: fibres that pull get short and thick by
themselves, get firm against whoever pushes them aside, and press on what lies below. The library has no such material, so train/fibres.patch adds it to
libuipc; how to build it stands there. Tendons are no blocks. So the two ends of the meat are held where the muscle's line has them: it goes round the
joints, and its tendons give as much as they do under that pull.

What is taken off: the pull that relaxed standing needs, as Alex was made with it. Fibres shorter than 0.7 of their length pull less, below 0.4 not at
all. Not in it: fibres get no quicker or slower to pull by how fast they shorten, and feathered muscles pull as if their fibres ran along the muscle."""

import ctypes
from pathlib import Path
import numpy as np

STRESS, STATIONS, EVERY = 60e4, 5, 4  # N/m2 at full pull, as in neuralbody/muscles.py; places along the meat; every how many steps they are kept
ENDS, HELD = 0.1, 600.0  # so much of the meat at each end hangs on the tendon, and how firmly at full pull


def rotation(A):
    """the nearest rotation"""
    U, _, V = np.linalg.svd(A)
    U[..., :, 2] *= np.linalg.det(U @ V)[..., None]
    return U @ V


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Lines:
    """where the meat of each muscle lies, from a neuralbody Muscles"""

    def __init__(self, character, blocks):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from neuralbody.muscles import SOON, THICK, Muscles

        self.c, self.m, self.soon = character, Muscles(character), SOON
        m, X, T, mu = self.m, blocks["points"], blocks["blocks"], blocks["muscle"]
        c = X[T].mean(1)
        import lower

        near = (c[:, 1] > lower.LOW) & (c[:, 1] < lower.HIGH) & (np.abs(c[:, 0]) < lower.WIDE) & (blocks["kind"] == 2) & (mu < m.n)
        self.use = np.array([i for i in range(m.n) if (near & (mu == i)).sum() >= 40])
        still = np.tile(np.eye(3), (len(character.parent), 1, 1)), character.joints
        for _ in range(60):
            m.step(*still, 1 / 30, rests=())
        self.usual, self.calm = m.length.copy(), np.maximum(m.pull / m.strong, m.calm)
        m.clear()
        self.centre, self.along, _ = self.stations(*still)
        self.deep, self.rounder = np.zeros((len(self.use), 3)), np.zeros(len(self.use))
        for k, i in enumerate(self.use):
            q = X[np.unique(T[mu == i])]
            t = unit(self.centre[k, -1] - self.centre[k, 0])
            q = q - q.mean(0)
            q = q - (q @ t)[:, None] * t
            e, V = np.linalg.eigh(q.T @ q)
            self.deep[k] = V[:, 1]  # the least is the way along
            name = m.names[i][:-2]
            if name in THICK:
                rest, full = THICK[name]
                self.rounder[k] = np.clip(full / rest - 1, 0, 0.35)

    def stations(self, turns, places):
        m = self.m
        P, _, _ = m.ways(turns, places)
        A, B = turns[m.bone][m.a], turns[m.bone][m.b]
        C, W, Q = [], [], []
        for i in self.use:
            s = slice(m.start[i], m.end[i])
            p = P[s]
            at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            mid, half = 0.5 * (m.meat[i, 0] + m.meat[i, 1]) * at[-1], 0.5 * m.length[i]
            spots = np.clip(np.linspace(mid - half, mid + half, STATIONS), 0, at[-1])
            C.append(np.stack([np.interp(spots, at, p[:, k]) for k in range(3)], 1))
            R = 0.5 * (A[s] + B[s])
            Q.append(np.stack([np.interp(spots, at, R[:, a, b]) for a in range(3) for b in range(3)], 1).reshape(-1, 3, 3))
        C = np.array(C)
        way = unit(np.gradient(C, axis=1))
        return C, way, rotation(np.array(Q))

    def follow(self, turns, places, dt):
        """steps x bones -> maps: steps x muscles x stations x 3 x 4, from standing to now; pull: steps x muscles, 0 to 1 beyond that of relaxed standing"""
        m = self.m
        m.clear()
        maps, pull = [], []
        for R, p in zip(turns, places):
            m.step(R, p, dt)
            firm = np.maximum(m.pull / m.strong - self.calm - 0.01, 0)[self.use]
            C, way, Q = self.stations(R, p)
            old = np.einsum("mkab,mkb->mka", Q, self.along)
            v, cos = np.cross(old, way), (old * way).sum(-1)
            K = np.zeros((*v.shape, 3))
            K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -v[..., 2], v[..., 1], v[..., 2], -v[..., 0], -v[..., 1], v[..., 0]
            Q = (np.eye(3) + K + K @ K / np.maximum(1 + cos, 0.05)[..., None, None]) @ Q
            long = (m.length / self.usual)[self.use]
            b = 1 + self.rounder * (1 - np.exp(-firm / self.soon))
            wide, eye = 1 / np.sqrt(long), np.eye(3)
            S = []
            for k in range(len(self.use)):
                t = self.along[k]
                d = unit(self.deep[k] - (t @ self.deep[k])[:, None] * t)
                o = np.cross(t, d)
                tt, dd, oo = (np.einsum("ka,kb->kab", q, q) for q in (t, d, o))
                S.append(long[k] * tt + wide[k] * (b[k] * dd + oo / b[k]))
            A = Q @ np.array(S)
            maps.append(np.concatenate((A, (C - np.einsum("mkab,mkb->mka", A, self.centre))[..., None]), 3))
            pull.append(firm)
        return np.array(maps, np.float32), np.array(pull, np.float32)


class Pulling:
    """for the simulation: corners of muscles, where they shall be at a time and how firmly"""

    def __init__(self, s, d, name, dt):
        from scipy.interpolate import CubicSpline

        use, centre = d["tense_use"], d["tense_centre"]
        T, X, n = s["T"], s["X"], len(s["X"])
        a = X[T]
        v = np.abs(np.einsum("na,na->n", np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), a[:, 3] - a[:, 0]))
        share = np.array([np.bincount(T[s["muscle"] == i].ravel(), np.repeat(v[s["muscle"] == i], 4), n) for i in use])
        whole = np.bincount(T.ravel(), np.repeat(v, 4), n)
        self.of = share.argmax(0)
        self.part = share[self.of, np.arange(n)] / whole
        self.on = np.flatnonzero((self.part > 0.05) & ~s["held"])
        self.of, self.part = self.of[self.on], self.part[self.on]
        x, C = X[self.on], centre[self.of]
        self.x = np.c_[x, np.ones(len(x))]
        # between which two stations
        far, self.k, self.w = np.full(len(x), np.inf), np.zeros(len(x), int), np.zeros(len(x))
        for k in range(STATIONS - 1):
            e = C[:, k + 1] - C[:, k]
            w = np.clip(((x - C[:, k]) * e).sum(1) / np.maximum((e * e).sum(1), 1e-9), 0, 1)
            r = np.linalg.norm(x - C[:, k] - w[:, None] * e, axis=1)
            i = r < far
            far[i], self.k[i], self.w[i] = r[i], k, w[i]
        # the ends
        s_ = (self.k + self.w) / (STATIONS - 1)
        low, high = (np.array([np.quantile(s_[self.of == m], q) if (self.of == m).any() else 0 for m in range(len(use))])[self.of] for q in (ENDS, 1 - ENDS))
        i = np.flatnonzero(((s_ <= low) | (s_ >= high)) & (self.part > 0.5))
        self.on, self.of, self.x, self.k, self.w = self.on[i], self.of[i], self.x[i], self.k[i], self.w[i]
        # the fibres
        self.rows, self.muscle = np.zeros((len(T), 4)), np.full(len(T), -1)
        for k, m in enumerate(use):
            self.muscle[s["muscle"] == m] = k
        self.muscle[s["kind"] != 2] = -1
        self.rows[:, :3] = unit(s["fibre"])
        M, P = d[f"{name}_maps"], d[f"{name}_pull"]
        t = np.arange(len(M)) * EVERY * dt
        self.maps, self.pull, self.end = CubicSpline(t, M.reshape(len(M), -1)), CubicSpline(t, P), t[-1]
        self.shape, self.library = M.shape[1:], None

    def __call__(self, t):
        """sets the pull of all fibres; gives the corners at the ends of muscles, where they shall be and how firmly"""
        t = min(max(t, 0), self.end)
        M, pull = self.maps(t).reshape(self.shape), np.clip(self.pull(t), 0, 1)
        self.rows[:, 3] = STRESS * np.where(self.muscle >= 0, pull[self.muscle], 0)
        if self.library is None:
            import uipc

            self.library = ctypes.CDLL(str(Path(uipc.__file__).parent / "_native/libuipc_backend_cuda.so"))
        self.library.uipc_set_fibres(self.rows.ctypes.data_as(ctypes.c_void_p), len(self.rows))
        go = lambda k: np.einsum("nab,nb->na", M[self.of, k], self.x)
        aim = go(self.k) * (1 - self.w[:, None]) + go(self.k + 1) * self.w[:, None]
        return self.on, aim, HELD * pull[self.of]
