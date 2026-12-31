"""Muscles that pull, for the slow simulation.

Every muscle block pulls along its fibres, with the stress that neuralbody/muscles.py finds for its muscle: fibres that pull get short and thick by
themselves, get firm against whoever pushes them aside, and press on what lies below. The library has no such material, so train/fibres.patch adds it to
libuipc; how to build it stands there. Tendons are no blocks. So the two ends of the meat are held where the muscle's line has them: it goes round the
joints, and its tendons give as much as they do under that pull.

A fibre pulls the harder the longer it is against the others in its row, by the short-range stiffness of muscle (STIFF times the pull for a whole length;
Cui et al. 2008). Without that some blocks of a row would shrink to nothing and stretch the rest: lumps. A row as a whole keeps its
length: it gets no shorter than the muscle's line says, or the bones, if they would have it shorter still. Without that muscles bunched up to a point under the skin.
A tendon draws no harder than its muscle.

How hard each muscle pulls is worked out as in neuralbody/muscles.py, with two things added that make a deep squat what it is in people: muscles behind the hip keep
a lever there, and the feet also press apart or together on the floor. Before, the big buttock muscle needed all its strength for a squat without weights.

What is taken off: the pull that relaxed standing needs, as Alex was made with it.
Not in it: fibres get no quicker or slower to pull by how fast they shorten, and feathered muscles pull as if their fibres ran along the muscle."""

import ctypes
from pathlib import Path
import numpy as np

STRESS, STIFF, STATIONS, EVERY, DENSE = 60e4, 23.4, 5, 4, 1060  # N/m2 at full pull, as in neuralbody/muscles.py; places along the meat; every how many steps they are kept; kg/m3
WIDTH, PAST = 2.5, 0.025  # blocks further from their muscle's line than so many times its half width, or so many metres past its ends, are not its own
ENDS, HELD = 0.1, 200.0  # so much of the meat at each end hangs on the tendon, and how firmly at full pull

# the levers and the strength that muscles behind the hip keep however far it is bent, as in push/force.js: our estimate, made so that people can rise from a squat
BEHIND = {"gluteus maximus upper": 0.03, "gluteus maximus lower": 0.04, "biceps femoris long": 0.055, "semitendinosus": 0.055, "semimembranosus": 0.055, "adductor magnus": 0.05}
LONG = 0.6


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
        from neuralbody.dynamics import JOINTS
        from neuralbody.muscles import SOON, THICK, WAYS, Muscles
        from neuralbody.shape import SEGMENTS

        class Bent(Muscles):
            """Behind a deeply bent hip the straight lines of the muscles run almost through the joint. In people they keep a lever there: see BEHIND"""

            def lever(self, *a):
                L, w = super().lever(*a)
                rows = [k for k, (j, _, axis) in enumerate(self.known) if j.startswith("thigh") and axis[0] > 0.9]
                for k in rows:
                    i = [m for m, n in enumerate(self.names) if n[:-2] in BEHIND and n[-2:] == self.known[k][0][-2:]]
                    L[k, i] = np.maximum(L[k, i], [BEHIND[self.names[m][:-2]] for m in i])
                return L, w

            def at_length(self, long):
                return np.maximum(super().at_length(long), [LONG * (n[:-2] in BEHIND) for n in self.names])

        def torques(self, R, at, *a):
            """neuralbody/dynamics.py lets the floor push both feet the same way. People who stand on two feet also press them apart, or together, just as
            much as spares hips and knees: that turns nothing in the trunk. At most half of what the less loaded foot carries, or it would slip"""
            T = type(self).torques(self, R, at, *a)
            on = [np.flatnonzero(self.foot == SEGMENTS.index(f"foot_{q}")) for q in "lr"]
            load = [self.push[i, 1].sum() for i in on]
            if min(load) < 1:
                return T
            c = [self.push[i, 1] @ self.feet[i] / n for i, n in zip(on, load)]
            e = (c[1] - c[0]) * [1, 0, 1]
            if np.linalg.norm(e) < 0.03:
                return T
            e, middle, more = unit(e), self.centres(R, at)[1:], np.zeros_like(T)
            for q, p, way in zip("lr", c, (e, -e)):
                for j in ("thigh", "shin", "foot"):
                    k = JOINTS.index(f"{j}_{q}")
                    more[k] = -np.cross(p - middle[k], way)
            much = -(more * T).sum() / (more * more).sum()
            self.pressed = np.clip(much, -0.5 * min(load), 0.5 * min(load))
            return T + self.pressed * more

        Bent.known = WAYS
        self.c, self.m, self.soon = character, Bent(character), SOON
        self.m.dynamics.torques = torques.__get__(self.m.dynamics)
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
        self.tendon = None
        self.centre, self.along, _ = self.stations(*still)
        self.meat0 = np.linalg.norm(np.diff(self.centre, axis=1), axis=2).sum(1)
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

    @staticmethod
    def rounded(p, touch, within):
        """where a muscle lies on a wheel it does not go to the corner: three points for each, where it comes to the wheel, the top, where it leaves"""
        e = np.linalg.norm(np.diff(p, axis=0), axis=1)
        near = np.minimum(touch, 0.49 * np.minimum(np.r_[np.inf, e], np.r_[e, np.inf]))
        way = np.diff(p, axis=0) / np.maximum(e, 1e-9)[:, None]
        o = np.repeat(p[:, None], 3, axis=1)
        o[1:, 0] -= near[1:, None] * way
        o[:-1, 2] += near[:-1, None] * way
        o[:, 1] += within * (near / np.maximum(touch, 1e-9))[:, None]
        return o.reshape(-1, 3)

    def stations(self, turns, places):
        m = self.m
        P, _, _ = m.ways(turns, places)
        A, B = turns[m.bone][m.a], turns[m.bone][m.b]
        C, Q, cords = [], [], []
        for i in self.use:
            s = slice(m.start[i], m.end[i])
            p = self.rounded(P[s], m.touch[s], m.within[s])
            at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            if self.tendon is None:  # standing
                ends = m.meat[i] * at[-1]
                cords.append([ends[0], at[-1] - ends[1]])
            else:  # tendons keep their length, so the meat takes up what the line gains; what is left over, as they give a little, is shared between both
                a, b = self.tendon[len(C)]
                more = at[-1] - a - b - (self.meat0[len(C)] + m.length[i] - self.usual[i])
                share = a / max(a + b, 1e-9)
                ends = [a + share * more, at[-1] - b - (1 - share) * more]
            spots = np.clip(np.linspace(*ends, STATIONS), 0, at[-1])
            C.append(np.stack([np.interp(spots, at, p[:, k]) for k in range(3)], 1))
            R = np.repeat(0.5 * (A[s] + B[s]), 3, axis=0)
            Q.append(np.stack([np.interp(spots, at, R[:, a, b]) for a in range(3) for b in range(3)], 1).reshape(-1, 3, 3))
        if self.tendon is None:
            self.tendon = np.array(cords)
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

        from lower import hung

        use, centre = d["tense_use"], d["tense_centre"]
        T, X, n = s["T"], s["X"], len(s["X"])
        a = X[T]
        v = np.abs(np.einsum("na,na->n", np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), a[:, 3] - a[:, 0]))
        mine = self.own(s, use, centre, v / 6)
        share = np.array([np.bincount(T[mine == k].ravel(), np.repeat(v[mine == k], 4), n) for k in range(len(use))])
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
        i = ((s_ <= low) | (s_ >= high)) & (self.part > 0.5)
        i = np.flatnonzero(i)
        self.on, self.of, self.x, self.k, self.w = self.on[i], self.of[i], self.x[i], self.k[i], self.w[i]
        # a tendon pulls no harder than its muscle: past this distance from its place an end is drawn by just that force
        end = 2 * self.of + (s_[i] >= high[i])
        mass = np.bincount(end, DENSE * whole[self.on] / 24, 2 * len(use))
        area = np.array([v[mine == k].sum() / 6 / np.linalg.norm(np.diff(c, axis=0), axis=1).sum() for k, c in enumerate(centre)])
        self.reach = STRESS * area[self.of] * dt**2 / (HELD * mass[end])
        # the fibres, and the rows they stand in: blocks side by side, less than 2 cm apart across the muscle
        self.muscle = mine
        self.with_ = np.flatnonzero(self.muscle >= 0)
        T_, d_ = T[self.with_], unit(s["fibre"][self.with_].astype(float))
        R_ = s["X"][T_]
        inverse = np.linalg.inv(np.stack((R_[:, 1] - R_[:, 0], R_[:, 2] - R_[:, 0], R_[:, 3] - R_[:, 0]), 2))
        e = np.einsum("nab,nb->na", inverse, d_)  # F d = sum of edges x e
        self.blocks, self.edge = T_, np.c_[-e.sum(1), e]
        self.volume, self.row, many = v[self.with_], np.zeros(len(T_), int), 0
        middle = R_.mean(1)
        for k in range(len(use)):
            on = np.flatnonzero(self.muscle[self.with_] == k)
            if not len(on):
                continue
            C, far = centre[k], None
            for j in range(STATIONS - 1):
                e = C[j + 1] - C[j]
                w = np.clip((middle[on] - C[j]) @ e / (e @ e), 0, 1)
                o = middle[on] - C[j] - w[:, None] * e
                r = np.linalg.norm(o, axis=1)
                far, off = (r, o) if far is None else (np.minimum(far, r), np.where((r < far)[:, None], o, off))
            t_ = unit(C[-1] - C[0])
            side = unit(np.cross(t_, [0.3, 0.2, 0.93]))
            cell = np.floor(np.c_[off @ side, off @ np.cross(t_, side)] / 0.02).astype(int)
            _, which = np.unique(cell, axis=0, return_inverse=True)
            self.row[on] = many + which.ravel()
            many += which.max() + 1
        self.rows = np.zeros((len(T), 5))
        self.rows[self.with_, :3] = d_
        M, P = d[f"{name}_maps"], d[f"{name}_pull"]
        t = np.arange(len(M)) * EVERY * dt
        self.maps, self.pull, self.end = CubicSpline(t, M.reshape(len(M), -1)), CubicSpline(t, P), t[-1]
        self.shape, self.library, self.last = M.shape[1:], None, None
        self.way, self.dt, self.bones = unit(centre[:, 1] - centre[:, 0]), dt, lambda i: hung(s, d[name][min(i, len(d[name]) - 1)].astype(float))

    @staticmethod
    def own(s, use, centre, v):
        """which muscle of the list every block pulls for, or -1. The blocks were given to the nearest muscle, so some lie far from where it runs, or past
        its end where in life there is tendon: they stay slack"""
        c, mine = s["X"][s["T"]].mean(1), np.full(len(s["T"]), -1)
        for k, m in enumerate(use):
            on = np.flatnonzero((s["muscle"] == m) & (s["kind"] == 2))
            C, far = centre[k], np.full(len(on), np.inf)
            for j in range(STATIONS - 1):
                e = C[j + 1] - C[j]
                w = np.clip((c[on] - C[j]) @ e / (e @ e), 0, 1)
                far = np.minimum(far, np.linalg.norm(c[on] - C[j] - w[:, None] * e, axis=1))
            long = np.linalg.norm(np.diff(C, axis=0), axis=1).sum()
            past = np.maximum((C[0] - c[on]) @ unit(C[1] - C[0]), (c[on] - C[-1]) @ unit(C[-1] - C[-2]))
            mine[on[(far < WIDTH * np.sqrt(v[on].sum() / long / np.pi)) & (past < PAST)]] = k
        return mine

    def stretch(self, x):
        """how long each fibre is against standing, and the mean of its row"""
        s = np.linalg.norm(np.einsum("nk,nka->na", self.edge, x[self.blocks]), axis=1)
        return s, (np.bincount(self.row, s * self.volume) / np.bincount(self.row, self.volume))[self.row]

    def __call__(self, t, x):
        """sets the pull of all fibres; gives the corners at the ends of muscles, where they shall be and how firmly. x: where all corners are now"""
        t = min(max(t, 0), self.end)
        M, pull = self.maps(t).reshape(self.shape), np.clip(self.pull(t), 0, 1)
        self.rows[self.with_, 3] = STIFF * STRESS * pull[self.muscle[self.with_]]
        # no muscle gets shorter than its line says, or than the bones would have it if they are closer: past that its pull fades, within 4 % of its length
        line = np.linalg.norm(np.einsum("mab,mb->ma", M[:, 0, :, :3], self.way), axis=1)[self.muscle[self.with_]]
        now, bones = self.stretch(x)[1], self.stretch(self.bones(round(t / self.dt)))[1]
        self.rows[self.with_, 4] = now - np.clip(1 / STIFF + now - np.minimum(line, bones), 0, 1 / STIFF)
        if self.library is None:
            import uipc

            self.library = ctypes.CDLL(str(Path(uipc.__file__).parent / "_native/libuipc_backend_cuda.so"))
        self.library.uipc_set_fibres(self.rows.ctypes.data_as(ctypes.c_void_p), len(self.rows))
        go = lambda k: np.einsum("nab,nb->na", M[self.of, k], self.x)
        aim = go(self.k) * (1 - self.w[:, None]) + go(self.k + 1) * self.w[:, None]
        here = x[self.on] + (0 if self.last is None else aim - self.last)  # it is carried along
        self.last, way = aim, aim - here
        far = np.linalg.norm(way, axis=1)
        aim = here + way * np.minimum(1, self.reach / np.maximum(far, 1e-9))[:, None]
        return self.on, aim, HELD * pull[self.of]
