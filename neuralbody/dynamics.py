"""How hard every joint has to turn for a movement: weight and speed of all parts, and what the floor gives back (Newton and Euler).

Only the movement is needed. The feet carry whatever they can reach; what no foot can explain (a chair, a push) is left at the hips."""

import numpy as np

from .shape import ABOVE, SEGMENTS, measure, ramp

G = np.array([0, -9.81, 0])
JOINTS = SEGMENTS[1:]  # each part turns about the joint where it begins


def spin(R1, R0):
    """the turn from R0 to R1 as an axis times an angle, for small turns, in the room"""
    D = np.einsum("nab,ncb->nac", R1, R0)
    w = 0.5 * np.stack((D[:, 2, 1] - D[:, 1, 2], D[:, 0, 2] - D[:, 2, 0], D[:, 1, 0] - D[:, 0, 1]), 1)
    s = np.linalg.norm(w, axis=1)
    return w * (np.arcsin(np.minimum(s, 1)) / np.maximum(s, 1e-9))[:, None]


class Dynamics:
    """step(turns, places, dt) -> torque of every joint (JOINTS x 3, Nm, axes of the room): what the part above the joint does to the part
    below it, so that it moves as it does. The answer belongs to the picture before, because speed needs a before and an after."""

    def __init__(self, character, soft=0.02):
        s = self.shape = measure(character)
        r = character.roles
        self.bone = np.array([r[k] for k in SEGMENTS])
        self.mass, self.inertia = s.mass, s.inertia
        self.middle = s.middle - character.joints[self.bone]
        up = [SEGMENTS.index(ABOVE[k]) if k in ABOVE else -1 for k in SEGMENTS]
        n = len(SEGMENTS)
        self.under = np.zeros((n, n))  # [joint, part]: does the part hang on this joint?
        for k in range(n):
            j = k
            while j >= 0:
                self.under[j, k] = 1
                j = up[j]
        # A skeleton for animation often has its spine close to the skin of the back. Turning goes round the middle of the vertebrae
        self.aside = np.zeros((n, 3))
        for k in ("spine", "chest"):
            y = float(s.joint[k][1] - s.low[1]) / float(s.top[1] - s.low[1])
            self.aside[SEGMENTS.index(k)] = s.inside(y, 0, 0.36) - s.joint[k]
        k = SEGMENTS.index("neck")
        self.aside[k] = s.joint["neck"] - character.joints[self.bone[k]]
        # where the feet touch the floor: heel, both balls, toes
        self.soles, self.foot = [], []
        for q in "lr":
            k = SEGMENTS.index(f"foot_{q}")
            p = s.points[(s.segment == k) & (s.points[:, 1] < 0.045)]
            z0, z1 = p[:, 2].min() + 0.02, p[:, 2].max() - 0.02
            for z in (z0, z0 + 0.65 * (z1 - z0), z1):
                w = p[np.abs(p[:, 2] - z) < 0.025, 0]
                self.soles += [[w.min() + 0.01, 0, z], [w.max() - 0.01, 0, z]]
                self.foot += [k, k]
        self.foot = np.array(self.foot)
        self.soles = np.array(self.soles) - character.joints[self.bone[self.foot]]
        self.soft = soft  # seconds over which jitter of the movement is smoothed
        self.past = None
        self.floor = 0.0

    def clear(self):
        self.past = None

    def step(self, turns, places, dt):
        R, at = turns[self.bone], places[self.bone]
        x = at + np.einsum("nab,nb->na", R, self.middle)
        if self.past is None:
            self.past = [(R, at, x)] * 2
            self.v, self.L, self.a, self.dL = np.zeros_like(x), np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)
        R1, at1, x1 = self.past[0]
        v = (x - x1) / dt
        half = R1  # turning goes with the middle of the step; the difference is tiny
        w = spin(R, R1) / dt
        L = np.einsum("nab,nb->na", half, np.einsum("nab,nb->na", self.inertia, np.einsum("nba,nb->na", half, w)))
        k = 1 - np.exp(-dt / self.soft) if self.soft else 1.0
        self.a += k * ((v - self.v) / dt - self.a)
        self.dL += k * ((L - self.L) / dt - self.dL)
        self.v, self.L = v, L
        self.past = [(R, at, x), self.past[0]]
        return self.torques(R1, at1, x1, self.a, self.dL)

    def centres(self, R, at):
        """the points the joints turn about"""
        return at + np.einsum("nab,nb->na", R, self.aside)

    def torques(self, R, at, x, a, dL):
        """for given places, accelerations and changes of spin"""
        f = self.mass[:, None] * (a - G)
        feet, push = self.ground(R, at, x, f, dL)
        F, M = self.under @ f, self.under @ (np.cross(x, f) + dL)
        S = self.under[:, self.foot]
        F -= S @ push
        M -= S @ np.cross(feet, push)
        self.push, self.feet = push, feet
        self.left = F[0]  # what the floor cannot explain
        return (M - np.cross(self.centres(R, at), F))[1:]

    def ground(self, R, at, x, f, dL):
        """which push of the floor under the soles explains the movement best; it can only push"""
        p = at[self.foot] + np.einsum("nab,nb->na", R[self.foot], self.soles)
        on = 1 - ramp(p[:, 1] - self.floor, 0.008, 0.035)
        push = np.zeros_like(p)
        need = f.sum(0)
        if on.max() < 0.02 or need[1] <= 0:
            return p, push
        o = np.array([p[:, 0].mean(), self.floor, p[:, 2].mean()])
        spin_ = (np.cross(x - o, f) + dL).sum(0)
        A = np.stack((np.ones(len(p)), 6 * (p[:, 0] - o[0]), 6 * (p[:, 2] - o[2]))) / need[1]
        b = np.array([need[1], 6 * (spin_[2] + need[0] * 0), -6 * spin_[0]]) / need[1]
        # moments about the floor: the sideways pushes act at the height of the floor, o lies there too
        soft = 0.02 / np.maximum(on, 1e-3) ** 2 / need[1] ** 2
        free = on > 0.02
        q = np.zeros(len(p))
        for _ in range(8):
            i = np.flatnonzero(free)
            if len(i) == 0:
                return p, push
            Ai = A[:, i]
            q[:] = 0
            q[i] = np.linalg.solve(Ai.T @ Ai + np.diag(soft[i]), Ai.T @ b)
            if q.min() >= -1e-6:
                break
            free &= q > 0
        q = np.maximum(q, 0)
        push[:, 1] = q
        side = need[[0, 2]] * min(1.0, q.sum() / need[1])
        most = 0.9 * q.sum()  # friction
        side *= min(1.0, most / max(np.hypot(*side), 1e-9))
        push[:, [0, 2]] = q[:, None] / max(q.sum(), 1e-9) * side
        return p, push
