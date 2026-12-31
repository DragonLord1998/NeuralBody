"""How hard every joint has to turn for a movement: weight and speed of all parts, and what the floor gives back (Newton and Euler).

Only the movement is needed. Feet, knees and hands carry whatever they can reach on the floor. What they cannot explain for longer than a moment is
a chair, a bed or a wall behind the back: then every part that lies on something hands its load over to it, and nobody has to say what it is."""

import numpy as np

from .shape import ABOVE, SEGMENTS, measure, ramp

G = np.array([0, -9.81, 0])
JOINTS = SEGMENTS[1:]  # each part turns about the joint where it begins
SETTLES, RISES = 0.4, 0.15  # seconds: a body gives its weight to a chair more slowly than it takes it back
LEAP = 1.2  # metres in one moment: nobody moves like that, it is a cut, as in tissue.py
LASTS = 0.35  # seconds that the feet cannot explain the weight before somebody counts as resting; a jump lands quicker than that
BESIDE = 0.15, 0.30  # metres the weight lies beside all that the feet can carry: in the 120 movements of NeuralMotion at most 0.05 for those
# who stand, walk or jump, 0.15 in the middle of a jog, and 0.40 and more for those who sit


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
        for q in "lr":  # and what else carries on the floor: the knees of somebody who kneels, the hands of somebody on all fours
            knee, hand = (s.points[s.segment == SEGMENTS.index(f"{k}_{q}")] for k in ("shin", "hand"))
            top = knee[knee[:, 1] > np.quantile(knee[:, 1], 0.8)]
            low = hand[hand[:, 1] < np.quantile(hand[:, 1], 0.3)]
            for k, p in ((f"shin_{q}", top[top[:, 2].argmax()]), (f"hand_{q}", low.mean(0))):
                self.soles.append(list(p)), self.foot.append(SEGMENTS.index(k))
        self.foot = np.array(self.foot)
        self.soles = np.array(self.soles) - character.joints[self.bone[self.foot]]
        # points round the middle of every part (of the hips: all round), to see how low it lies
        way = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z], float)
        round_ = []
        for k in range(n):
            p = s.points[s.segment == k] - character.joints[self.bone[k]]
            if k:
                along = 2 * self.middle[k] / np.linalg.norm(self.middle[k])
                t = p @ along
                p = p[(t > np.quantile(t, 0.3)) & (t < np.quantile(t, 0.7))]
            round_.append(p[(p @ way.T).argmax(0)])
        self.round = np.array(round_)
        self.soft = soft  # seconds over which jitter of the movement is smoothed
        self.up = up
        self.rests, self.lasts = 0.0, 0.0  # 0 the feet carry everything, 1 it sits or lies; for how long that would explain the weight better
        self.on = np.zeros(n)  # how much of its load each part hands over
        self.past = None
        self.floor = 0.0

    def clear(self):
        self.past = None
        self.rests, self.lasts = 0.0, 0.0

    def step(self, turns, places, dt, rests=None):
        """rests: names of the parts (SEGMENTS) that lie on something, if you know it; () if nothing but the floor carries. None: it finds out"""
        R, at = turns[self.bone], places[self.bone]
        x = at + np.einsum("nab,nb->na", R, self.middle)
        self.leapt = self.past is not None and np.abs(at - self.past[0][1]).max() > LEAP
        if self.leapt:
            self.clear()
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
        self.given = rests
        return self.torques(R1, at1, x1, self.a, self.dL, dt)

    def centres(self, R, at):
        """the points the joints turn about"""
        return at + np.einsum("nab,nb->na", R, self.aside)

    def torques(self, R, at, x, a, dL, dt=None):
        """for given places, accelerations and changes of spin"""
        f = self.mass[:, None] * (a - G)
        feet, push = self.ground(R, at, x, f, dL)
        F, M = self.under @ f, self.under @ (np.cross(x, f) + dL)
        S = self.under[:, self.foot]
        left = F[0] - push.sum(0)  # what the floor cannot explain
        if dt is not None:
            turn = M[0] - np.cross(feet, push).sum(0) - np.cross(x[0], left)
            self.settle(R, at, left, np.hypot(turn[0], turn[2]), feet[:, 1].min() - self.floor, dt)
        push = push * (1 - self.rests)  # whoever sits has the feet on the floor, but does not stand on them
        F -= S @ push
        M -= S @ np.cross(feet, push)
        if self.rests:
            F, M = self.handed(f - self.each(push), np.cross(x, f) + dL - self.each(np.cross(feet, push)))
        self.push, self.feet, self.left = push, feet, left
        return self.braced(R, at, (M - np.cross(self.centres(R, at), F))[1:])

    def braced(self, R, at, T):
        """The floor pushes both feet the same way so far. People who stand on two feet also press them apart, or together, just as much as spares hips
        and knees; that turns nothing in the trunk. At most half of what the less loaded foot carries, or it would slip"""
        on = [np.flatnonzero(self.foot == SEGMENTS.index(f"foot_{q}")) for q in "lr"]
        load = [self.push[i, 1].sum() for i in on]
        self.pressed = 0.0
        if min(load) < 1:
            return T
        p = [self.push[i, 1] @ self.feet[i] / n for i, n in zip(on, load)]
        e = (p[1] - p[0]) * [1, 0, 1]
        wide = np.linalg.norm(e)
        if wide < 0.03:
            return T
        c, more = self.centres(R, at)[1:], np.zeros_like(T)
        for q, foot, way in zip("lr", p, (e / wide, -e / wide)):
            for j in ("thigh", "shin", "foot"):
                k = JOINTS.index(f"{j}_{q}")
                more[k] = -np.cross(foot - c[k], way)
        self.pressed = float(np.clip(-(more * T).sum() / (more * more).sum(), -0.5 * min(load), 0.5 * min(load)))
        return T + self.pressed * more

    def each(self, at_soles):
        out = np.zeros((len(self.bone), 3))
        np.add.at(out, self.foot, at_soles)
        return out

    def handed(self, F, M):
        """loads from the ends of the body to the hips; a part that lies on something hands over its own and what hangs on it"""
        F, M, self.carried = F.copy(), M.copy(), np.zeros(len(F))
        for k in range(len(F) - 1, -1, -1):
            on = self.rests * self.on[k]
            self.carried[k] = on * F[k, 1]
            F[k] *= 1 - on
            M[k] *= 1 - on
            if self.up[k] >= 0:
                F[self.up[k]] += F[k]
                M[self.up[k]] += M[k]
        return F, M

    def settle(self, R, at, left, turn, near, dt):
        """does it sit or lie, and on which of its parts. near: how high the lowest sole is over the floor"""
        low = (at[:, None, 1] + np.einsum("nb,npb->np", R[:, 1], self.round)).min(1)  # how high the underside of every part is
        weight = -G[1] * self.mass.sum()
        on_floor = 1 - ramp(low[0] - self.floor, 0.03, 0.06)
        # a foot on its toes hovers a little, because it is stiff here: then only weight that lies beside the feet tells of a chair
        hangs = max(ramp(left[1] / weight, 0.15, 0.4) * ramp(near, 0.06, 0.12), ramp(turn / weight, *BESIDE))
        still = 1 - ramp(np.linalg.norm(self.v[0]), 0.3, 0.8)
        goal = float(max(on_floor, hangs) * still)
        if self.given is not None:
            self.rests = float(len(self.given) > 0)
            self.on = np.array([k in self.given for k in SEGMENTS], float)
            return
        self.lasts = self.lasts + dt if goal > 0.5 else 0.0
        if goal < self.rests:
            self.rests += (goal - self.rests) * (1 - np.exp(-dt / RISES))
            self.rests *= self.rests > 0.01
        elif self.lasts > LASTS:
            self.rests += (goal - self.rests) * (1 - np.exp(-dt / SETTLES))
        if not self.rests:
            return
        level = self.floor if on_floor > 0.5 else low[0]
        self.on += (self.lying(low, level, R) - self.on) * (1 - np.exp(-dt / RISES))

    @property
    def held(self):
        """how much of the work of every joint something else does: an engine that knows no chair says that the legs work"""
        return self.rests * np.array([1.0 if k[:-2] in ("thigh", "shin", "foot") else self.on[i + 1] for i, k in enumerate(JOINTS)])

    def lying(self, low, level, R):
        """how much every part lies on something, by how low its underside is and how it is turned"""
        above, flat = low - level, ramp(1 - R[0, 1, 1], 0.4, 0.7)  # flat: 1 for somebody who lies down; a mattress and pillows are uneven
        close = lambda i, a, b: 1 - ramp(abs(above[i]), a, b)
        on, at = np.zeros(len(low)), SEGMENTS.index
        on[0] = 1.0
        for k in ("spine", "chest", "neck", "head"):  # leaning back a little: there is something behind it
            on[at(k)] = max(close(at(k), 0.06 + 0.09 * flat, 0.18 + 0.12 * flat), ramp(R[at(k), 1, 2], 0.12, 0.30))
        for q in "lr":
            for k in ("upper_arm", "forearm", "hand"):
                on[at(f"{k}_{q}")] = close(at(f"{k}_{q}"), 0.03 + 0.07 * flat, 0.08 + 0.14 * flat)
            thigh, shin, foot = (at(f"{k}_{q}") for k in ("thigh", "shin", "foot"))
            wide = (0.08 + 0.07 * flat, 0.16 + 0.09 * flat)
            # a leg between the seat and a foot that stands or lies somewhere needs no muscle; one that hangs is held by the thigh below it
            leg = max(1 - ramp(low[foot] - self.floor, 0.02, 0.06), close(foot, *wide), close(shin, *wide))
            on[[shin, foot]] = leg
            on[thigh] = max(leg, close(thigh, 0.10, 0.22))
        return on

    def ground(self, R, at, x, f, dL):
        """which push of the floor under the soles explains the movement best; it can only push"""
        p = at[self.foot] + np.einsum("nab,nb->na", R[self.foot], self.soles)
        on = 1 - ramp(p[:, 1] - self.floor, 0.008, 0.035)
        push = np.zeros_like(p)
        need = f.sum(0)
        if on.max() < 0.02 or need[1] <= 0:
            return p, push
        o = np.array([p[:12, 0].mean(), self.floor, p[:12, 2].mean()])  # the middle of the soles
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
