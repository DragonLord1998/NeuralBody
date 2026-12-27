"""Movements made by rules, for the example, the tests and the training: they need no recordings.

Each is made for one character, so that its feet stay where they stand, and comes as a Motion of the series."""

import numpy as np
from scipy.spatial.transform import Rotation

import nce

from .shape import SEGMENTS, measure

FPS = 60
ROLES = ["hips", "spine", "chest", "neck", "head", *(f"{r}_{s}" for s in "lr" for r in ("upper_arm", "forearm", "hand", "thigh", "shin", "foot"))]
turn = lambda axis, a: Rotation.from_rotvec(np.asarray(axis, float) * a).as_matrix()
X, Y, Z = np.eye(3)
wave = lambda t, f, p=0.0: np.sin(2 * np.pi * (f * t + p))
smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


def bend(hip, foot, a, b, ahead):
    """thigh and shin that reach from hip to foot with the knee ahead: a turn for each"""
    d = foot - hip
    n = np.linalg.norm(d)
    far = min(n, (a + b) * 0.9995)
    d = d / n
    out = ahead - d * (ahead @ d)
    out /= np.linalg.norm(out)
    c = np.clip((a * a + far * far - b * b) / (2 * a * far), -1, 1)
    thigh = d * c + out * np.sqrt(1 - c * c)
    shin = d * far - thigh * a
    shin /= np.linalg.norm(shin)
    side = np.cross(-d, out)  # the axis of the knee: +x when the knee points ahead
    make = lambda down: np.stack((side, -down, np.cross(side, -down)), 1)
    return make(thigh), make(shin)


class Pose:
    """one picture: what the trunk, the arms and the feet do"""

    def __init__(self):
        self.down, self.shift, self.fore = 0.0, 0.0, 0.0  # metres the hips are lower, to the left, ahead
        self.lean, self.side, self.yaw = 0.0, 0.0, 0.0  # of the hips
        self.curl, self.tilt, self.twist, self.nod = 0.0, 0.0, 0.0, 0.0  # of the chest against the hips; of the head
        self.arm = {s: [0.12, 0.0, 0.15] for s in "lr"}  # lifted to the side, swung ahead, elbow bent
        self.palm = {s: 0.0 for s in "lr"}  # turned up
        self.foot = {s: [0.0, 0.0, 0.0, 0.0] for s in "lr"}  # left, up, ahead, toes down
        self.knees = 0.0  # how far the knees point outwards
        self.balance, self.sideways = 1.0, 1.0  # the hips move so that the weight stays above the feet


def above(x, soft):
    """x where it is positive, else nothing, with a round corner `soft` wide: no body changes its speed at once"""
    return 0.0 if x <= -soft else x if x >= soft else (x + soft) ** 2 / (4 * soft)


def build(c, pose, seconds, name, loop=False):
    """pose(t) -> Pose; for one character"""
    n = int(round(seconds * FPS)) + (0 if loop else 1)
    r, J = c.roles, c.joints
    turns, hips = np.empty((n, len(ROLES), 4)), np.empty((n, 3))
    body = measure(c)
    heavy, middle = np.zeros(len(c.parent)), J.copy()
    for i, k in enumerate(SEGMENTS):  # for keeping the balance
        heavy[r[k]], middle[r[k]] = body.mass[i], body.middle[i]
    a, b = np.linalg.norm(J[r["shin_l"]] - J[r["thigh_l"]]), np.linalg.norm(J[r["foot_l"]] - J[r["shin_l"]])
    for k in range(n):
        p = pose(k / FPS)
        R = {}
        R["hips"] = turn(Y, p.yaw) @ turn(X, p.lean) @ turn(Z, p.side)
        R["spine"] = R["hips"] @ turn(Y, p.twist / 2) @ turn(X, p.curl / 2) @ turn(Z, p.tilt / 2)
        R["chest"] = R["spine"] @ turn(Y, p.twist / 2) @ turn(X, p.curl / 2) @ turn(Z, p.tilt / 2)
        R["neck"] = R["chest"] @ turn(X, p.nod / 2 - 0.35 * (p.lean + p.curl))
        R["head"] = R["chest"] @ turn(X, p.nod - 0.7 * (p.lean + p.curl)) @ turn(Y, -0.7 * p.twist)
        for s, m in (("l", 1), ("r", -1)):
            lift, swing, elbow = p.arm[s]
            R[f"upper_arm_{s}"] = R["chest"] @ turn(X, -swing) @ turn(Z, -m * (np.pi / 2 - lift))
            R[f"forearm_{s}"] = R[f"upper_arm_{s}"] @ turn(Y, -m * elbow) @ turn(X, -m * p.palm[s])
            R[f"hand_{s}"] = R[f"forearm_{s}"]
            R[f"foot_{s}"] = turn(X, p.foot[s][3])
        at = J[r["hips"]] + [p.shift, -p.down, p.fore]
        for _ in range(3 if p.balance else 1):
            for s in "lr":
                hip = at + R["hips"] @ (J[r[f"thigh_{s}"]] - J[r["hips"]])
                foot = J[r[f"foot_{s}"]] + np.array(p.foot[s][:3])
                R[f"thigh_{s}"], R[f"shin_{s}"] = bend(hip, foot, a, b, turn(Y, 0.5 * p.yaw + (p.knees if s == "l" else -p.knees)) @ Z)
            if p.balance:
                all_turns = nce.motion.spread(c, R)
                places = c.places(all_turns, at)
                com = (heavy[:, None] * (places + np.einsum("jab,jb->ja", all_turns, middle - J))).sum(0) / heavy.sum()
                feet = [J[r[f"foot_{s}"]] + np.array(p.foot[s][:3]) for s in "lr"]
                on = [np.exp(-max(p.foot[s][1], 0) / 0.02) for s in "lr"]
                want = (feet[0] * on[0] + feet[1] * on[1]) / max(sum(on), 1e-6) + [0, 0, 0.045]
                step = (want - com) * [min(1, sum(on)) * p.sideways, 0, min(1, sum(on))] * p.balance
                at = at + step
        turns[k] = np.stack([Rotation.from_matrix(R[q]).as_quat() for q in ROLES])
        hips[k] = at / c.tall
    return nce.Motion(
        ROLES, turns, hips, fps=FPS, loop=loop, name=name, about=dict(licence="Apache-2.0", author="made by rules, neuralbody.movements")
    )


# ---- the movements ----
def stand(c, seconds=4.0):
    return build(c, lambda t: Pose(), seconds, "stand")


def sit(c, seconds=4.0, high=0.45, back=0.0):
    """on something so high (metres), the back leaning back by so many radians"""
    leg, p = c.joints[c.roles["thigh_l"], 1] - c.joints[c.roles["foot_l"], 1], Pose()
    p.down, p.balance = c.joints[c.roles["hips"], 1] - high - 0.09 * c.tall, 0.0
    p.lean, p.curl = -back / 2, -back / 2
    for q in "lr":
        p.foot[q][2], p.arm[q] = 0.45 * leg, [0.12, 0.35, 0.9]
    return build(c, lambda t: p, seconds, "sit")


def lie(c, seconds=4.0, high=0.5):
    """on the back, on something so high (metres)"""
    leg, p = c.joints[c.roles["thigh_l"], 1] - c.joints[c.roles["foot_l"], 1], Pose()
    p.down, p.balance, p.lean = c.joints[c.roles["hips"], 1] - high - 0.12 * c.tall, 0.0, -np.pi / 2
    for q in "lr":
        p.foot[q] = [0.0, high + 0.03 * c.tall - c.joints[c.roles[f"foot_{q}"], 1] + 0.02, 0.99 * leg, -np.pi / 2]
    return build(c, lambda t: p, seconds, "lie")


def squats(c, seconds=6.0, pace=0.4, depth=0.36):
    def pose(t):
        p, s = Pose(), 0.5 - 0.5 * np.cos(2 * np.pi * pace * t)
        p.down, p.lean, p.knees = depth * s * c.tall, 0.75 * s * depth / 0.36, 0.3 * s
        for q in "lr":
            p.arm[q] = [0.12, 1.35 * s, 0.15]
            p.foot[q][0] = 0.05 * (1 if q == "l" else -1)
        return p

    return build(c, pose, seconds, "squats")


def curls(c, seconds=5.0, pace=0.5, both=True):
    def pose(t):
        p = Pose()
        for k, q in enumerate("lr" if both else "l"):
            s = 0.5 - 0.5 * np.cos(2 * np.pi * (pace * t + 0.5 * k * (not both)))
            p.arm[q], p.palm[q] = [0.10, 0.1 * s, 0.12 + 2.2 * s], 1.2
        return p

    return build(c, pose, seconds, "arm curls")


def jumps(c, seconds=5.0, pace=1.6, height=0.07, arms=0.4):
    """on the spot: down, up, and in the air as long as the height asks for"""
    air = 2 * np.sqrt(2 * height / 9.81)
    air = min(air, 0.62 / pace)
    ground = 1 / pace - air
    speed = 9.81 * air / 2

    def pose(t):
        p, u = Pose(), (t * pace) % 1 / pace
        start = smooth(t / 0.4)
        if u < ground:  # from landing to leaving the speed turns round evenly
            w = np.pi / ground
            y, toes = -speed / w * np.sin(w * u), 0.55 * (smooth((u - 0.6 * ground) / (0.4 * ground)) + smooth(1 - u / (0.4 * ground)))
            foot = 0.0
        else:
            q = u - ground
            y, toes = speed * q - 9.81 * q * q / 2, 0.55
            foot = y
        soft = 0.03
        p.down = soft * c.tall - y * start
        p.lean = 0.12
        reach = 0.13 * np.sin(toes * start)  # the ankle is higher when the heel leaves the floor
        for q in "lr":
            p.arm[q] = [0.25 + arms * 0.3 * wave(t, pace), 0.2 + arms * wave(t, pace, 0.1), 0.9]
            p.foot[q] = [0.02 * (1 if q == "l" else -1), foot * start + reach, 0.0, toes * start]
        p.balance = 1.0
        return p

    return build(c, pose, seconds, "jumping on the spot")


def walk(c, seconds=6.0, pace=0.95, lift=0.12, swing=0.45, bounce=0.02, name="walking in place"):
    """a step with each foot at every turn; `pace` turns a second"""

    def pose(t):
        p, start = Pose(), smooth(t / 0.5)
        for q, m, h in (("l", 1, 0.0), ("r", -1, 0.5)):
            up = max(0.0, wave(t, pace, h)) ** 1.5
            p.foot[q] = [0.0, lift * up * start, 0.10 * up * lift / 0.12 * start, 0.35 * up * start]
            p.arm[q] = [0.12, -swing * wave(t, pace, h) * start, 0.35 + 0.3 * swing * start]
        # from foot to foot the body swings like a pendulum standing on its head: the faster, the less it has to go to the side
        p.shift = -0.085 / (1 + (2 * np.pi * pace) ** 2 * c.tall / 9.81) * wave(t, pace) * start
        p.side = 0.05 * wave(t, pace) * start
        p.twist = 0.12 * wave(t, pace) * start * swing / 0.45
        p.down = (0.03 + bounce * wave(t, 2 * pace, 0.1) * start) * c.tall
        p.balance, p.sideways = 0.5, 0.0
        return p

    return build(c, pose, seconds, name)


def run(c, seconds=5.0, pace=1.35):
    return walk(c, seconds, pace, lift=0.24, swing=0.8, bounce=0.035, name="running in place")


def twists(c, seconds=5.0, pace=0.7, wide=0.8):
    def pose(t):
        p, s = Pose(), wave(t, pace) * smooth(t / 0.5)
        p.twist, p.yaw = wide * s, 0.3 * wide * s
        p.down = 0.03 * c.tall
        for q, m in (("l", 1), ("r", -1)):
            p.arm[q] = [0.9, 0.5, 1.6]
        return p

    return build(c, pose, seconds, "twists")


def bends(c, seconds=5.0, pace=0.35, wide=0.55):
    def pose(t):
        p, s = Pose(), wave(t, pace) * smooth(t / 0.6)
        p.tilt, p.side, p.shift = wide * s, 0.12 * s, 0.05 * s
        for q, m in (("r", 1), ("l", -1)):
            p.arm[q][0] += 2.3 * above(m * s, 0.12)
        return p

    return build(c, pose, seconds, "bending to the sides")


def jacks(c, seconds=5.0, pace=1.1):
    """jumping jacks: feet apart and together, arms up and down"""

    def pose(t):
        p, start = Pose(), smooth(t / 0.5)
        s = (0.5 - 0.5 * np.cos(2 * np.pi * pace * t)) * start
        hop = above(abs(wave(t, pace)) - 0.45, 0.12) * start
        for q, m in (("l", 1), ("r", -1)):
            p.foot[q] = [m * 0.16 * s, 0.07 * hop + 0.05 * start, 0.0, 0.38 * start]
            p.arm[q] = [0.12 + 2.5 * s, 0.05, 0.25]
        p.down = (0.05 + 0.015 * s) * c.tall - 0.12 * hop
        return p

    return build(c, pose, seconds, "jumping jacks")


def shaken(c, seconds=5.0, seed=0, strong=1.0):
    """a slow mix of everything with chance in it, as training needs it"""
    dice = np.random.default_rng(seed)
    waves = lambda size, many=4, fast=2.2: (
        dice.uniform(0.15, fast, many),
        dice.uniform(0, 1, many),
        size * strong * dice.normal(0, 1, many) / many**0.5,
    )
    value = lambda w, t: float(sum(a * wave(t, f, p) for f, p, a in zip(*w)))
    W = {k: waves(v) for k, v in dict(down=0.05, lean=0.14, side=0.08, yaw=0.18, curl=0.16, tilt=0.16, twist=0.26, shift=0.03, nod=0.12).items()}
    A = {(q, k): waves(v) for q in "lr" for k, v in enumerate((0.5, 0.6, 0.5))}
    F = {q: waves(0.07, 3, 1.8) for q in "lr"}

    def pose(t):
        p, start = Pose(), smooth(t / 0.7)
        for k, w in W.items():
            setattr(p, k, value(w, t) * start)
        p.down = (0.01 + min(above(p.down + 0.06, 0.02), 0.31)) * c.tall
        for q in "lr":
            v = [value(A[q, k], t) * start for k in range(3)]
            p.arm[q] = [0.05 + above(0.35 + v[0], 0.15), v[1], above(0.6 + v[2], 0.15)]
        up = value(F["l"], t) * start  # one foot at a time leaves the floor
        p.foot["l"][1], p.foot["r"][1] = above(up, 0.015), above(-up, 0.015)
        p.balance = 0.6
        return p

    return build(c, pose, seconds, f"mixed {seed}")


ALL = dict(
    stand=stand, sit=sit, lie=lie, squats=squats, curls=curls, jumps=jumps, walk=walk, run=run, twists=twists, bends=bends, jacks=jacks, shaken=shaken
)
