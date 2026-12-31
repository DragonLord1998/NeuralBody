"""Muscles that pull as hard as the joints need, keep their volume and lift the skin.

One moment goes like this: how every joint has to turn (dynamics.py) -> which muscles do it with the least effort -> how firm each becomes
(quickly up, slowly down) -> how short and so how thick it is -> how far the skin above it rises. Works for any character: the ways of the
muscles are described relative to its bones (muscle_table.py)."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation

from .dynamics import JOINTS, Dynamics
from .muscle_table import CORDS, TABLE, THICK, read
from .shape import ABOVE, NEXT, SEGMENTS, measure, ramp

LEAN = 60.0  # kg without fat: the people the table was measured on; pull goes with what a body weighs without fat
RISE, FALL = 0.015, 0.050  # seconds to become firm and to let go
GIVE = 0.049  # how much longer a tendon is at full pull
TONE = 0.015  # no muscle is ever quite slack
AGAINST = 0.09  # muscles on the other side hold against it with so much of the effort
SOFTLY = 0.02  # a muscle begins to show within so much of its thickness, not at once
SOON = 0.22  # how thick a muscle is grows quickly with the first quarter of its pull, then hardly: Chauhan et al. 2013, see THICK
# what a muscle gains in its middle comes from a stretch so much broader and longer: a little from its sides, more from its ends
ASIDE, BEYOND = 1.3, 2.2
NET = 0.008  # metres: nothing narrower can be seen on a skin whose points lie about a centimetre apart
EASES = 0.1  # seconds in which the flesh above goes along with a muscle that gets firm
CROOK = 0.050  # metres along the limb: so near to the inside of a bent elbow or knee nothing rises, there skin lies on skin
SLACK = 0.03  # a tendon shows when it is pulled so much harder than in relaxed standing
RINGS = 5  # places along a muscle where its thickness reaches the skin
TRUNK = ("hips", "spine", "chest")
# joint, the bone whose axes count, axis in the common pose for the left side: which ways of turning muscles are responsible for.
# The other ways of knee, elbow, wrist and ankle are held by their ligaments; turning the palm is left out, a skeleton has one bone there, not two
WAYS = [(j, ABOVE[j], a) for j in ("spine", "chest", "neck") for a in np.eye(3)]
for _s, _m in (("l", 1), ("r", -1)):
    WAYS += [(f"{j}_{_s}", ABOVE[f"{j}_{_s}"], a) for j in ("upper_arm", "thigh") for a in np.eye(3)]
    WAYS += [(f"forearm_{_s}", f"upper_arm_{_s}", np.array([0, -_m, 0]))]
    WAYS += [(f"hand_{_s}", f"forearm_{_s}", np.array([0, 0, -_m])), (f"hand_{_s}", f"forearm_{_s}", np.array([0, -_m, 0]))]
    WAYS += [
        (f"shin_{_s}", f"thigh_{_s}", np.array([1.0, 0, 0])),
        (f"foot_{_s}", f"shin_{_s}", np.array([1.0, 0, 0])),
        (f"foot_{_s}", f"shin_{_s}", np.array([0, 0, 1.0])),
    ]
# Behind a deeply bent hip the straight lines of the muscles run almost through the joint. In people they keep a lever there, or nobody could rise from a squat:
# so much of it in metres, and so much of their strength. Our estimate, the same as in push/force.js
BEHIND = {"gluteus maximus upper": 0.03, "gluteus maximus lower": 0.04, "biceps femoris long": 0.055, "semitendinosus": 0.055, "semimembranosus": 0.055, "adductor magnus": 0.05}
LONG = 0.6


def share(A, need, low, power=2, soft=4e-4, guess=None, rounds=30):
    """The least effort that turns the joints as needed: the smallest sum of a**power / power with low <= a <= 1 and A a = need.

    What is left over (soft) is taken by ligaments. power 2: squares, 3: cubes, which spread the work over more muscles. Newton's method on
    the pulls of the joints instead of the muscles, because there are fewer joints; it always gets there, as the sum is convex.
    -> activation, guess for the next time"""
    x = np.zeros(len(need)) if guess is None else guess
    eye = soft * np.eye(len(need))

    def look(x):
        s = A.T @ x
        a = np.maximum(s, 0) if power == 2 else np.sqrt(np.maximum(s, 0))
        a = np.minimum(np.maximum(a, low), 1)
        return a, A @ a + soft * x - need, s @ a - (a**power).sum() / power + 0.5 * soft * (x @ x) - need @ x

    a, left, high = look(x)
    for _ in range(rounds):
        if left @ left < 1e-9:
            break
        slope = np.where((a > low) & (a < 1), 1.0 if power == 2 else 0.5 / np.maximum(a, 0.03), 1e-4)
        step = np.linalg.solve((A * slope) @ A.T + eye, left)
        part, down = 1.0, left @ step
        for _ in range(12):
            t = look(x - part * step)
            if t[2] <= high - 1e-4 * part * down + 1e-12:
                break
            part *= 0.4
        x = x - part * step
        a, left, high = t
    return a, x


class Muscles:
    """
    names           of all muscles, left ones first; `biceps_l`
    active          0 to 1, how firm each is
    pull, length    newtons, metres of its meat
    lift            metres every point of the skin rises (points of Shape), along its own normal
    torque, made    what the joints needed and what the muscles gave (WAYS, Nm)
    """

    def __init__(self, character, power=2):
        c, self.power = character, power
        s = self.shape = measure(c)
        self.character = c
        self.dynamics = Dynamics(c)
        self.part = {k: i for i, k in enumerate(SEGMENTS)}
        self.bone = np.array([c.roles[k] for k in SEGMENTS])
        self.find_ears()
        A, B, O, M, pull, fibre, angle, meat, self.names = [], [], [], [], [], [], [], [], []
        lean = self.lean = s.weight * (1 - s.fat_share) / LEAN
        for q, m in (("l", 1), ("r", -1)):
            for name, f, l, w, at, way in TABLE:
                holds = read(way)
                trunk = all(h[0] in TRUNK and not h[1] for h in holds)
                for hold in holds:
                    a, b, o = self.hold(hold, q, m, trunk)
                    A.append(a), B.append(b), O.append(o), M.append(len(self.names))
                self.names.append(f"{name}_{q}")
                pull.append(f * lean), fibre.append(l * s.scale), angle.append(w), meat.append(at)
        self.a, self.b, self.o, self.of = np.array(A), np.array(B), np.array(O), np.array(M)
        self.strong, self.fibre, self.slant, self.meat = map(np.array, (pull, fibre, angle, meat))
        n = self.n = len(self.names)
        self.stretch = np.linalg.norm(self.o, axis=1)
        self.start = np.flatnonzero(np.r_[True, np.diff(self.of) > 0])
        self.end = np.r_[self.start[1:], len(self.of)]
        self.go = np.flatnonzero(np.r_[np.diff(self.of) == 0, False])  # pieces of the way: from this hold to the next
        self.over = np.flatnonzero((self.a != self.b) & (np.r_[False, np.diff(self.of) == 0] & np.r_[np.diff(self.of) == 0, False]))
        end = [SEGMENTS[self.b[i]][:4] for i in self.over]
        self.sheath = np.isin(end, ["foot", "hand", "thig"])
        # which holds move with which joint, and how much
        under = self.dynamics.under[1:]
        # joints x holds. A rope on a wheel pushes through the middle of the wheel: only its far end turns the joint
        t = under[:, self.a].astype(float)
        least = np.minimum.reduceat(t, self.start, axis=1)[:, self.of]
        self.moves = t - least  # what the whole muscle has in common does not turn the joint
        self.way_joint = np.array([JOINTS.index(j) for j, _, _ in WAYS])
        self.way_bone = np.array([self.part[b] for _, b, _ in WAYS])
        self.way_axis = np.array([a for _, _, a in WAYS], float)
        least = [BEHIND.get(k[:-2], 0) for k in self.names]
        self.keeps = np.array([LONG * (v > 0) for v in least])
        bends = lambda way, k: way[0].startswith("thigh") and way[2][0] > 0.9 and way[0][-2:] == k[-2:]
        self.behind = np.array([[v if v and bends(way, k) else -np.inf for k, v in zip(self.names, least)] for way in WAYS])
        # standing: the arms hang, there the fibres have their best length; the skin is measured in the pose of the file
        stand = {f"{r}_{q}": self.hang(q) for q in "lr" for r in ("upper_arm", "forearm", "hand")}
        import nce

        R = nce.motion.spread(c, stand)
        P, _, self.line = self.ways(R, c.places(R))
        self.volume = self.strong / 60e4 * self.fibre  # cross-section x length of the fibres; 60 N/cm2
        self.meat_long = self.line * (self.meat[:, 1] - self.meat[:, 0])
        self.meat_stand = np.maximum(self.meat_long, 0.55 * self.fibre)
        made = np.swapaxes(c.made, 1, 2)
        P, _, line = self.ways(made, c.file_joints)
        self.active, self.folded = np.full(n, TONE), np.zeros(4)
        self.guess = None
        self.length = self.short(line, np.zeros(n))
        self.usual = self.length.copy()
        self.spread_out(P)
        self.pull, self.lift, self.taut = np.zeros(n), np.zeros(len(s.points)), np.zeros(n)
        self.levers = None
        self.relax()

    def relax(self):
        """A character that stands relaxed looks as it was made, whether its arms hang straight or a little bent and on whichever leg it stands.
        So how thick each muscle is in all these ways to stand, and how taut its tendon, is where nothing can be seen of it yet"""
        import nce

        c, J, turn = self.character, self.character.joints, lambda a, k: Rotation.from_rotvec(np.radians(a) * np.eye(3)[k]).as_matrix()
        self.low, self.high, self.calm = np.zeros((3, self.n))
        thick, taut = [], []
        foot = {q: J[c.roles[f"foot_{q}"]] for q in "lr"}
        # degrees: elbow bent, arm ahead, arm out, knee, trunk turned, collar sunk, feet from flat to a heel; weight on the left leg (1), on both (0)
        # or on the right one (-1). So far the ready ways to stand of NeuralMotion go, and the arms a little further
        ways = [(0, 0, 0, 0, 0, 0, 0, 0)]
        ways += [(e, a, o, 4 + 13 * (e > 9), t, e / 4, 0, 0) for e in (0, 20) for a in (-3, 8) for o, t in ((-3, 5), (7, -5))]
        ways += [(14, 0, 4, 8, 0, 0, -20, 0)] + [(e, 3, o, 8, 0, 4, 0, on) for e, o in ((10, 0), (18, 4)) for on in (1, -1)]
        for elbow, ahead, out, knee, twist, sunk, heel, on in ways:
            R = dict(hips=turn(4.5 * on, 2), spine=turn(1.5 * on, 2) @ turn(twist / 2, 1), chest=turn(-2 * on, 2) @ turn(twist, 1))
            R["neck"], R["head"] = R["chest"] @ turn(twist, 1), R["chest"] @ turn(2 * twist, 1)
            for q, m in (("l", 1), ("r", -1)):
                R[f"collar_{q}"] = R["chest"] @ turn(-m * sunk, 2)
                R[f"upper_arm_{q}"] = R["chest"] @ turn(-ahead, 0) @ turn(m * out, 2) @ self.hang(q)
                R[f"forearm_{q}"] = R[f"hand_{q}"] = R["chest"] @ turn(-ahead - elbow, 0) @ turn(m * out, 2) @ self.hang(q)
                bent, toes = knee + 15 * (on == -m), turn(m * 0.3 * elbow, 1)  # toes point outwards up to 6 degrees
                leg = turn(-8.5 * on, 2) @ toes
                R[f"thigh_{q}"], R[f"shin_{q}"], R[f"foot_{q}"] = leg @ turn(-bent / 2, 0), leg @ turn(bent / 2, 0), toes @ turn(heel, 0)
            turns = nce.motion.spread(c, R)
            places = c.places(turns)
            down = min(places[c.roles[f"foot_{q}"], 1] - foot[q][1] for q in "lr")
            self.clear()
            self.step(turns, places - [0, down, 0], 1.0, rests=())
            thick.append(self.length.copy()), taut.append(self.pull / self.strong)
        self.usual = thick[0]
        thick = self.usual / np.array(thick) - 1
        self.low, self.high, self.calm = thick.min(0) - 0.01, thick.max(0) + 0.01, np.max(taut, 0)
        self.clear()

    def clear(self):
        """after a cut: forget how it moved before"""
        self.dynamics.clear()
        self.guess, self.begins = None, True

    @staticmethod
    def hang(q):
        m = 1 if q == "l" else -1
        a = -m * (np.pi / 2 - 0.12)
        return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])

    def find_ears(self):
        s = self.shape
        on = s.points[s.segment == self.part["head"]]
        self.ear = {}
        for q, m in (("l", 1), ("r", -1)):
            x = on[:, 0] * m
            self.ear[q] = on[x > x.max() - 0.012 * s.scale].mean(0) - [m * 0.012 * s.scale, 0, 0]

    def hold(self, hold, q, m, trunk=False):
        """a line of the table -> two parts (the same twice if it is fixed to one) and the place as seen from their joint"""
        a, b, v = hold
        s = self.shape
        J, k = s.joint, s.scale
        side = lambda r: r if r in self.part else f"{r}_{q}"
        out = lambda r: np.array([0, k, 0]) if r in ("upper_arm", "forearm", "hand") else np.array([m * k, 0, 0])
        way = lambda r: (
            np.array([m * k, 0, 0]) if r in ("upper_arm", "forearm", "hand") else np.array([0, k if r in ("neck", "chest", "head") else -k, 0])
        )
        ahead = np.array([0, 0, k])
        if b:
            return self.part[side(a)], self.part[side(b)], way(b) * v[0] + out(b) * v[1] + ahead * v[2]
        i = self.part[side(a)]
        if a in TRUNK:
            p = s.inside(*v)
            p[0] *= m
            # some skeletons bend the trunk high up between the shoulder blades: a rib below that joint goes with the bone below it.
            # Muscles of the arm begin at the shoulder blade and stay with the upper trunk
            if not trunk:
                pass
            elif a == "chest" and p[1] < J["chest"][1] - 0.01 * k:
                i = self.part["spine"]
            elif a == "spine" and p[1] > J["chest"][1] + 0.03 * k:
                i = self.part["chest"]
        elif a == "head":
            p = self.ear[q] + v * [m * k, k, k]
        elif a == "neck":
            p = J["neck"] + v[0] * (J["head"] - J["neck"]) + out(a) * v[1] + ahead * v[2]
        elif a == "hand":
            p = J[side(a)] + way(a) * 0.09 * v[0] + out(a) * v[1] + ahead * v[2]
        elif a == "foot":
            j = J[side(a)]
            toe = J.get(f"toes_{q}", j + [0, 0, 0.13 * k])
            p = j + out(a) * v[1] + ([0, -0.4 * j[1], v[2] * k] if v[0] == 0 else [0, -(j[1] - 0.02 * k) * v[0] + v[2] * k, (toe[2] - j[2]) * v[0]])
        else:
            j = J[side(a)]
            p = j + v[0] * (J[side(NEXT[a])] - j) + out(a) * v[1] + ahead * v[2]
        return i, i, p - J[SEGMENTS[i]]

    # ---- where the muscles are ----
    def ways(self, turns, places):
        """all holds in the room, the pull of a whole newton on each, and how long every way is"""
        R, at = turns[self.bone], places[self.bone]
        o = 0.5 * (np.einsum("nab,nb->na", R[self.a], self.o) + np.einsum("nab,nb->na", R[self.b], self.o))
        self.bent = np.minimum(np.linalg.norm(o[self.over], axis=1) / self.stretch[self.over], 1)
        P = at[self.b] + o
        i = self.over
        r = self.stretch[i]
        half = np.maximum(self.bent, 0.42)  # cosine of half the angle of the joint
        # Round the outside of a bend a muscle lies like a rope on a wheel: its two straight pieces meet further out. On the inside it goes the short way; at hip, ankle and wrist sheaths hold it down
        way = o[i] / np.maximum(np.linalg.norm(o[i], axis=1), 1e-9)[:, None]
        a, d = P[i - 1] - at[self.b[i]], P[i + 1] - P[i - 1]
        a1, d1 = a - way * (a * way).sum(1, keepdims=True), d - way * (d * way).sum(1, keepdims=True)
        where = -(a1 * d1).sum(1) / np.maximum((d1 * d1).sum(1), 1e-9)
        t = np.clip(where, 0, 1)
        short = ((a + t[:, None] * d) * way).sum(1)
        inside = short > r
        wheel = way * np.where(inside, np.where(self.sheath, np.minimum(short, 1.3 * r), r), r / half)[:, None]
        # off the wheel: straight from hold to hold. In a deep bend both holds can even lie on one side of its middle line
        low = np.minimum((a * way).sum(1), ((a + d) * way).sum(1))
        aside = np.maximum(ramp(where, 0.8, 1), 1 - ramp(where, 0, 0.2)) * ramp(low, 0.2 * r, 0.8 * r) * ramp(-self.bent, -0.85, -0.6)
        free = np.where(self.sheath, 0, np.maximum(ramp(short, r, 1.3 * r), aside))[:, None]
        P[i] = at[self.b[i]] + wheel + free * (a + np.clip(t, 0.03, 0.97)[:, None] * d - wheel)
        less = np.where(
            inside, 0, 2 * r * (np.sqrt(1 - half**2) / half - np.arccos(half))
        )  # the rope lies on the wheel, it does not go to the corner
        lies = np.where(inside, 0, 1 - free[:, 0])  # how far a real corner of the rope: from here to there it lies on the wheel, whose top is so far within
        self.touch, self.within = np.zeros(len(P)), np.zeros((len(P), 3))
        self.touch[i] = lies * r * np.sqrt(1 - half**2) / half
        self.within[i] = -way * (lies * r * (1 / half - 1))[:, None]
        d = P[self.go + 1] - P[self.go]
        long = np.linalg.norm(d, axis=1)
        d /= np.maximum(long, 1e-9)[:, None]
        f = np.zeros_like(P)
        f[self.go] += d
        f[self.go + 1] -= d
        return P, f, np.bincount(self.of[self.go], long, self.n) - np.bincount(self.of[i], less, self.n)

    def lever(self, turns, places, P, f):
        """metres: how much every way of turning gets from a newton in every muscle (WAYS x muscles)"""
        at = self.dynamics.centres(turns[self.bone], places[self.bone])[1:]
        T = np.cross(P, f)
        # torque about joint j = sum of moves[j, i] (P_i x f_i) - joint x sum of moves[j, i] f_i
        w = self.way_axis
        w = np.einsum("nab,nb->na", turns[self.bone][self.way_bone], w)
        j = self.way_joint
        each = w @ T.T - np.cross(w, at[j]) @ f.T  # w . (P x f) - w . (joint x f)
        L = np.add.reduceat(each * self.moves[j], self.start, axis=1)
        return np.maximum(L, self.behind), w

    def at_length(self, long):
        """so much of its strength a muscle has at a length: far from its best one it is weaker"""
        return np.maximum(np.exp(-(((long - 1) / 0.55) ** 2)) * np.cos(self.slant), self.keeps)

    def short(self, line, tight):
        """how long the meat is: its tendons keep their length, but give a little when pulled"""
        cord = np.maximum(self.line - self.meat_long, 0)
        long = self.meat_stand + (line - self.line) - GIVE * cord * np.sqrt(tight)
        long = long / self.meat_stand - 1
        return self.meat_stand * (1 + 0.5 * np.tanh(long / 0.5))  # softly: never shorter than half, never longer than one and a half

    # ---- once a picture ----
    def step(self, turns, places, dt, effort=None, torque=None, extra=None, rests=None):
        """effort: {role: 0..1} from an engine that knows more (pushes, loads): the muscles round these joints get at least so firm.
        torque: of every joint, if somebody else worked it out. extra: {muscle without side: activation}, as for heavy breathing
        rests: the parts that lie on something, see Dynamics.step"""
        if torque is None:
            torque = self.dynamics.step(turns, places, dt, rests)
            if self.dynamics.leapt:
                self.guess, self.begins = None, True
            if effort and self.dynamics.rests:
                held = dict(zip(JOINTS, self.dynamics.held))
                effort = {j: v * (1 - held.get(j, 0)) for j, v in effort.items()}
        P, f, line = self.ways(turns, places)
        # 0 to 1 for elbows and knees, from half bent to a right angle and a little more
        limb = lambda r: (
            turns[self.bone[self.part[r]]] @ np.array([0, -1.0, 0] if r[:4] in ("shin", "thig") else [1.0 if r[-1] == "l" else -1.0, 0, 0])
        )
        self.folded = np.array([ramp(-(limb(r) @ limb(ABOVE[r])), -0.75, 0.1) for r, _ in self.bends])
        L, w = self.lever(turns, places, P, f)
        need = np.einsum("na,na->n", w, torque[self.way_joint])
        long = 1 + (line - self.line) / np.maximum(self.meat_stand, self.fibre)
        good = self.at_length(long)
        A = L * (self.strong * good)
        size = np.maximum(np.abs(A).sum(1) * 0.3, 1.0)
        low = self.across(A, need, size)
        if extra:
            for k, v in extra.items():
                for q in "lr":
                    i = self.names.index(f"{k}_{q}")
                    low[i] = max(low[i], v)
        if effort:
            low = np.maximum(low, self.asked(effort, A, size))
        low = np.minimum(low, 0.9)
        slack = self.dynamics.rests * TONE * A.sum(1)  # in somebody who rests, ligaments hold against the tone, not the weaker muscle across
        a, self.guess = share(A / size[:, None], (need + slack) / size, low, self.power, guess=self.guess)
        k = np.where(a > self.active, 1 - np.exp(-dt / RISE), 1 - np.exp(-dt / FALL))
        self.active = self.active + (1 if self.begins else k) * (a - self.active)  # at a cut they are as tense already as they have to be
        self.asked_for, self.torque, self.made, self.levers, self.holds = a, need, A @ a, L, P
        self.pull = self.active * self.strong * good
        taut = np.maximum(self.pull / self.strong - self.calm - SLACK, 0)
        self.taut = self.taut + (1 if self.begins else 1 - np.exp(-dt / EASES)) * (taut - self.taut)
        self.begins = False
        self.length = self.short(line, np.clip(self.pull / self.strong, 0, 1))
        self.lift = self.skin()
        return self.lift

    def across(self, A, need, size):
        """those across from the working muscles hold a little against them, in every joint at most a seventh of what it needs"""
        load = np.clip(need / size, -1, 1)
        q = np.maximum(-(A / size[:, None]).T @ load, 0)
        more = np.clip(AGAINST * q / max(q.max(), 1e-9) * min(1.0, float(np.abs(load).max()) * 2), 0, 0.2)
        B = np.abs(A)
        fits = np.minimum(1, (0.15 * np.abs(need) + 0.2) / np.maximum(B @ more, 1e-9))
        return TONE + more * np.where(B > 0.02 * size[:, None], fits[:, None], 1).min(0)

    def asked(self, effort, A, size):
        """an engine says how hard a joint works; if that is more than the movement explains, everything around the joint tightens"""
        out = np.zeros(self.n)
        for j, v in effort.items():
            if v > 0.02 and (j in JOINTS):
                rows = self.way_joint == JOINTS.index(j)
                if not rows.any():
                    continue
                part = np.abs(A[rows] / size[rows, None]).max(0)
                out = np.maximum(out, 0.45 * min(float(v), 1.0) * ramp(part, 0.02, 0.15))
        return out

    # ---- thickness and skin ----
    def area(self):
        """square metres in the middle of the meat now, and in relaxed standing"""
        return self.volume / self.length, self.volume / self.usual

    def skin(self):
        now, then = self.area()
        more = now / then - 1
        beyond = more - np.clip(more, self.low, self.high)
        far = np.abs(beyond)
        up = self.thick @ (then * np.where(far < 2 * SOFTLY, beyond * far / (4 * SOFTLY), beyond - np.sign(beyond) * SOFTLY))
        up += self.round @ (1 - np.exp(-self.taut / SOON))
        up = np.where(up > 0, 0.015 * np.tanh(up / 0.015), 0.008 * np.tanh(up / 0.015))  # where a muscle gets thin its neighbours move in
        f = np.maximum((self.pull / self.strong - self.calm)[self.cord_of] - SLACK, 0)
        up = up + self.cords @ (1.25 * f / (f + 0.25))
        return up * (1 - (self.fold * self.folded).max(1))

    def spread_out(self, P):
        """how the skin follows, worked out once in the pose of the file. What a muscle gains in thickness the skin above gains in room: exactly
        the same volume. A muscle that pulls also gets rounder, even if it stays as long as it is: thicker in its middle, and thinner at its edges
        and ends. The deeper the muscle lies, the wider and flatter all that becomes, so fat hides it"""
        s = self.shape
        x, n, area = s.file_points, s.file_normal, s.area
        rows, cols, vals, rounder = [], [], [], []
        full = self.short(self.line, np.zeros(self.n)) / self.short(self.line, np.ones(self.n)) - 1  # thicker by its tendons giving way
        ring = (np.arange(RINGS) + 0.5) / RINGS
        bulge = 1.5 * (1 - (2 * ring - 1) ** 2)
        bulge /= bulge.mean()  # thicker in the middle, but the whole is the same
        near = {k: {k, ABOVE.get(k), *(j for j in SEGMENTS if ABOVE.get(j) == k)} for k in SEGMENTS}
        name = np.array(SEGMENTS)
        self.axis = np.zeros((self.n, RINGS, 3))
        for m in range(self.n):
            p = P[self.start[m] : self.end[m]]
            at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            spots = (self.meat[m, 0] + ring * (self.meat[m, 1] - self.meat[m, 0])) * at[-1]
            axis = np.stack([np.interp(spots, at, p[:, k]) for k in range(3)], 1)
            self.axis[m] = axis
            parts = {name[i] for h in range(self.start[m], self.end[m]) for i in (self.a[h], self.b[h])}
            on = np.flatnonzero(np.isin(name[s.segment], list(set().union(*(near[k] for k in parts)) - {None})))
            long = self.usual[m] / RINGS
            thick = np.sqrt(self.volume[m] / self.usual[m] / np.pi)
            known = self.names[m][:-2] in THICK
            if known:
                rest, tense = 1e-3 * np.array(THICK[self.names[m][:-2]]) * np.sqrt(self.lean)
                broad = 2 * thick**2 / rest  # half its breadth
                more = tense - rest - rest * full[m]
            middle, rim, shows = *np.zeros((2, len(on))), 0.0
            way = np.gradient(axis, axis=0)
            way /= np.linalg.norm(way, axis=1, keepdims=True)
            for k in range(RINGS):
                d = x[on] - axis[k]
                t = d @ way[k]
                d -= t[:, None] * way[k]
                far = np.linalg.norm(d, axis=1)
                up = np.maximum((d * n[on]).sum(1) / np.maximum(far, 1e-6), 0) ** 2
                close = np.abs(t) < 1.5 * long + 0.04
                if not (close & (up > 0.3)).any():
                    continue
                deep = max(far[close & (up > 0.3)].min(), 0.004)
                wide = max(0.75 * deep + 0.6 * thick, 0.018)  # flat muscles and those nobody measured: at least so broad
                if known:  # a layer of soft tissue shows what moves below it as if through a blur as wide as the layer is thick
                    nearest = on[close & (up > 0.3)][far[close & (up > 0.3)].argmin()]
                    wide = max(np.hypot(broad / 2, max(deep - rest / 2, s.fat[nearest])), NET)
                side, ends = np.maximum(far**2 - deep**2, 0) / (2 * wide**2), 0.5 * (t / max(0.8 * long, 0.016)) ** 2
                g = up * np.exp(-side - ends)
                g[(g < 0.02 * g.max()) | ~close] = 0
                total = (g * area[on]).sum()
                i = np.flatnonzero(g)
                rows.append(on[i]), cols.append(np.full(len(i), m * RINGS + k)), vals.append(g[i] * bulge[k] * long / total)
                if known and more > 0:
                    middle += bulge[k] * up * np.exp(-side - ends)
                    rim += bulge[k] * up * np.exp(-side / ASIDE**2 - ends / BEYOND**2)
                    shows = max(shows, min(1.25 * broad / 2 / wide, 1))  # a bell as broad as an arch, with as much below it, is a quarter higher
            if middle.any():
                shape = middle - rim * (middle @ area[on]) / (rim @ area[on])  # what the middle gains comes from round it
                shape *= more * shows / shape.max()
                shape[np.abs(shape) < 3e-5] = 0
                room = shape * area[on]
                shape[shape < 0] *= room[room > 0].sum() / -room[room < 0].sum()
                i = np.flatnonzero(shape)
                rounder.append((on[i], np.full(len(i), m), shape[i]))
        size = (len(x), self.n * RINGS)
        self.map = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), size)
        rows, cols, vals = map(np.concatenate, zip(*rounder))
        self.round = csr_matrix((vals, (rows, cols)), (len(x), self.n))  # metres at full pull
        # how much each muscle has to say about the firmness below a point of the skin
        one = csr_matrix((np.ones(self.n * RINGS), (np.arange(self.n * RINGS), np.repeat(np.arange(self.n), RINGS))), (self.n * RINGS, self.n))
        T = self.thick = csr_matrix(self.map @ one)  # metres for every square metre a muscle gets thicker; its rings all do the same
        self.firmness = csr_matrix(T.multiply(1 / np.maximum(np.asarray(T.sum(1)), 1e-9)))
        # the insides of elbows and knees. A muscle that gets short draws its meat away from them, and what is left has no room between the two limbs
        self.bends = [(f"{r}_{q}", way) for q in "lr" for r, way in (("forearm", 1), ("shin", -1))]
        self.fold = np.zeros((len(x), len(self.bends)))
        for k, (r, way) in enumerate(self.bends):
            up, side = ABOVE[r], np.array([0, 0, way])
            along = s.joint[NEXT[r[:-2]] + r[-2:]] - s.joint[up]
            on = np.isin(name[s.segment], [r, up])
            t = (s.points - s.joint[r]) @ along / np.linalg.norm(along)
            self.fold[:, k] = on * np.exp(-0.5 * (t / (CROOK * s.scale)) ** 2) * ramp(s.normal @ side, -0.3, 0.5)
        self.fold[self.fold < 0.02] = 0
        # cords
        rows, cols, vals, self.cord_of, self.cord_name = [], [], [], [], []
        for q in "lr":
            for name_, h0, h1, wide, place in CORDS:
                m = self.names.index(f"{name_}_{q}")
                p = P[self.start[m] + h0 : self.start[m] + h1 + 1]
                parts = {name[i] for h in range(self.start[m] + h0, self.start[m] + h1 + 1) for i in (self.a[h], self.b[h])}
                on = np.flatnonzero(np.isin(name[s.segment], list(parts)))
                line = np.concatenate([a + (b - a) * np.linspace(0, 1, 24)[:, None] for a, b in zip(p, p[1:])])
                d = x[on][:, None] - line[None]
                far = np.linalg.norm(d, axis=2)
                i = far.argmin(1)
                r = far[np.arange(len(on)), i]
                up = (d[np.arange(len(on)), i] * n[on]).sum(1) / np.maximum(r, 1e-6)
                t = i / (len(line) - 1)
                side = np.sqrt(np.maximum(r**2 * (1 - up**2), 0))  # beside the cord, along the skin
                wide *= s.scale
                h = (
                    wide
                    * np.exp(-0.5 * (side / (1.1 * wide)) ** 2)
                    * (up > 0.35)
                    * ramp(t, 0.02, 0.3)
                    * (1 - ramp(t, 0.8, 1.0))
                    * (r < 0.045 * s.scale)
                )
                h *= 0.75 * np.exp(-s.fat[on] / 0.005)
                k = np.flatnonzero(h > 1e-5)
                rows.append(on[k]), cols.append(np.full(len(k), len(self.cord_of))), vals.append(h[k])
                self.cord_of.append(m), self.cord_name.append(f"{place}_{q}")
        self.cords = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (len(x), len(self.cord_of)))
        self.cord_of = np.array(self.cord_of)

    def firm(self):
        """0 to 1 for every point of the skin: how tense the muscles below are, beyond what relaxed standing takes"""
        return self.firmness @ self.taut

    def mesh(self, m, sides=10, rings=14):
        """the meat of one muscle as a closed body, where it is now -> points, faces. Its volume stays the same however short it gets"""
        p = self.holds[self.start[m] : self.end[m]]
        at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        s = np.linspace(0, 1, rings + 1)
        mid = 0.5 * (self.meat[m, 0] + self.meat[m, 1]) * at[-1]
        spots = np.clip(mid + (s - 0.5) * self.length[m], 0, at[-1])
        axis = np.stack([np.interp(spots, at, p[:, k]) for k in range(3)], 1)
        way = np.gradient(axis, axis=0)
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        side = np.cross(way, [0.3, 0.2, 0.93])
        side /= np.linalg.norm(side, axis=1, keepdims=True)
        other = np.cross(way, side)
        wide = np.sqrt(np.maximum(1 - (2 * s - 1) ** 2, 0))
        a = np.arange(sides) * 2 * np.pi / sides
        ring = lambda r: np.concatenate(
            [axis[k] + r * wide[k] * (np.cos(a)[:, None] * side[k] + np.sin(a)[:, None] * other[k]) for k in range(1, rings)]
        )
        i = np.arange(sides)
        j = (i + 1) % sides
        F = [np.c_[k * sides + i, k * sides + j, (k + 1) * sides + j] for k in range(rings - 2)]
        F += [np.c_[k * sides + i, (k + 1) * sides + j, (k + 1) * sides + i] for k in range(rings - 2)]
        n, last = sides * (rings - 1), (rings - 2) * sides
        F += [np.c_[np.full(sides, n), j, i], np.c_[np.full(sides, n + 1), last + i, last + j]]
        F = np.concatenate(F)
        # as thick as the volume asks for, bends included
        from .shape import volume

        build = lambda r: np.concatenate((ring(r), axis[:1], axis[-1:]))
        one = volume(build(0.01), F)
        if one < 0:
            F, one = F[:, ::-1], -one
        return build(0.01 * np.sqrt(self.volume[m] / one)), F
