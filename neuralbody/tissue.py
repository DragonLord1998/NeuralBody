"""Soft tissue in time: how flesh follows the bones, learned from the slow simulation. Needs numpy only (scipy for the start).

Every point of the soft layer is a spring with its own swing and loss, solved exactly, so nothing can blow up. On top of that a small network
can look at the last three moments of a point and of its neighbours, near ones and, over a coarser net, far ones, and correct the spring. It sees
everything in axes of the skin and in units of what the place gives way under its own weight, so that one network serves bodies of any build.
How near springs and network come to the simulation, and which of them is used, stands in the README.

    t = Tissue(character)                 or use=("belly", "thighs"), softer={"chest": 1.3}
    offset = t.step(matrices, dt)         metres for every point of the closed skin, in the axes of the file

It always goes 60 steps a second, whatever the pictures do. How it is trained: train/train.py"""

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .layer import APART, FAT_FIRM, USUAL, Layer, square
from .shape import ramp

STEP, G, HEAVY = 1 / 60, 9.81, 1000.0
COARSE = 0.036  # metres between the points of the coarse net
STATIC = 9  # numbers that say what a place is like
SEEN = 21  # numbers that say how it moves
WEIGHTS = Path(__file__).with_name("tissue.npz")  # the network
SPRINGS = Path(__file__).with_name("springs.npz")  # the best springs without a network
NETWORK = True  # what is used if nobody asks for anything else
# metres over which the skin above the points is evened out, or faces turn over in a jump: where flesh is firm, and where it hangs.
# In between by how far a place gives way under its own weight, from 12 to 30 mm. Firm flesh evened out so widely would move too little
EVEN, LOOSE, HANGS = 0.020, 0.050, (0.012, 0.030)
MANY = 8  # steps for one picture at most
ROUNDS, PART = 20, 0.4  # to find where it hangs still; with a larger part of the way it would shoot past
# ways to be turned, and how much each counts, for the springs alone to hang as the network does: upright, head down, on both sides, back and belly
WAYS = ((0, -1, 0), 4), ((0, 1, 0), 1), ((1, 0, 0), 1), ((-1, 0, 0), 1), ((0, 0, 1), 1), ((0, 0, -1), 1)
KNOWS = 2.0  # g; no pull in these is larger, so in a jump the difference to the network stays as it is there
TENSED = 1.2  # a muscle that pulls as hard as it can is so much firmer than at rest, on top of 1
SOFTEST = 1.9  # times softer than the table, beyond that `soften` leaves a place as it is; the network was trained up to 1.7


class Net:
    """what the points of a layer have to do with each other, as thin matrices; the same for training and use"""

    def __init__(self, layer):
        l = self.layer = layer
        n = self.n = len(l.points)
        self.near = self.between(l.points, l.frame_now(), l.near)
        self.most = (0.03 + l.depth[:, None]).astype(np.float32)  # metres; no place can go farther than its flesh is deep
        # a coarse net above
        order, free, take = np.random.default_rng(1).permutation(n), np.ones(n, bool), []
        tree = cKDTree(np.c_[l.points + [1, 0, 0] * (l.side[:, None] * 0.5), 0.02 * l.normal])  # left and right far apart
        ball = tree.query_ball_point(tree.data, COARSE)
        for i in order:
            if free[i]:
                take.append(i)
                free[ball[i]] = False
        t = self.take = np.sort(take)
        top = cKDTree(tree.data[t])
        k = min(3, len(t))
        d, i = top.query(tree.data, k)
        d, i = d.reshape(n, k), i.reshape(n, k)
        w = np.exp(-((d / (0.6 * COARSE)) ** 2)) + 1e-9
        w /= w.sum(1, keepdims=True)
        up = sp.csr_matrix((w.ravel(), (np.repeat(np.arange(n), k), i.ravel())), (n, len(t)))
        down = sp.diags(1 / np.maximum(np.asarray(up.sum(0)).ravel(), 1e-9)) @ up.T
        self.up, self.down = up.astype(np.float32).tocsr(), down.astype(np.float32).tocsr()
        k = min(7, len(t))
        _, i = top.query(top.data, k)
        near = i[:, 1:] if k > 1 else np.zeros((len(t), 1), int)
        self.far = self.between(l.points[t], l.frame_now()[t], near)

    @staticmethod
    def between(x, frame, near):
        """a matrix with three rows for each point: the mean of the neighbours, and how a value changes along and across"""
        n, k = near.shape
        d = np.einsum("nab,nka->nkb", frame, x[near] - x[:, None])[:, :, :2]
        size = np.sqrt((d**2).sum(2).mean()) + 1e-9
        v = np.stack((np.full((n, k), 1 / k), d[:, :, 0] / size / k, d[:, :, 1] / size / k), 1)
        rows = np.arange(3 * n).reshape(n, 3, 1).repeat(k, 2)
        return sp.csr_matrix((v.ravel().astype(np.float32), (rows.ravel(), near[:, None].repeat(3, 1).ravel())), (3 * n, n))

    def static(self, firmer):
        """what each place is like, and a first guess of how fast it swings (radians a second) if it hung alone"""
        l = self.layer
        firm = l.firm * firmer
        fat, meat = l.fat, np.maximum(l.depth - l.fat, 1e-3)
        slow = np.sqrt(HEAVY) * (fat / np.sqrt(FAT_FIRM * firmer) + meat / np.sqrt(firm))  # seconds a wave needs to the bone
        own = np.pi / 2 / slow
        around, across = (self.near @ l.soft).reshape(-1, 3)[:, :2].T
        s = [np.log(own / 40), 25 * l.depth - 1, 100 * fat - 1, np.log(firm / 2500), l.soft, 4 * (around - l.soft)]
        s += [100 * ((self.near @ l.depth)[::3] - l.depth), 4 * across, np.full(self.n, 4 * (l.shape.scale - 1))]
        s = np.stack(s, 1)
        return s.astype(np.float32), own.astype(np.float32)


def springs(own, tune, xp=np):
    """a spring that is let go for one step, exactly: next = a x now + b x before + c x load. tune: n x 6, corrections of swing and loss for each axis"""
    w = own[:, None] * xp.exp(1.2 * xp.tanh(tune[:, :3]))
    z = 0.32 * xp.exp(1.1 * xp.tanh(tune[:, 3:]))  # part of the critical loss
    e = xp.exp(-z * w * STEP)
    a = 2 * e * xp.cos(w * STEP * xp.sqrt(1 - z * z))
    b = -e * e
    return a, b, (1 - a - b) * G / (w * w)


def ways(most, carried=0.0, softer=1.0):
    """how far flesh swings freely, and how far at all, as parts of its depth. carried: 0 for bare skin, 1 for a suit or sports underwear, which gets
    firmer the more it is stretched; what is made softer may go farther"""
    more = np.minimum(1.5, softer)
    return np.minimum(0.5, (0.5 - 0.3 * carried) * more) * most, np.minimum(1.0, (1 - 0.55 * carried) * more) * most


def held(u, most, xp=np, free=None):
    """free up to half of the way it can go, or up to `free`, then more and more slowly, in whatever direction"""
    free = 0.5 * most if free is None else free
    far = xp.sqrt((u * u).sum(1, keepdims=True) + 1e-18)
    over = far - free
    return u if over.max() <= 0 else xp.where(over > 0, u * (free + (most - free) * xp.tanh(over / (most - free))) / far, u)


def before_held(u, most, free=None):
    """what `held` made this of"""
    free = 0.5 * most if free is None else free
    far = np.sqrt((u * u).sum(1, keepdims=True) + 1e-18)
    over = far - free
    return np.where(over > 0, u * (free + (most - free) * np.arctanh(np.clip(over / (most - free), 0, 0.999))) / far, u)


def firmer(muscle, pull):
    """how many times firmer a place is with a tensed muscle below it. Only the muscle gets firm, not the fat or the gland above it.
    muscle: Layer.muscle. pull: 0..1, Muscles.firm"""
    return 1 / (1 - muscle + muscle / (1 + TENSED * pull))


class Anchors:
    """where the points would be on stiff flesh, their axes in the room, and what pulls at them there"""

    def __init__(self, layer, hold):
        n, k = layer.bones.shape
        many = len(layer.shape.character.parent)
        self.w = sp.csr_matrix((layer.weights.ravel(), (np.repeat(np.arange(n), k), layer.bones.ravel())), (n, many))
        self.x = np.c_[layer.file_points, np.ones(n)]
        self.frame = layer.frame
        self.hold = (hold[:, None] * layer.frame[:, 1]).astype(np.float32)  # what it bears of its weight in the file

    def at(self, matrices):
        m = (self.w @ matrices.reshape(-1, 12)).reshape(-1, 3, 4)
        x = (m @ self.x[:, :, None])[:, :, 0]
        return x, (square(m[:, :, :3]) @ self.frame).astype(np.float32)

    def load(self, axes, speeding):
        """in g, in the axes of the skin; speeding: metres per second squared, in the room"""
        pull = (speeding / -G).astype(np.float32)
        pull[:, 1] -= 1
        return (pull[:, None] @ axes)[:, 0] + self.hold


class Tissue:
    """
    step(matrices, dt)    matrices: those of Character.matrices (J x 3 x 4, or J x 12) -> metres for every closed point of the skin
    moved                 the same for the points of the layer, in the file's axes
    tense(times)          how many times firmer than at rest each point is just now (tensed muscles), see `firmer`
    soften(times)         all of it so many times softer than for this body, or firmer (below 1); it then also hangs lower or higher
    clear()               forget the past, after a cut
    apart                 metres between the points: 0.020 instead of 0.0105 needs about a quarter of the time and is a little less exact
    bears                 how hard a movement may pull at most, in g; None: as hard as it does. For bones that jump from one picture to the next, as in
                          a rough recording or a hard cut in a game: up to half of it nothing changes, more is held back. Good movements need none,
                          and flesh that is held back moves too little: with 2 g four fifths of the way in a jump, with 8 g all of it
    carried               how much of it is carried by what somebody wears: 1, a suit or sports underwear, which holds flesh back the more the farther
                          it swings; 0, nothing. Small movements and hanging still are the same with both, see `ways`
    settle(load)          where it hangs still under a pull, in g and in the axes of the skin
    network               False: every point is only a spring of its own, as good as springs can be, and quicker; True: the network corrects them.
                          Both hang at the same place at rest: the springs alone are pulled a little otherwise, see `follow`
    """

    def __init__(self, character, use=USUAL, softer=None, weights=None, network=NETWORK, layer=None, firmer=1.0, apart=APART, bears=None, carried=1.0):
        self.bears, self.carried = bears, carried
        self.layer = layer or Layer(character, use=use, softer=softer, apart=apart)
        self.net = Net(self.layer)
        usual = weights is None
        weights = (WEIGHTS if network else SPRINGS) if usual else weights
        self.w = {k: v.astype(np.float32) for k, v in (weights if isinstance(weights, dict) else np.load(weights)).items()}
        self.network = network
        self.firmer = firmer
        self.hold = np.broadcast_to(np.asarray(firmer, float), (self.net.n,)) / self.layer.softer
        self.anchors, self.softness, self.tensed = Anchors(self.layer, self.hold), 1.0, 1.0
        self.frame = self.layer.frame.astype(np.float32)
        gives = G / np.ravel(self.net.static(self.hold)[1]) ** 2
        self.lay = self.layer.spread(EVEN + (LOOSE - EVEN) * ramp(gives, *HANGS))
        self.other = None  # the pull that the springs alone need, if not simply the pull there is
        self.tense(1.0)
        self.clear()
        if usual and not network and NETWORK:
            self.other = self.follow(Tissue(None, layer=self.layer, firmer=firmer, carried=carried))

    def clear(self):
        self.u = [np.zeros((self.net.n, 3), np.float32)] * 3
        self.f = [np.zeros((self.net.n, 3), np.float32)] * 3
        self.was, self.wait, self.last = [], 0.0, None

    def soften(self, times):
        """a place that hangs already is not made much softer: a suit would hold it"""
        self.softness = float(times)
        self.anchors.hold = ((self.hold / self.softer())[:, None] * self.layer.frame[:, 1]).astype(np.float32)
        self.tense(self.tensed)

    def softer(self):
        return np.minimum(self.softness, np.maximum(1.0, SOFTEST * self.hold))

    def ways(self):
        return [w.astype(np.float32) for w in ways(self.net.most, self.carried, self.softer()[:, None])]  # 64 bits would slow the network down

    def tense(self, times):
        self.tensed = times
        firmer = self.hold * times / self.softer()
        static, own = self.net.static(firmer)
        w = self.w
        self.a, self.b, self.c = (v.astype(np.float32) for v in springs(own, _tune(static, w)))
        self.size = self.c.mean(1, keepdims=True) / (1 - self.a - self.b).mean(1, keepdims=True)  # what 1 g moves it by
        self.still = 0.0
        if self.network:
            self.known = static @ w["static"] + w["start"]
            self.still = self.correct(np.zeros((self.net.n, SEEN), np.float32))

    def correct(self, seen):
        w, n = self.w, self.net
        h = np.maximum(seen @ w["seen"] + self.known, 0)
        c = n.down @ h
        for k in ("far1", "far2"):
            c = c + np.maximum(np.concatenate((c, (n.far @ c).reshape(len(c), -1)), 1) @ w[k] + w[k + "_start"], 0)
        h = np.maximum(np.concatenate((h, (n.near @ h).reshape(len(h), -1), n.up @ c), 1) @ w["near"] + w["near_start"], 0)
        return h @ w["out"]

    def follow(self, t):
        """How springs alone have to be pulled to hang where t hangs, a Tissue with the network on the same layer: (points x 3 x 4), what has to be
        added to the pull, for each part of it and for a 1, in the axes of the skin. Nothing is learned here: it is the best fit to where t comes to
        rest in six ways to be turned"""
        kept, (free, most) = (t.u, t.f), t.ways()
        pulls, wants = [], []
        for way, much in WAYS:
            load = (np.array(way, np.float32) @ self.frame + t.anchors.hold).astype(np.float32)
            u = t.settle(load)
            want = (before_held(u, most, free) - (self.a + self.b) * u) / self.c
            pulls.append(np.sqrt(much) * np.c_[load, np.ones(len(u))]), wants.append(np.sqrt(much) * (want - load))
        t.u, t.f = kept
        A, B = np.stack(pulls, 1), np.stack(wants, 1)
        less = np.diag([0.1, 0.1, 0.1, 1e-4])  # no more than is needed: six ways say little about a pull of many g
        more = np.linalg.solve(A.transpose(0, 2, 1) @ A + less, A.transpose(0, 2, 1) @ B).transpose(0, 2, 1)
        return more.astype(np.float32)

    def settle(self, load):
        self.f = [load] * 3
        stiff, most = 1 - self.a - self.b, 0.98 * self.net.most
        u, part, far = np.clip(self.pulled(load) / stiff, -most, most), PART, np.inf
        for _ in range(ROUNDS):
            self.u = [u] * 3
            self.advance(load)
            go = part * (self.u[0] - u) / stiff  # so far the spring would go in the end, if nothing round it changed
            if np.abs(go).max() > far:
                part, go = part / 2, go / 2
            far = np.abs(go).max()
            u = np.clip(u + go, -most, most).astype(np.float32)
        self.u, self.f = [u] * 3, [load] * 3
        return u

    def pulled(self, load):
        """how far a pull moves the springs in one step"""
        if self.other is None:
            return self.c * load
        less = np.minimum(1, KNOWS / np.sqrt((load**2).sum(1, keepdims=True) + 1e-18))
        return self.c * (load + (self.other[:, :, :3] @ (less * load)[:, :, None])[:, :, 0] + self.other[:, :, 3])

    def advance(self, load):
        """one step of 1/60 s; load in g, in the axes of the skin"""
        u, f = self.u, self.f
        f = [load, f[0], f[1]]
        base = self.a * u[0] + self.b * u[1] + self.pulled(load)
        new = base
        if self.network:
            z = self.size
            seen = np.concatenate((u[0] / z, (u[0] - u[1]) / z, (u[1] - u[2]) / z, (base - u[0]) / z, *f), 1)
            new = base + (self.correct(seen) - self.still) * z
        free, most = self.ways()
        new = held(new, most, free=free)
        self.u, self.f = [new, u[0], u[1]], f

    def step(self, matrices, dt):
        m = np.asarray(matrices, float).reshape(-1, 3, 4)
        x, R = self.anchors.at(m)
        if self.last is None or np.abs(x - self.last[0]).max() > 1.2:  # the first picture, or a cut: hang still
            self.clear()
            self.was, self.last = [x, x], (x, R)
            self.settle(self.anchors.load(R, 0 * x))
            self.past = x
            return self.out()
        x0, R0 = self.last
        before = self.past  # the picture before the last, for a round curve through three pictures
        self.wait += dt
        many, slow = int(self.wait / STEP + 1e-6), 1.0
        if many > MANY:  # too long a pause: fewer steps for the same way, so they count as slower
            many, slow, self.wait = MANY, (MANY * STEP / dt) ** 2, MANY * STEP
        for k in range(many):
            t = 1 - (self.wait - (k + 1) * STEP) / (dt if slow == 1 else MANY * STEP)  # 0: last picture, 1: this one
            t = min(max(t, 0.0), 1.0)
            at = x0 + t * (x - x0) + 0.5 * t * (t - 1) * (x - 2 * x0 + before)
            turn = R0 + t * (R - R0)
            a = (at - 2 * self.was[0] + self.was[1]) * (slow / STEP**2)
            self.was = [at, self.was[0]]
            self.advance(self.anchors.load(turn, self.held(a)))
        self.wait = max(self.wait - many * STEP, 0.0)
        self.last, self.past = (x, R), x0
        return self.out()

    def held(self, a):
        if not self.bears:
            return a
        much, half = np.maximum(np.linalg.norm(a, axis=1, keepdims=True) / G, 1e-9), self.bears / 2
        return a * np.where(much > half, half * (1 + np.tanh((much - half) / half)) / much, 1)

    def arrays(self):
        """what js/tissue.js needs of this character. It tunes the springs by itself, so that a page can make the flesh softer or firmer"""
        n, w, s = self.net, self.w, self.layer.shape
        like, own = n.static(self.hold)
        a = dict(like=like, own=own, soft=1 / self.hold, most=n.most[:, 0], x=self.layer.file_points, frame=small(self.frame))
        tunes = ("tune1", "tune1_start", "tune2", "tune2_start")
        alone = Tissue(None, layer=self.layer, firmer=self.firmer, network=False, weights=SPRINGS) if self.network else self
        a |= {f"alone_{k}": alone.w[k] for k in tunes}  # for a device that is too slow for the network
        other = alone.follow(self) if self.network else self.other
        if other is not None:
            a["other"] = small(other)
        # the closed points in the order in which the file has them first: numbers that hardly jump take less room
        order = np.argsort(s.first)
        a["one"] = np.argsort(order)[s.one]
        thin = dict(bones=self.anchors.w, lay=self.lay[order])
        if self.network:
            a |= {k: w[k] for k in (*tunes, "static", "start")}
            a |= {f"w_{k}": w[k] for k in ("seen", "far1", "far1_start", "far2", "far2_start", "near", "near_start", "out")}
            thin |= dict(near=n.near, far=n.far, up=n.up, down=n.down)
        for k, m in thin.items():
            a |= {f"{k}_at": m.indptr, f"{k}_of": m.indices, f"{k}_by": small(m.data)}
        return a

    def save(self, path):
        """a file for js/tissue.js alone; flesh.py makes one that also has the breath"""
        Path(path).write_bytes(pack(self.arrays(), bones=self.layer.shape.character.names))

    def out(self):
        self.moved = (self.frame @ self.u[0][:, :, None])[:, :, 0]
        return self.lay @ self.moved


def _tune(static, w, xp=np):
    h = xp.tanh(static @ w["tune1"] + w["tune1_start"])
    return h @ w["tune2"] + w["tune2_start"]


def small(v):
    """numbers in half the room: (whole numbers up to 32767, what one of them is worth)"""
    worth = max(float(np.abs(v).max()), 1e-30) / 32767
    return np.round(np.asarray(v) / worth).astype("<i2"), worth


def pack(arrays, **about):
    """a line of JSON, {"neural_flesh": 2, ..., "arrays": {name: [kind, where it begins, shape, worth]}}, then the numbers"""
    head, parts, at = {}, [], 0
    for name, v in arrays.items():
        v, worth = v if isinstance(v, tuple) else (np.asarray(v), None)
        kind = "h" if worth else "b" if v.dtype == np.uint8 else "f" if v.dtype.kind == "f" else "i"
        data = v.astype({"h": "<i2", "b": "u1", "f": "<f4", "i": "<i4"}[kind]).tobytes()
        head[name] = [kind, at, list(v.shape), *([worth] if worth else [])]
        parts.append(data + b"\0" * (-len(data) % 4))
        at += len(parts[-1])
    line = json.dumps(dict(neural_flesh=2, **about, arrays=head), separators=(",", ":")).encode()
    return line + b" " * (-(len(line) + 1) % 4) + b"\n" + b"".join(parts)
