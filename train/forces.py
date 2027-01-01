"""Pushes and drags for the slow simulation of the chest, so that the network learns how flesh gives way to whatever touches it: straps, tight fabric, arms, hands.

    python train/forces.py make alex.npz moves.npz forces.npz                         # what presses where and when, by chance
    python train/forces.py check alex.npz rest.npz                                    # is a newton a newton
    python train/forces.py follow alex.npz rest.npz forces.npz clips.forces/ [name,...]

It learns forces, not garments: whoever can say how hard he presses at which place can move the flesh. The skin of each breast has PLACES of them, and a force
belongs to the places round it. A force is three numbers in newtons, in the axes of the rib cage. Four kinds, mixed by chance:
a strap that pulls at a part of the skin, a hand or a finger that pushes and drags, fabric that lies tight all over, and a cup that carries from below.
"""

import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chest  # noqa: E402
from chest import BUILT, DT  # noqa: E402

PLACES, NEAR = 16, 0.028  # on each side; metres within which most of the force of a place acts
SOFT = 0.2  # how firmly the simulation ties a corner to where a force would carry it in one step, against its mass: the less, the more evenly it pushes
MADE, KEPT, SPINS = 60, 6, 8


def places(s):
    """-> corners of the breasts' skin that are free, the middle of each place, its way out, its area, and how a force there is shared out (places x corners)"""
    X, F = s["X"], s["skin"]
    soft = np.zeros(len(X), bool)
    soft[s["T"][s["breast"]].ravel()] = True
    on = np.flatnonzero(soft & ~s["held"] & np.isin(np.arange(len(X)), F))
    flat = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]) / 2
    look = np.stack([np.bincount(F.ravel(), np.repeat(flat[:, q], 3), len(X)) for q in range(3)], 1) / 3
    if (look[on][:, 2]).sum() < 0:
        look = -look
    area = np.linalg.norm(look, axis=1)[on]
    middles = []
    for side in (1, -1):
        mine = on[X[on, 0] * side > 0]
        a = area[X[on, 0] * side > 0]
        got = [mine[np.argmax(X[mine, 2])]]
        for _ in range(PLACES - 1):
            got.append(mine[np.argmax(np.min([np.linalg.norm(X[mine] - X[g], axis=1) for g in got], 0))])
        C = X[got].copy()
        for _ in range(20):  # evenly over the skin
            to = np.linalg.norm(X[mine][:, None] - C[None], axis=2).argmin(1)
            C = np.array([np.average(X[mine][to == k], axis=0, weights=a[to == k]) for k in range(PLACES)])
        middles += [C]
    C = np.concatenate(middles)
    G = np.exp(-0.5 * (np.linalg.norm(X[on][None] - C[:, None], axis=2) / NEAR) ** 2) * ((X[on, 0] * C[:, :1]) > 0)
    belongs = G / G.sum(0)  # each corner to its places: this is how a force on the skin is handed to them
    part = G * area
    out = np.einsum("pc,ca->pa", belongs, look[on])
    size = belongs @ area
    return on, C, out / np.linalg.norm(out, axis=1, keepdims=True), size, part / part.sum(1, keepdims=True)


def made_up(dice, n, C, out, size):
    """steps x places x 3, newtons"""
    from moves import RATE, smooth, wander

    F, t = np.zeros((n, len(C), 3)), np.arange(n) / RATE

    def spell(slow=0.15, fast=1.5):
        """comes, wavers, and lets go, often at once: how flesh falls back is worth as much as the pull"""
        a = dice.uniform(0.2, 0.55 * t[-1])
        b = a + dice.uniform(1, 4)
        w = smooth((t - a) / dice.uniform(0.15, 1.0)) * (1 - smooth((t - b) / dice.choice([0.03, 0.1, 0.5])))
        return w * (0.65 + 0.35 * wander(dice, n, slow, fast))

    def unit(v):
        return v / np.linalg.norm(v)

    for _ in range(dice.integers(1, 4)):
        side = np.arange(PLACES) + PLACES * dice.integers(2)
        both = dice.random() < 0.4
        kind = dice.choice(["strap", "hand", "fabric", "cup"], p=[0.3, 0.32, 0.25, 0.13])
        for m in (side, (side + PLACES) % (2 * PLACES)) if both else (side,):
            k = m[dice.integers(PLACES)]
            round_ = lambda far: (g := np.exp(-0.5 * (np.linalg.norm(C[m] - C[k], axis=1) / far) ** 2)) / g.sum()
            if kind == "strap":
                way = unit(np.array([0, 1, 0.15]) * dice.uniform(0.3, 1.2) + dice.normal(0, 0.45, 3))
                turns = np.stack([wander(dice, n, 0.1, 0.8) for _ in range(3)], 1) * 0.5
                way = way + turns
                F[:, m] += dice.uniform(3, 18) * spell()[:, None, None] * round_(dice.uniform(0.03, 0.07))[None, :, None] * way[:, None]
            elif kind == "hand":
                aside = np.stack([wander(dice, n, 0.2, 1.5) for _ in range(3)], 1) * dice.uniform(0, 0.8)
                palm = dice.random() < 0.5  # else a fingertip or a strap ball
                F[:, m] += dice.uniform(2, 16 if palm else 8) * spell()[:, None, None] * round_(0.045 if palm else 0.02)[None, :, None] * (aside - out[k])[:, None]
            elif kind == "fabric":  # up to 1.2 kPa, uneven
                uneven = np.clip(1 + 0.4 * dice.normal(size=PLACES), 0.1, 2)
                F[:, m] -= dice.uniform(100, 1200) * spell(0.1, 0.5)[:, None, None] * (size[m] * uneven)[None, :, None] * out[m][None]
            else:
                low = np.clip(-out[m, 1], 0, None) + 0.02
                F[:, m] += dice.uniform(4, 20) * spell(0.1, 0.5)[:, None, None] * (low / low.sum())[None, :, None] * np.array([0, 1, -0.25])
    return F


def spin(dice, seconds=7):
    """the rib cage turns round the upright axis, at up to 10 radians a second as a dancer does, and stops, often dead. train/moves.py has nothing so fast"""
    from moves import RATE, smooth, wander
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation

    n = round(seconds * RATE)
    t, speed = np.arange(n) / RATE, np.zeros(n)
    for a in (0.6, 3.6):
        a, long = a + dice.uniform(0, 0.4), dice.uniform(0.5, 1.8)
        speed += dice.choice([-1, 1]) * dice.uniform(4, 10) * smooth((t - a) / dice.uniform(0.25, 0.6)) * (1 - smooth((t - a - long) / dice.uniform(0.08, 0.5)))
    turn = np.cumsum(gaussian_filter1d(speed, 0.02 * RATE)) / RATE
    lean = np.radians(dice.uniform(0, 20)) * wander(dice, n, 0.2, 0.8) * smooth(t / 0.6)
    R = Rotation.from_euler("yx", np.c_[turn, lean]).as_matrix()
    away = np.array([dice.uniform(-0.08, 0.08), 0, dice.uniform(-0.05, 0.12)])  # nobody turns exactly round their own middle
    p = chest.HIP + away - np.einsum("tab,b->ta", R, chest.HIP + away)
    return np.concatenate((R, p[:, :, None]), 2)


def make(blocks, moves, out):
    from moves import RATE, made_up as moved

    s, d, dice = chest.trunk(blocks), np.load(moves), np.random.default_rng(5)
    _, C, look, size, _ = places(s)
    real = [n for n in d["order"] if not n.startswith("made") and n not in d["kept"]]
    got, order = {}, []
    # first the one to look at: a strap goes up, to the side, and is let go; the other side is left alone
    n = round(7 * RATE)
    t = np.arange(n) / RATE
    k = np.argmin(np.linalg.norm(C[:PLACES] - C[:PLACES].mean(0) - [0, 0.03, 0.03], axis=1))
    g = np.exp(-0.5 * (np.linalg.norm(C[:PLACES] - C[k], axis=1) / 0.05) ** 2)
    up = chest.ease(t, 0.4, 1.2) - chest.ease(t, 1.9, 1.95) + chest.ease(t, 3.2, 4.0) - chest.ease(t, 5.4, 5.45)
    way = np.array([0.1, 1, 0.15]) + chest.ease(t, 4.0, 4.7)[:, None] * [0.75, -0.35, 0]
    F = np.zeros((n, len(C), 3))
    F[:, :PLACES] = 15 * up[:, None, None] * (g / g.sum())[None, :, None] * way[:, None]
    M = np.tile(np.eye(3, 4), (n, 1, 1))
    got["strap"], order = (M, F), ["strap"]
    for i in range(MADE + KEPT):
        kind = dice.choice(["still", "made", "real"], p=[0.45, 0.3, 0.25])
        M = moved(dice, 9) if kind == "made" else d[dice.choice(real)][: 9 * RATE] if kind == "real" else np.tile(np.eye(3, 4), (8 * RATE, 1, 1))
        name = f"force_{i:02d}"
        got[name], order = (M, made_up(dice, len(M), C, look, size)), order + [name]
    kept = ["strap"] + order[-KEPT:]
    for i in range(SPINS):  # half of them with nothing that touches the skin
        M = spin(dice)
        got[f"spin_{i}"] = (M, made_up(dice, len(M), C, look, size) * (i % 2))
    order = [order[0], *order[1:5], *order[-KEPT:], *(f"spin_{i}" for i in range(SPINS)), *order[5:-KEPT]]
    np.savez_compressed(out, order=order, kept=kept, middles=C, **{n: M.astype(np.float32) for n, (M, _) in got.items()}, **{f"{n}_force": F.astype(np.float32) for n, (_, F) in got.items()})
    whole = np.array([np.linalg.norm(F[:, :PLACES].sum(1), axis=1).max() for _, F in got.values()])
    print(f"{len(order)} clips, {sum(len(M) for M, _ in got.values()) / RATE:.0f} s; the whole force on the left side is at most {np.median(whole):.0f} N in half of them, {whole.max():.0f} at worst")


class Pushes:
    """for chest.Flesh(tense=): corners that something pushes at, where that would carry them in one step, and how firmly"""

    def __init__(self, s, on, force, turned):
        """force(t): corners x 3, newtons, in the axes of the rib cage; turned(t): how that is turned"""
        self.on, self.force, self.turned, self.last = on, force, turned, None
        v = np.abs(s["volume"]) * s["dense"] / 4
        self.mass = np.bincount(s["T"].ravel(), np.repeat(v, 4), len(s["X"]))[on]

    def __call__(self, t, x):
        x = x[self.on]
        go = 0 if self.last is None else x - self.last  # as it moves on by itself
        self.last = x
        F = self.force(t) @ self.turned(t).T
        return self.on, x + go + F * DT**2 / (SOFT * self.mass[:, None]), np.full(len(self.on), SOFT)


def follow(blocks, rest, file, folder, only=None):
    s, R, d, folder = chest.trunk(blocks), np.load(rest)["R"], np.load(file), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    on, *_, part = places(s)
    rim, first = np.unique(s["skin"]), round(BUILT / DT)
    for name in only or d["order"]:
        if (folder / f"{name}.npz").exists():
            continue
        M, F, seen, t0 = d[name].astype(float), d[f"{name}_force"].astype(float), [], time.time()
        k = lambda t: min(max(round(t / DT) - first, 0), len(M) - 1)
        push = Pushes(s, on, lambda t: np.einsum("pc,pa->ca", part, F[k(t)]) * (t >= BUILT), lambda t: M[k(t)][:, :3])
        f = chest.Flesh(s, R, drive=lambda P, t: P @ M[k(t)][:, :3].T + M[k(t)][:, 3], tense=push, work=f"/tmp/forces_{name}")
        try:
            for i in range(1, first + len(M)):
                f.step()
                if i >= first and (i - first) % 2 == 0:
                    m = M[k(i * DT)]
                    seen.append(((f.at(f.skin) - m[:, 3]) @ m[:, :3]).astype(np.float32))
        except RuntimeError as e:
            print(f"{name}: {e} after {len(seen) / 60:.1f} s", flush=True)
        if len(seen) < 60:
            continue
        chest.kept(folder / f"{name}.npz", np.array(seen) - s["X"][rim], M[::2][: len(seen)], time.time() - t0, force=F[::2][: len(seen)].astype(np.float32))
        del f


def check(blocks, rest):
    """every free corner is pushed up by its own weight: then the flesh has to go where it lies without gravity"""
    s, R = chest.trunk(blocks), np.load(rest)["R"]
    on = np.flatnonzero(~s["held"])
    push = Pushes(s, on, lambda t: np.array([0, 9.81, 0]) * push.mass[:, None] * chest.ease(t, 0, 1), lambda t: np.eye(3))
    f = chest.Flesh(s, R, drive=lambda P, t: P, tense=push, contact=False, work="/tmp/forces_check")
    for i in range(round(4 / DT)):
        f.step()
    soft = np.zeros(len(R), bool)
    soft[s["T"][s["breast"]].ravel()] = True
    q = soft & ~s["held"]
    rms = lambda v: 1000 * np.sqrt((v[q] ** 2).sum(1).mean())
    x = f.at()
    print(f"gravity moves the breasts by {rms(s['X'] - R):.1f} mm; pushed back by as much they are {rms(x - R):.1f} mm from where they lie without it")


if __name__ == "__main__":
    what, *more = sys.argv[1:]
    if what == "follow" and len(more) > 4:
        more[4] = more[4].split(",")
    dict(make=make, check=check, follow=follow)[what](*more)
