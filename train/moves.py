"""What the chest does in the movements that the network learns from: where the rib cage goes, 120 times a second.

    PYTHONPATH=../NeuralCharacterEngine python train/moves.py ../NeuralCharacterEngine/examples/alex.glb ../NeuralMotion/motions moves.npz

Half of it comes from NeuralMotion, half is made up: leaning, turning, bouncing and dead stops, mixed by chance. The movements in KEPT are only for the test.
moves.npz: for each name steps x 3 x 4, metres, the first one standing. train/chest.py follow simulates them.
"""

import argparse
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

RATE, STARTS = 120, 0.6  # steps a second; seconds from standing into the movement
HIP = np.array([0, 1.0, -0.02])
ROUND = "walk walk_slow walk_cup jog exercise_jog jumping_jack dance_easy".split()  # these repeat, at a speed that changes
ONCE = """jump squat exercise exercise_lunge turn_left turn_around bow pick_up stretch stretch_down low_wipe tub_scrub tub_step bench_shoes sleep_side bed_sleep
sofa_sit floor_sit cushion_hug toilet_lid mop_floor vacuum_clean broom_sweep yoga_warrior pose_hip door_open washer_open""".split()
KEPT = "walk_brisk dance_groove turn_right pillow_shake drawer_low sofa_lie".split()
MADE, MADE_KEPT = 28, 3


def smooth(t):
    u = np.clip(t, 0, 1)
    return u * u * u * (10 - 15 * u + 6 * u * u)


def stand_first(R, p):
    """from standing, and without the corners between the pictures of a file"""
    n = len(R)
    w = smooth(np.arange(n) / RATE / STARTS)
    q = Rotation.from_matrix(R)
    q = Rotation.from_rotvec(q.as_rotvec() * w[:, None]).as_quat()
    q = gaussian_filter1d(q * np.where((q * q[:1]).sum(1, keepdims=True) < 0, -1, 1), 0.02 * RATE, axis=0, mode="nearest")
    p = gaussian_filter1d(p * w[:, None], 0.02 * RATE, axis=0, mode="nearest")
    R = Rotation.from_quat(q / np.linalg.norm(q, axis=1, keepdims=True)).as_matrix()
    return np.concatenate((R, (HIP + p - R @ HIP)[:, :, None]), 2)


def of_file(c, motion, seconds, faster=None):
    """the rib cage of a character in a movement"""
    j = c.roles["chest"]
    n = round(seconds * RATE)
    clock = np.arange(n) / RATE if faster is None else np.cumsum(faster(np.arange(n) / RATE)) / RATE
    M = np.array([c.matrices(R, c.places(R, h))[j] for R, h in (motion.on(c, t) for t in clock)])
    M[:, :, 3] += HIP - (same := c.matrices(np.tile(np.eye(3), (len(c.parent), 1, 1)), c.joints)[j])[:, :3] @ HIP - same[:, 3]  # from where the file stands
    R = M[:, :, :3]
    return stand_first(R, R @ HIP + M[:, :, 3] - HIP)


def wander(dice, n, slow, fast):
    """a curve by chance between two frequencies, about 1 at its peaks"""
    t, out = np.arange(n) / RATE, np.zeros(n)
    for f in np.exp(dice.uniform(np.log(slow), np.log(fast), 4)):
        out += np.sin(2 * np.pi * (f * t + dice.random())) * dice.uniform(0.3, 1)
    return out / np.abs(out).max()


def made_up(dice, seconds=10):
    n = round(seconds * RATE)
    t = np.arange(n) / RATE
    # now moving, now still: how it swings out afterwards is worth as much as the movement
    on = np.ones(n)
    for _ in range(2):
        a = dice.uniform(1, seconds - 1.5)
        on *= 1 - smooth((t - a) / dice.uniform(0.08, 0.4)) * (1 - smooth((t - a - dice.uniform(0.7, 1.5)) / 0.3))
    lean = np.radians(dice.uniform(0, 95)) * (0.5 + 0.5 * wander(dice, n, 0.08, 0.35)) * dice.choice([1, 1, 1, -0.5])
    roll = np.radians(dice.uniform(0, 35)) * wander(dice, n, 0.1, 1.2)
    turn = np.radians(dice.uniform(0, 30)) * wander(dice, n, 0.3, 2.0) * on
    p = np.zeros((n, 3))
    for k, most in enumerate((6, 14, 6)):  # m/s2
        w = wander(dice, n, 0.6, 3.5 if k == 1 else 2.5)
        p[:, k] = w * on * min(0.12, dice.uniform(0.1, 1) * most / max(np.abs(np.gradient(np.gradient(w, 1 / RATE), 1 / RATE)).max(), 1e-9))
    return stand_first(Rotation.from_euler("yxz", np.c_[turn, lean, roll]).as_matrix(), p)


def main():
    import nce

    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("character"), a.add_argument("motions", type=Path), a.add_argument("out")
    a = a.parse_args()
    c, dice, out = nce.load(a.character), np.random.default_rng(1), {}
    load = lambda name: nce.Motion.load(a.motions / f"{name}.motion.json")
    for name in ROUND:
        out[name] = of_file(c, load(name), 8, lambda t: 1 + 0.18 * np.sin(2 * np.pi * t / 7))
    for name in ONCE + KEPT:
        m = load(name)
        out[name] = of_file(c, m, 6 if m.loop else min(m.seconds + 0.8, 14))
    for i in range(MADE + MADE_KEPT):
        out[f"made_{i:02d}"] = made_up(dice)
    kept = KEPT + [f"made_{i:02d}" for i in range(MADE, MADE + MADE_KEPT)]
    # shortest first and mixed, so that a machine that stops early leaves a bit of everything
    order = [n for n in np.random.default_rng(2).permutation(list(out)) if n not in kept]
    order = order[:12] + kept[::2] + order[12:36] + kept[1::2] + order[36:]
    for n in order:
        x = np.einsum("tab,b->ta", out[n][:, :, :3], [0, 1.2, 0.05]) + out[n][:, :, 3]
        q = np.linalg.norm(np.diff(x, 2, axis=0) * RATE**2, axis=1)
        print(f"{n:16s} {len(x) / RATE:5.1f} s   at most {q.max():5.1f} m/s2")
    print(f"{sum(len(m) for m in out.values()) / RATE:.0f} s in all, {sum(len(out[n]) for n in kept) / RATE:.0f} of them only for the test")
    np.savez_compressed(a.out, order=order, kept=kept, **{k: v.astype(np.float32) for k, v in out.items()})


if __name__ == "__main__":
    main()
