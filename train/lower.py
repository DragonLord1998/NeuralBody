"""Belly, seat and thighs in the slow simulation, from below the breasts to above the knees: train/chest.py with bones that move against each other.

    PYTHONPATH=../NeuralCharacterEngine python train/lower.py bones ../NeuralCharacterEngine/examples/alex.glb ../NeuralMotion/motions alex.npz lower.moves.npz
    python train/lower.py rest alex.npz rest.lower.npz
    python train/lower.py move alex.npz rest.lower.npz lower.moves.npz squat squat.npz                  # `slack` at the end: muscles that never pull
    python train/lower.py move alex.npz rest.lower.npz lower.moves.npz chair_sit sit.npz 0.49 -0.22      # height and front edge of the seat
    python train/lower.py follow alex.npz rest.lower.npz lower.learn.npz clips.lower/        # for the network; the movements: `bones` with `learn` at the end
    python train/lower.py film alex.npz squat.npz squat.mp4            # or squat.jpg 0,1.2,2 for single moments
    python train/lower.py page alex.npz chest/lower.moves walk.npz jog.npz jump.npz squat.npz sit.npz      # for the page chest/

Pelvis, thigh bones and spine go where the skeleton goes in a movement of NeuralMotion; muscles, fat and skin follow by their own weight and firmness."""

import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chest  # noqa: E402
import tense  # noqa: E402

RATE, STARTS = 120, 0.8
LOW, HIGH, WIDE = 0.43, 1.14, 0.35  # metres: the piece that is cut out, standing
PARTS = "hips spine thigh_l thigh_r".split()  # what the network is told about
LEARN = """walk 7 walk_slow 7 jog 6 jumping_jack 6 dance_easy 6 jump 3.5 squat 6 exercise 6 exercise_lunge 6 turn_left 3 turn_around 4 bow 4 pick_up 4.6 stretch 6.8 stretch_down 5.8
low_wipe 8 tub_scrub 8 tub_step 4.4 bench_shoes 11 yoga_warrior 12 yoga_tree 12 pose_hip 9 sofa_sit 9 toilet_lid 4.2 mop_floor 7 door_open 4.6 washer_open 12 idle_weight 6"""
TEST = "walk_brisk 6 dance_groove 6 turn_right 3 drawer_low 7.8 pillow_shake 8.6"
MADE, MADE_TEST = 16, 2
LONG = dict(walk=4.0, jog=3.5, squat=5.0, jump=3.5, bow=4.0, chair_sit=6.0, turn_around=4.0)


def skeleton(c, motion, long, faster=None, lines=None):
    """steps x bones x 3 x 4: all bones in a movement, from standing"""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation

    n = round(long * RATE)
    clock = np.arange(n) / RATE if faster is None else np.cumsum(faster(np.arange(n) / RATE)) / RATE
    R, h = (np.array(q) for q in zip(*(motion.on(c, t) for t in clock)))
    w = np.clip(np.arange(n) / RATE / STARTS, 0, 1)
    w = w * w * w * (10 - 15 * w + 6 * w * w)
    h = c.joints[0] + (h - c.joints[0]) * w[:, None]
    h = gaussian_filter1d(h, 0.02 * RATE, axis=0, mode="nearest")
    for j in range(R.shape[1]):
        q = Rotation.from_rotvec(Rotation.from_matrix(R[:, j]).as_rotvec() * w[:, None]).as_quat()
        q *= np.cumprod(np.r_[1, np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1)])[:, None]
        q = gaussian_filter1d(q, 0.02 * RATE, axis=0, mode="nearest")
        R[:, j] = Rotation.from_quat(q / np.linalg.norm(q, axis=1, keepdims=True)).as_matrix()
    places = [c.places(R[i], h[i]) for i in range(n)]
    if lines is not None:
        lines.kept = lines.follow(R[::2], places[::2], 2 / RATE)
    return np.array([c.matrices(R[i], places[i]) for i in range(n)])


def bones(character, motions, blocks, out, learn=""):
    """the movements to look at; with `learn` those for the network: many of NeuralMotion, and some of them thrown about by chance"""
    import nce
    import moves as made

    c, all_ = nce.load(character), {}
    file = c.matrices(np.tile(np.eye(3), (len(c.parent), 1, 1)), c.joints)
    all_["file_to_standing"], all_["parts"] = file, [c.roles[r] for r in PARTS]
    lines = tense.Lines(c, np.load(blocks))
    all_["tense_use"], all_["tense_centre"], all_["tense_names"] = lines.use, lines.centre, np.array(lines.m.names)[lines.use]

    def pulls(name, G=None):
        maps, pull = (q[::2] for q in lines.kept)  # 30 a second
        if G is not None:  # thrown about as a whole
            G = G[::4][: len(maps)]
            maps = np.concatenate((np.einsum("tab,tmkbc->tmkac", G[:, :, :3], maps[..., :3]), (np.einsum("tab,tmkb->tmka", G[:, :, :3], maps[..., 3]) + G[:, None, None, :, 3])[..., None]), 4).astype(np.float32)
        all_[name + "_maps"], all_[name + "_pull"] = maps, pull

    load = lambda name: nce.Motion.load(Path(motions) / f"{name}.motion.json")
    if not learn:
        for name, long in LONG.items():
            all_[name] = skeleton(c, load(name), long, lines=lines).astype(np.float32)
            pulls(name)
    else:
        pairs = lambda s: list(zip(s.split()[::2], map(float, s.split()[1::2])))
        dice, vary = np.random.default_rng(1), lambda t: 1 + 0.18 * np.sin(2 * np.pi * t / 7)
        for name, long in pairs(LEARN) + pairs(TEST):
            m = load(name)
            all_[name] = skeleton(c, m, long, vary if m.loop else None, lines).astype(np.float32)
            pulls(name)
        under = "walk squat jog exercise_lunge dance_easy pick_up jumping_jack turn_around".split()
        for i in range(MADE + MADE_TEST):
            M, G = skeleton(c, load(under[i % len(under)]), 8, vary, lines), made.made_up(dice, 8)
            pulls(f"made_{i:02d}", G)
            all_[f"made_{i:02d}"] = np.concatenate((np.einsum("tab,tjbc->tjac", G[:, :, :3], M[..., :3]), (np.einsum("tab,tjb->tja", G[:, :, :3], M[..., 3]) + G[:, None, :, 3])[..., None]), 3).astype(np.float32)
        kept = [n for n, _ in pairs(TEST)] + [f"made_{i:02d}" for i in range(MADE, MADE + MADE_TEST)]
        order = [n for n in np.random.default_rng(2).permutation([n[:-5] for n in all_ if n.endswith("_pull") and n[:-5] not in kept])]
        all_["order"], all_["kept"] = order[:10] + kept + order[10:], kept
        print(f"{sum(len(all_[n]) for n in all_['order']) / RATE:.0f} s in {len(all_['order'])} movements")
    np.savez_compressed(out, **all_)


def piece(path):
    s, d = chest.trunk(path, LOW, HIGH, WIDE), np.load(path)
    s.update(at=d["file_points"][s["who"]], bones=d["bones"][s["who"]], weights=d["weights"][s["who"]])
    return s


def hung(s, M, which=slice(None)):
    """corners as the bones M carry them"""
    B, w, x = s["bones"][which], s["weights"][which], s["at"][which]
    return np.einsum("nk,nkab,nb->na", w, M[B][..., :3], x) + np.einsum("nk,nka->na", w, M[B][..., 3])


def move(s, R, moves, name, out, seat=None, slack=False):
    from scipy.spatial import cKDTree

    d = np.load(moves)
    M, first = d[name].astype(float), round(chest.BUILT / chest.DT)
    print(f"standing, the bones carry the corners to {1000 * np.linalg.norm(hung(s, d['file_to_standing']) - s['X'], axis=1).max():.2f} mm of their place", flush=True)
    tree, known = cKDTree(s["X"]), {}

    def drive(P, t):
        who = known.setdefault(len(P), tree.query(P)[1])
        return hung(s, M[min(max(round(t / chest.DT) - first, 0), len(M) - 1)], who)

    pull = None if slack else tense.Pulling(s, d, name, chest.DT)
    f = chest.Flesh(s, R, drive=drive, seat=seat, tense=pull and (lambda t, x: pull(t - chest.BUILT, x)))
    seen, t0 = [], time.time()
    for i in range(1, first + len(M)):
        try:
            f.step()
        except RuntimeError as e:
            print(e, f"after {i / 120 - chest.BUILT:.2f} s", flush=True)
            break
        if i >= first and (i - first) % 4 == 0:
            seen.append(f.at(f.skin).astype(np.float32))
        if i % 60 == 0:
            print(f"{i} of {first + len(M)} steps, {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(out, Q=np.array(seen), what=name, dt=4 * chest.DT, M=M[::4][: len(seen)].astype(np.float32), seat=np.array(seat if seat else []))


def beside(s, rim, q, M):
    """how far the skin q is from where the bones M would have it, in the pose of the file"""
    B, W = s["bones"][rim], s["weights"][rim]
    A = np.einsum("nk,nkab->nab", W, M[B][..., :3])
    return np.linalg.solve(A, (q - np.einsum("nk,nka->na", W, M[B][..., 3]))[..., None])[..., 0] - s["at"][rim]


def follow(s, R, moves, folder):
    """as in train/chest.py: all movements to learn from, one file each; can be stopped and started"""
    from scipy.spatial import cKDTree

    d, folder, rim = np.load(moves), Path(folder), np.unique(s["skin"])
    folder.mkdir(parents=True, exist_ok=True)
    first, tree = round(chest.BUILT / chest.DT), cKDTree(s["X"])
    for name in d["order"]:
        if (folder / f"{name}.npz").exists():
            continue
        M, seen, t0, known = d[name].astype(float), [], time.time(), {}
        at = lambda i: M[min(max(i - first, 0), len(M) - 1)]
        pull = tense.Pulling(s, d, name, chest.DT)
        f = chest.Flesh(s, R, drive=lambda P, t: hung(s, at(round(t / chest.DT)), known.setdefault(len(P), tree.query(P)[1])), tense=lambda t, x: pull(t - chest.BUILT, x))
        try:
            for i in range(1, first + len(M)):
                f.step()
                if i >= first and (i - first) % 2 == 0:
                    seen.append(beside(s, rim, f.at(f.skin), at(i)).astype(np.float32))
        except RuntimeError as e:
            print(f"{name}: {e} after {len(seen) / 60:.1f} s", flush=True)
        if len(seen) > 60:
            chest.kept(folder / f"{name}.npz", np.array(seen), M[::2][: len(seen), d["parts"]], time.time() - t0, pull=pull.pull(np.arange(len(seen)) / 60).astype(np.float32), names=d["tense_names"])
        del f


def film(s, src, out, moments=None):
    import imageio.v2 as io
    import pyvista as pv

    d, rim = np.load(src), np.unique(s["skin"])
    tri, X = np.searchsorted(rim, s["skin"]), s["X"][rim]
    k = np.add.outer(np.arange(2048) // 32, np.arange(2048) // 32) % 2
    paint = pv.numpy_to_texture(np.where(k[..., None], [196, 190, 180], [128, 138, 146]).astype(np.uint8))
    side = np.where(X[:, 1] < 0.80, np.sign(X[:, 0]) * 0.085, 0)
    uv = np.c_[np.arctan2(X[:, 0] - side, X[:, 2]) * np.where(side == 0, 0.13, 0.075) + 0.5, X[:, 1] / 0.9]
    edge = (X[:, 1] > HIGH - 0.01) | (X[:, 1] < LOW + 0.01)
    tri = tri[~edge[tri].any(1)]
    views = [((-0.75, 0.15, -1.45), 30), ((1.35, 0.12, 0.95), 30)]
    p = pv.Plotter(off_screen=True, window_size=(1200, 720), shape=(1, 2), border=False)
    old = [[], []]
    for v in (0, 1):
        p.subplot(0, v)
        p.set_background("#1b2026", top="#6d8494")
        p.remove_all_lights()
        for at, i in (((1.5, 2.6, 2.5), 0.7), ((-2.5, 1.6, -1.5), 0.55), ((0, 2.5, -2.5), 0.35)):
            p.add_light(pv.Light(position=at, focal_point=(0, 0.8, 0), intensity=i, light_type="scene light"))
        if len(d["seat"]):
            high, front = d["seat"]
            p.add_mesh(pv.Cube(center=(0, high - 0.05, front - 0.225), x_length=0.6, y_length=0.1, z_length=0.45), color="#5d84ab", opacity=0.45)
    p.enable_anti_aliasing("ssaa")
    middle = np.array([hung(s, M, rim).mean(0) for M in d["M"].astype(float)])
    n = np.arange(len(d["Q"])) if moments is None else np.minimum((np.array(moments) / float(d["dt"])).round().astype(int), len(d["Q"]) - 1)
    many, w = [], None if moments is not None else io.get_writer(out, fps=round(1 / float(d["dt"])), codec="libx264", quality=7, macro_block_size=8)
    for i in n:
        m = pv.PolyData.from_regular_faces(d["Q"][i], tri)
        m.active_texture_coordinates = uv
        m = m.compute_normals(split_vertices=False)
        look = middle[i] if len(d["seat"]) == 0 else middle[i] * [0, 1, 1]
        for v, (eye, wide) in enumerate(views):
            p.subplot(0, v)
            for a in old[v]:
                p.remove_actor(a)
            old[v] = [p.add_mesh(m, texture=paint, smooth_shading=True, specular=0.25, specular_power=20, ambient=0.12)]
            p.camera_position = (look + eye, look, (0, 1, 0))
            p.camera.view_angle = wide
        q = p.screenshot(None, return_img=True)
        many.append(q) if w is None else w.append_data(q)
    io.imwrite(out, np.concatenate(many, 0), quality=88) if w is None else w.close()


def page(s, out, sources, shapes=48):
    """for chest/lower.js: what the skin does beside its bones, as a few shapes that are mixed, in the pose of the file"""
    import gzip
    import json

    rim = np.unique(s["skin"])
    edge = (s["X"][rim][:, 1] > HIGH) | (s["X"][rim][:, 1] < LOW)
    tri = np.searchsorted(rim, s["skin"])
    tri = tri[~edge[tri].any(1)]
    B, W, X = s["bones"][rim], s["weights"][rim], s["X"][rim]
    use, B = np.unique(B, return_inverse=True)
    B = B.reshape(-1, 4)
    moves, rows, mats = [], [], []
    for src in sources:
        d = np.load(src)
        M = d["M"].astype(float)[:, use]
        own = [beside(s, rim, q, m) for q, m in zip(d["Q"], d["M"].astype(float))]
        rows.append(np.array(own).reshape(len(own), -1))
        mats.append(M.reshape(len(M), -1))
        moves.append(dict(name=str(d["what"]), dt=float(d["dt"]), steps=len(M), seat=d["seat"].tolist()))
    A = np.concatenate(rows)
    u, l, v = np.linalg.svd(A, full_matrices=False)
    size = np.abs(v[:shapes]).max(1)
    basis = np.round(v[:shapes] / size[:, None] * 32767).astype("<i2")
    mix = (u[:, :shapes] * l[:shapes] * size).astype("<f4")
    off = np.linalg.norm((mix @ (basis / 32767) - A).reshape(-1, 3), axis=1)
    head = dict(points=len(X), faces=len(tri), shapes=shapes, bones=len(use), moves=moves, hips=int(np.flatnonzero(use == 0)[0]))
    data = json.dumps(head).encode()
    data += b" " * (-(len(data) + 1) % 4) + b"\n"
    for a in (X.astype("<f4"), s["at"][rim].astype("<f4"), W.astype("<f4"), B.astype("<u4"), tri.astype("<u4"), mix, np.concatenate(mats).astype("<f4"), basis):
        data += a.tobytes()
    Path(out).write_bytes(gzip.compress(data, 9, mtime=0))
    print(f"{shapes} shapes: off by {1000 * np.sqrt((off**2).mean()):.2f} mm (rms), {1000 * off.max():.1f} at worst; {Path(out).stat().st_size / 1e6:.1f} MB")


def measure(s, R, sources):
    """how far seat, belly and thighs go beside their bones, and how much the skin stretches"""
    rim = np.unique(s["skin"])
    tri, X = np.searchsorted(rim, s["skin"]), s["X"][rim]
    places = dict(seat=[-0.08, 0.90, -0.14], belly=[0, 1.02, 0.10], thigh_front=[0.09, 0.72, 0.09], thigh_inside=[0.02, 0.76, 0.0], thigh_back=[0.09, 0.72, -0.09])
    who = {k: np.linalg.norm(X - v, axis=1).argmin() for k, v in places.items()}
    for src in sources:
        d = np.load(src)
        out = []
        for k, i in who.items():
            own = []
            for q, M in zip(d["Q"], d["M"].astype(float)):
                a, w = M[s["bones"][rim[i]]], s["weights"][rim[i]]
                own.append(np.linalg.solve(np.einsum("k,kab->ab", w, a[..., :3]), q[i] - hung(s, M, rim[i : i + 1])[0]) * 1000)
            own = np.array(own) - own[0]
            out.append(f"{k} {np.linalg.norm(own, axis=1).max():.0f} (up/down {own[:, 1].min():.0f} to {own[:, 1].max():.0f}), {np.linalg.norm(own[-1]):.1f} at the end")
        a = chest.stretched(R[rim], d["Q"][len(d["Q"]) // 2], tri)
        print(f"{d['what']}: " + "; ".join(out) + f"; skin {100 * np.quantile(a, 0.95):.0f} % in the middle")


if __name__ == "__main__":
    do, *a = sys.argv[1:]
    if do == "bones":
        bones(*a)
    elif do == "rest":
        s = piece(a[0])
        np.savez_compressed(a[1], R=chest.rest(s))
    elif do == "follow":
        follow(piece(a[0]), np.load(a[1])["R"], a[2], a[3])
    elif do == "film":
        film(piece(a[0]), a[1], a[2], [float(q) for q in a[3].split(",")] if len(a) > 3 else None)
    elif do == "page":
        page(piece(a[0]), a[1], a[2:])
    elif do == "measure":
        measure(piece(a[0]), np.load(a[1])["R"], a[2:])
    else:
        s = piece(a[0])
        slack = "slack" in a
        a = [q for q in a if q != "slack"]
        move(s, np.load(a[1])["R"], a[2], a[3], a[4], tuple(map(float, a[5:])) or None, slack)
