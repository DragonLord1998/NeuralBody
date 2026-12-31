"""The chest as a slow, exact simulation: the solid blocks of a character's trunk with skin and ligaments, on libuipc (needs an NVIDIA card; Apache 2.0).

    pip install pyuipc==1.0.1 pyvista imageio imageio-ffmpeg
    python -m neuralbody solid alex.glb --out alex.blocks --mesh alex.npz
    python train/chest.py rest alex.npz rest.npz             # how the flesh would lie without gravity, 2 minutes on a Tesla T4
    python train/chest.py move alex.npz rest.npz lean.npz --what lean      # press, arms, twist, run, hop, lean; 1 to 3 minutes each
    python train/chest.py follow alex.npz rest.npz moves.npz clips/        # the movements of train/moves.py, for the network; about 3 hours
    python train/chest.py measure alex.npz rest.npz lean.npz press.npz
    python train/chest.py film alex.npz lean.npz lean.mp4
    python train/chest.py page alex.npz chest/chest.moves press.npz arms.npz twist.npz run.npz hop.npz lean.npz     # for the page chest/

Bone, ribs and the edges of the cut go with the movement; all else is free. Flesh is stable neo-Hookean (Poisson 0.49), the skin a thin shell glued to
the blocks that gets firmer as it stretches, ligaments springs (here they push as well as pull: libuipc has no cables). Skin touches skin and glass
without going through. 120 steps a second, first order in time, which also swallows some of the swing: there is no other loss.
"""

import argparse
import gzip
import json
import time
from pathlib import Path
import numpy as np

DT, NU, BUILT = 1 / 120, 0.49, 1.2  # step; nearly incompressible; seconds to go from the shape without gravity into the standing one
SKIN, STIFFENS, LIGAMENT = 20e3 * 1.5e-3, 40.0, 120e3  # N/m of skin that is hardly stretched; how fast it gets firmer: 1 + 3 * this * stretch; Pa
HIP = np.array([0, 1.0, -0.02])


# ---- the trunk, cut out of the whole body ----
def volumes(x, T):
    a, b, c, d = (x[T[:, k]] for k in range(4))
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6


def trunk(path, low=0.98, high=1.47, arm=0.30):
    """blocks between these heights, with short arms -> dict"""
    import scipy.sparse as sp

    d = np.load(path)
    x, T = d["points"], d["blocks"]
    mid = x[T].mean(1)
    on = np.flatnonzero((mid[:, 1] > low) & (mid[:, 1] < high) & (np.abs(mid[:, 0]) < arm))
    # the largest piece only
    t = T[on]
    n, piece = sp.csgraph.connected_components(sp.coo_matrix((np.ones(3 * len(t)), (np.repeat(t[:, 0], 3), t[:, 1:].ravel())), (len(x),) * 2), directed=False)
    on = on[piece[t[:, 0]] == np.bincount(piece[t[:, 0]]).argmax()]
    use, t = np.unique(T[on], return_inverse=True)
    t, X = t.reshape(-1, 4), x[use]
    if (volumes(X, t) < 0).mean() > 0.5:
        t = t[:, [0, 2, 1, 3]]
    new = np.full(len(x), -1)
    new[use] = np.arange(len(use))
    skin, cables = new[d["skin"]], new[d["cables"]]
    held = np.zeros(len(use), bool)
    held[t[d["kind"][on] <= 1]] = True  # bone and ribs
    cut = new[np.unique(np.delete(T, on, 0))]
    held[cut[cut >= 0]] = True
    all_ = lambda f: (f >= 0).all(1)
    return dict(X=X, T=t, volume=volumes(X, t), held=held, who=use, skin=skin[all_(skin)], cables=cables[all_(cables)], area=d["cable_area"][all_(cables)],
                **{k: d[k][on] for k in ("kind", "muscle", "fibre", "breast", "shear", "dense")})


# ---- the simulation ----
class Flesh:
    """rest: where the corners lie while nothing pulls. drive(corners, seconds): where held corners shall be; None: they stand still.
    tense(seconds, corners now): corners of muscles that pull, where they want to be and how firmly (train/tense.py); only together with drive"""

    def __init__(self, s, rest, dt=DT, drive=None, contact=True, softer=1.0, glass=None, arms=None, seat=None, skin=(SKIN, STIFFENS), tense=None, work="/tmp/chest"):
        from uipc import Engine, Logger, Scene, World, view
        from uipc import constitution as law
        from uipc import geometry as geo

        Logger.set_level(Logger.Level.Warn)
        self.s, self.drive, self.dt, self.view = s, drive, dt, view
        self.engine = Engine("cuda", work)
        self.world = World(self.engine)
        c = Scene.default_config()
        c["dt"], c["gravity"] = dt, [[0.0], [-9.81], [0.0]]
        c["contact"]["enable"], c["contact"]["d_hat"] = int(contact), 1e-3
        c["linear_system"]["fem_preconditioner"], c["newton"]["velocity_tol"] = "mas", 0.02
        self.scene = scene = Scene(c)
        table = scene.contact_tabular()
        table.default_model(0.3, 1e9)
        inside, outer, other = (table.create(k) for k in ("inside", "skin", "thing"))
        for e in (inside, outer, other):
            table.insert(inside, e, 0, 0, False)
        table.insert(other, other, 0, 0, False)

        def add(name, mesh):
            return scene.objects().create(name).geometries().create(mesh)[0]

        def put(what, name, values):
            a = what.find(name)
            view(a)[:] = np.asarray(values).reshape(view(a).shape)

        def hold(mesh, held, name, corners):
            if drive is None:
                put(mesh.vertices(), "is_fixed", held.astype(np.int32))
                return lambda: None
            law.SoftPositionConstraint().apply_to(mesh, 100.0)
            on = np.flatnonzero(held)
            P = s["X"][corners[on]]

            def move(info):
                v = info.geo_slots()[0].geometry().vertices()
                view(v.find("is_constrained"))[on] = 1
                view(v.find("aim_position"))[on] = self.drive(P, info.frame() * dt).reshape(-1, 3, 1)
                if tense is not None and name == "flesh":
                    who, aim, firm = tense(info.frame() * dt, np.array(view(v.find("position"))).reshape(-1, 3))
                    view(v.find("is_constrained"))[who] = firm > 1e-4
                    view(v.find("aim_position"))[who] = aim.reshape(-1, 3, 1)
                    view(v.find("strength_ratio"))[who] = np.maximum(firm, 1e-4)

            return lambda: scene.animator().insert(scene.objects().find(name)[0], move)

        # blocks
        n, T = len(rest), s["T"]
        m = geo.tetmesh(rest, T.astype(np.int32))
        geo.label_surface(m), geo.label_triangle_orient(m)
        law.StableNeoHookean().apply_to(m, law.ElasticModuli.lame(1e4, 1e3), 1000.0)
        shear = s["shear"] / np.where(s["breast"], softer, 1.0)
        put(m.tetrahedra(), "mu", shear)
        put(m.tetrahedra(), "lambda", shear * (1 + 2 * NU / (1 - 2 * NU)))
        v = np.repeat(np.abs(volumes(rest, T)), 4)
        m.vertices().create("mass_density", 1000.0)
        put(m.vertices(), "mass_density", np.bincount(T.ravel(), v * np.repeat(s["dense"], 4), n) / np.bincount(T.ravel(), v, n))
        go = [hold(m, s["held"], "flesh", np.arange(n))]
        inside.apply_to(m)
        self.flesh = add("flesh", m)
        # skin: a shell of its own that is glued on
        self.rim, tri = np.unique(s["skin"], return_inverse=True)
        half = 1e-4  # it is told to be thinner and firmer than it is, so that folds do not start inside one another
        m = geo.trimesh(rest[self.rim], tri.reshape(-1, 3).astype(np.int32))
        geo.label_surface(m)
        # energy of a square metre: k (stretch^2 + s stretch^3) both ways, and g shear^2
        firm, both = skin[0] / 2, lambda e: law.ElasticModuli2D.youngs_poisson(e, 0.0)
        along, across = both(firm / (2 * half)), both(2 * firm / 3)
        law.StrainLimitingBaraffWitkinShell().apply_to(m, stretch_a_moduli=along, stretch_b_moduli=along, shear_moduli=across, mass_density=1100 * 1.5e-3 / (2 * half), thickness=half, strain_rate=skin[1])
        go.append(hold(m, s["held"][self.rim], "skin", self.rim))
        outer.apply_to(m)
        self.skin = add("skin", m)
        glue = lambda to, corners, e: law.SoftVertexStitch().create_geometry((self.flesh, to), np.c_[corners, np.arange(len(corners))].astype(np.int32), (inside, e), 2000.0)
        add("glue", glue(self.skin, self.rim, outer))
        # ligaments
        if len(s["cables"]):
            ends, line = np.unique(s["cables"], return_inverse=True)
            thin = s["area"].min()
            m = geo.linemesh(rest[ends], line.reshape(-1, 2).astype(np.int32))
            geo.label_surface(m)
            law.HookeanSpring().apply_to(m, LIGAMENT, 100.0, np.sqrt(thin / np.pi))
            put(m.edges(), "kappa", LIGAMENT * s["area"] / thin)
            inside.apply_to(m)
            add("glue of ligaments", glue(add("ligaments", m), ends, inside))
        if glass is not None:
            g = np.linspace(-1, 1, 25)
            u, w = (q.ravel() for q in np.meshgrid(g, g, indexing="ij"))
            i = np.arange(625).reshape(25, 25)
            a, b, c, d = (q.ravel() for q in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]))
            m = geo.trimesh(np.c_[0.30 * u, 1.24 + 0.22 * w, 0 * u + glass], np.r_[np.c_[a, b, c], np.c_[a, c, d]].astype(np.int32))
            geo.label_surface(m)
            law.NeoHookeanShell().apply_to(m, law.ElasticModuli2D.youngs_poisson(1e6, 0.3), 1000.0, 1e-4)
            put(m.vertices(), "is_fixed", np.ones(625, np.int32))
            other.apply_to(m)
            add("glass", m)
        if seat is not None:  # a flat seat with a round front edge: how high, where the edge is, how wide
            points, faces = bench(*seat)
            m = geo.trimesh(points, faces)
            geo.label_surface(m)
            law.NeoHookeanShell().apply_to(m, law.ElasticModuli2D.youngs_poisson(1e6, 0.3), 1000.0, 1e-4)
            put(m.vertices(), "is_fixed", np.ones(len(points), np.int32))
            other.apply_to(m)
            add("seat", m)
        for side in (1, -1) if arms else ():  # two upper arms that come in from the sides
            points, faces = arm(side)
            m = geo.trimesh(points, faces)
            geo.label_surface(m)
            law.NeoHookeanShell().apply_to(m, law.ElasticModuli2D.youngs_poisson(1e6, 0.3), 1000.0, 1e-4)
            law.SoftPositionConstraint().apply_to(m, 100.0)
            other.apply_to(m)
            name = f"arm {side}"
            add(name, m)

            def come(info, P=points, side=side):
                v = info.geo_slots()[0].geometry().vertices()
                view(v.find("is_constrained"))[:] = 1
                view(v.find("aim_position"))[:] = (P - [side * arms(info.frame() * dt), 0, 0]).reshape(-1, 3, 1)

            go.append(lambda name=name, come=come: scene.animator().insert(scene.objects().find(name)[0], come))
        for f in go:
            f()
        if tense is not None:
            tense(0.0, rest)  # the pull of the fibres has to be there before the first step
        self.world.init(scene)

    def step(self):
        self.world.advance()
        self.world.retrieve()
        if not self.world.is_valid():
            raise RuntimeError("the simulation broke")

    def at(self, what=None):
        return np.array((what or self.flesh).geometry().positions().view()).reshape(-1, 3)


def rest(s, softer=1.0, skin=(SKIN, STIFFENS), times=25):
    """The shape without gravity: moved against what is missing until gravity pulls it into the one the character stands in"""
    X, free = s["X"], ~s["held"]
    R, share, last = X.copy(), 1.0, np.inf
    for k in range(times):
        f = Flesh(s, R, 0.3, contact=False, softer=softer, skin=skin)
        for i in range(10):
            f.step()
        off = (X - f.at())[free]
        far = np.linalg.norm(off, axis=1)
        print(f"{k:3d}  off by {1000 * np.sqrt((far**2).mean()):.2f} mm (rms), {1000 * far.max():.1f} at worst", flush=True)
        if far.max() > 1.05 * last:
            share *= 0.6
        last = far.max()
        if last < 3e-4 or k == times - 1:
            break
        w = 1.0
        while True:  # no block may be squashed flat
            new = R.copy()
            new[free] += share * w * off
            if w < 0.05 or (volumes(new, s["T"]) > 0.08 * s["volume"]).all():
                break
            w *= 0.7
        R = new
    return R


# ---- movements ----
def arm(side, thick=0.045, low=1.08, high=1.36, x=0.232, z=0.16, around=28, rings=26):
    """a round stick beside a breast, as an upper arm that is held in front of the body -> corners, faces. chest/draw.js draws the same"""
    a = np.linspace(0, np.pi, 9)
    up = np.r_[low - thick * np.cos(a[1:5]), np.linspace(low, high, rings)[1:-1], high - thick * np.cos(a[4:-1])]
    wide = np.r_[thick * np.sin(a[1:5]), np.full(rings - 2, thick), thick * np.sin(a[4:-1])]
    b = np.arange(around) / around * 2 * np.pi
    P = np.stack([np.outer(wide, np.cos(b)), np.repeat(up[:, None], around, 1), np.outer(wide, np.sin(b))], 2).reshape(-1, 3)
    n, i, j = len(up), *(q.ravel() for q in np.meshgrid(np.arange(len(up) - 1), np.arange(around), indexing="ij"))
    k = (j + 1) % around
    c = lambda i, j: i * around + j
    F = np.r_[np.c_[c(i, j), c(i + 1, j), c(i + 1, k)], np.c_[c(i, j), c(i + 1, k), c(i, k)]]
    q = np.arange(around)
    F = np.r_[F, np.c_[np.full(around, len(P)), q, (q + 1) % around], np.c_[np.full(around, len(P) + 1), c(n - 1, (q + 1) % around), c(n - 1, q)]]
    P = np.r_[P, [[0, low - thick, 0], [0, high + thick, 0]]]
    return P + [side * x, 0, z], F.astype(np.int32)


def bench(high, front, wide=0.30, deep=0.45, edge=0.03):
    """-> corners, faces: the top of a seat whose front edge at z = front is rounded"""
    a = np.linspace(np.pi / 2, 0, 7)
    side = np.r_[np.c_[np.linspace(front - deep, front - edge, 22)[:-1], np.full(21, high)], np.c_[front - edge + edge * np.cos(a), high - edge + edge * np.sin(a)], [[front, high - 0.10]]]
    x = np.linspace(-wide, wide, 31)
    P = np.stack([np.repeat(x[:, None], len(side), 1), np.tile(side[:, 1], (31, 1)), np.tile(side[:, 0], (31, 1))], 2).reshape(-1, 3)
    i, j = (q.ravel() for q in np.meshgrid(np.arange(30), np.arange(len(side) - 1), indexing="ij"))
    c = lambda i, j: i * len(side) + j
    return P, np.r_[np.c_[c(i, j), c(i, j + 1), c(i + 1, j + 1)], np.c_[c(i, j), c(i + 1, j + 1), c(i + 1, j)]].astype(np.int32)


def closes(t):
    """metres that each arm has come in"""
    return 0.075 * (ease(t, 0.3, 1.5) - ease(t, 3.0, 4.0))


def ease(t, a, b):
    u = np.clip((t - a) / (b - a), 0, 1)
    return u * u * u * (10 - 15 * u + 6 * u * u)


def pose(what, t):
    """-> metres to go, axis, angle round it at the hip"""
    if what == "press":  # 7.5 cm towards glass that stands 1.2 cm away, waits, goes back
        return np.array([0, 0, 0.075 * (ease(t, 0.3, 1.5) - ease(t, 3.0, 4.0))]), "y", 0.0
    if what in ("run", "hop"):  # 4 cm up and down, 2.7 times a second as in a run; or twice, which is just how fast the breasts swing by themselves: the worst case
        many = 2.7 if what == "run" else 2.0
        return np.array([0, 0.04 * np.sin(2 * many * np.pi * (t - 0.6)) * ease(t, 0.6, 0.8) * (1 - ease(t, 2.4, 2.6) if what == "run" else 1 - ease(t, 2.1, 2.3)), 0]), "y", 0.0
    if what == "twist":  # 20 degrees to and fro, then a dead stop
        return np.zeros(3), "y", np.radians(20) * np.sin(2.4 * np.pi * (t - 0.6)) * ease(t, 0.6, 0.9) * (1 - ease(t, 2.3, 2.45))
    if what == "arms":  # the body stands still, and the arms squeeze
        return np.zeros(3), "y", 0.0
    if what == "lean":  # 80 degrees forward, waits, comes up
        return np.zeros(3), "x", np.radians(80) * (ease(t, 0.5, 1.5) - ease(t, 3.0, 4.0))
    raise ValueError(what)


LONG = dict(press=5.0, arms=5.0, run=4.4, hop=4.0, twist=4.0, lean=5.5)


def turn(axis, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]] if axis == "y" else [[1, 0, 0], [0, c, -s], [0, s, c]])


def placed(P, what, t):
    go, axis, angle = pose(what, t)
    return (P - HIP) @ turn(axis, angle).T + HIP + go


def glass_of(s):
    return s["X"][:, 2].max() + 0.012


def move(s, R, what, out, softer=1.0, skin=(SKIN, STIFFENS)):
    drive = lambda P, t: placed(P, what, max(0.0, t - BUILT))
    f = Flesh(s, R, drive=drive, softer=softer, skin=skin, glass=glass_of(s) if what == "press" else None, arms=(lambda t: closes(max(0.0, t - BUILT))) if what == "arms" else None)
    seen, first, t0 = [], round(BUILT / DT), time.time()
    many = first + round(LONG[what] / DT)
    for i in range(many):
        f.step()
        if i >= first and (i - first) % 4 == 0:
            seen.append(f.at(f.skin).astype(np.float32))
        if i % 60 == 59:
            print(f"{i + 1} of {many} steps, {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(out, Q=np.array(seen), what=what, dt=4 * DT)


def kept(file, own, M, took, **more):
    """own: steps x corners x 3, how far the skin is from where its bones would have it; as a sum of 160 shapes. M: where the bones are"""
    D = own.reshape(len(own), -1)
    e, V = np.linalg.eigh(D @ D.T)
    U = V[:, ::-1][:, :160]
    S = U.T @ D
    off = np.linalg.norm((U @ S - D).reshape(len(D), -1, 3), axis=2)
    half = file.with_suffix(".part.npz")
    np.savez(half, U=U.astype(np.float32), S=S.astype(np.float32), M=M.astype(np.float32), **more)
    half.rename(file)
    print(f"{file.stem}: {len(own) / 60:.1f} s in {took:.0f} s; kept to {1000 * np.sqrt((off**2).mean()):.3f} mm, {1000 * off.max():.2f} at worst", flush=True)


def follow(s, R, moves, folder, skin=(SKIN, STIFFENS)):
    """All movements of train/moves.py, one file each, to learn from; what is there already is left out, so it can be stopped and started at will.
    Kept is the skin as seen from the rib cage, 60 times a second, as a sum of shapes that is right to about 0.02 mm."""
    moves, folder, rim = np.load(moves), Path(folder), np.unique(s["skin"])
    folder.mkdir(parents=True, exist_ok=True)
    first = round(BUILT / DT)
    for name in moves["order"]:
        if (folder / f"{name}.npz").exists():
            continue
        M, seen, t0 = moves[name].astype(float), [], time.time()
        at = lambda t: M[min(max(round(t / DT) - first, 0), len(M) - 1)]
        f = Flesh(s, R, drive=lambda P, t: P @ at(t)[:, :3].T + at(t)[:, 3], skin=skin)
        try:
            for i in range(1, first + len(M)):  # after step i it is i * DT
                f.step()
                if i >= first and (i - first) % 2 == 0:
                    m = at(i * DT)
                    seen.append(((f.at(f.skin) - m[:, 3]) @ m[:, :3]).astype(np.float32))
        except RuntimeError as e:
            print(f"{name}: {e} after {len(seen) / 60:.1f} s", flush=True)
        if len(seen) < 60:
            continue
        kept(folder / f"{name}.npz", np.array(seen) - s["X"][rim], M[::2][: len(seen)], time.time() - t0)
        del f


# ---- pictures ----
def film(s, src, out):
    import imageio.v2 as io
    import pyvista as pv

    d, X = np.load(src), s["X"][np.unique(s["skin"])]
    what, tri = str(d["what"]), np.unique(s["skin"], return_inverse=True)[1].reshape(-1, 3)
    k = np.add.outer(np.arange(2048) // 32, np.arange(2048) // 32) % 2
    paint = pv.numpy_to_texture(np.where(k[..., None], [196, 190, 180], [128, 138, 146]).astype(np.uint8))
    uv = np.c_[np.arctan2(X[:, 0], X[:, 2] + 0.02) * 0.19 + 0.5, X[:, 1] / 0.9]
    p = pv.Plotter(off_screen=True, window_size=(720, 720))
    p.set_background("#1b2026", top="#6d8494")
    p.enable_anti_aliasing("ssaa")
    p.remove_all_lights()
    for at, i in (((1.5, 2.6, 2.5), 0.75), ((-2.5, 1.6, 1.5), 0.35), ((0, 2.5, -2.5), 0.35)):
        p.add_light(pv.Light(position=at, focal_point=(0, 1.2, 0), intensity=i, light_type="scene light"))
    p.camera_position = ((1.25, 0.90, 0.85), (0, 1.10, 0.17), (0, 1, 0)) if what == "lean" else ((0.95, 1.38, 1.2), (0, 1.2, 0.03), (0, 1, 0))
    p.camera.view_angle = 32
    if what == "press":
        p.add_mesh(pv.Cube(center=(0, 1.24, glass_of(s) + 0.004), x_length=0.6, y_length=0.44, z_length=0.006), color="#9fd6d6", opacity=0.28)
    w = io.get_writer(out, fps=round(1 / float(d["dt"])), codec="libx264", quality=7, macro_block_size=8)
    old = None
    for q in d["Q"]:
        m = pv.PolyData.from_regular_faces(q, tri)
        m.active_texture_coordinates = uv
        m["y0"], m["x0"] = X[:, 1], np.abs(X[:, 0])
        m = m.subdivide(1, "loop").compute_normals(split_vertices=False)
        m = m.clip_scalar(scalars="y0", value=1.448).clip_scalar(scalars="y0", value=1.004, invert=False).clip_scalar(scalars="x0", value=0.284)
        if old is not None:
            p.remove_actor(old)
        old = p.add_mesh(m, texture=paint, smooth_shading=True, specular=0.25, specular_power=20, ambient=0.12)
        w.append_data(p.screenshot(None, return_img=True))
    w.close()


def page(s, sources, out, shapes=48):
    """All movements as a few shapes that are mixed: what the skin does beside what its bones do. -> millimetres it is off"""
    rim, tri = np.unique(s["skin"], return_inverse=True)
    X, moves, rows = s["X"][rim], [], []
    for src in sources:
        d = np.load(src)
        what, dt = str(d["what"]), float(d["dt"])
        own, poses = [], []
        for i, q in enumerate(d["Q"]):
            go, axis, angle = pose(what, i * dt + DT)
            own.append((q - go - HIP) @ turn(axis, angle) + HIP - X)
            poses.append([round(float(v), 5) for v in (*go, angle * (axis == "x"), angle * (axis == "y"))])
        moves.append(dict(name=what, dt=dt, poses=poses))
        if what == "arms":
            moves[-1]["arms"] = [round(float(closes(i * dt + DT)), 5) for i in range(len(own))]
        rows.append(np.array(own).reshape(len(own), -1))
    A = np.concatenate(rows)
    u, l, v = np.linalg.svd(A, full_matrices=False)
    size = np.abs(v[:shapes]).max(1)
    B = np.round(v[:shapes] / size[:, None] * 32767).astype("<i2")
    C = (u[:, :shapes] * l[:shapes] * size).astype("<f4")
    off = np.linalg.norm((C @ (B / 32767) - A).reshape(-1, 3), axis=1)
    head = dict(points=len(X), faces=len(tri.reshape(-1, 3)), shapes=shapes, moves=moves, hip=HIP.tolist(), glass=float(glass_of(s)))
    data = json.dumps(head).encode()
    data += b" " * (-(len(data) + 1) % 4) + b"\n"  # numbers begin at a multiple of four
    data += X.astype("<f4").tobytes() + C.tobytes() + tri.astype("<u4").tobytes() + B.tobytes()
    Path(out).write_bytes(gzip.compress(data, 9, mtime=0))
    print(f"{shapes} shapes: off by {1000 * np.sqrt((off**2).mean()):.2f} mm (rms), {1000 * off.max():.1f} at worst; {Path(out).stat().st_size / 1e6:.1f} MB")


def stretched(a, b, faces):
    """how much longer each face got in its longest direction, from corners a to corners b"""
    e, g = (np.stack([x[faces[:, 1]] - x[faces[:, 0]], x[faces[:, 2]] - x[faces[:, 0]]], 2) for x in (a, b))
    u = e[:, :, 0] / np.linalg.norm(e[:, :, 0], axis=1)[:, None]
    v = e[:, :, 1] - (e[:, :, 1] * u).sum(1)[:, None] * u
    v /= np.linalg.norm(v, axis=1)[:, None]
    flat = np.einsum("ikn,ind->ikd", np.stack([u, v], 1), e)
    return np.linalg.svd(g @ np.linalg.inv(flat), compute_uv=False)[:, 0] - 1


def measure(s, R, sources):
    rim, tri = np.unique(s["skin"], return_inverse=True)
    X, breast = s["X"][rim], np.isin(rim, s["T"][s["breast"].astype(bool)])
    tri = tri.reshape(-1, 3)
    tri = tri[breast[tri].all(1)]
    say = lambda a: f"skin of the breasts longer than without gravity by {100 * a.mean():.0f} %, one place in twenty by {100 * np.quantile(a, 0.95):.0f} %"
    print("standing:", say(stretched(R[rim], X, tri)))
    tip = int(np.argmax(np.where(X[:, 0] > 0.02, X[:, 2], -9)))
    for src in sources:
        d = np.load(src)
        what, dt = str(d["what"]), float(d["dt"])
        own = []
        for i, q in enumerate(d["Q"]):
            go, axis, angle = pose(what, i * dt + DT)
            own.append(((q[tip] - go - HIP) @ turn(axis, angle) + HIP - X[tip]) * 1000)
        own = np.array(own)
        worst = max((stretched(R[rim], q, tri) for q in d["Q"][::2]), key=np.mean)
        print(f"{what}: tip beside the ribs, mm: sideways {own[:, 0].min():.0f} to {own[:, 0].max():.0f}, up {own[:, 1].min():.0f} to {own[:, 1].max():.0f}, forward {own[:, 2].min():.0f} to {own[:, 2].max():.0f}, {np.linalg.norm(own[-1]):.1f} at the end; at the worst moment {say(worst)}")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("do", choices=("rest", "move", "follow", "film", "page", "measure"))
    a.add_argument("blocks")
    a.add_argument("files", nargs="+")
    a.add_argument("--what", choices=tuple(LONG), default="lean")
    a.add_argument("--softer", type=float, default=1.0, help="breasts so many times softer; needs a rest shape of its own")
    a.add_argument("--skin", type=float, nargs=2, default=(SKIN, STIFFENS), metavar=("N/m", "STIFFENS"), help="needs a rest shape of its own")
    a = a.parse_args()
    s = trunk(a.blocks)
    if a.do == "rest":
        np.savez_compressed(a.files[0], R=rest(s, a.softer, a.skin))
    elif a.do == "move":
        move(s, np.load(a.files[0])["R"], a.what, a.files[1], a.softer, a.skin)
    elif a.do == "follow":
        follow(s, np.load(a.files[0])["R"], a.files[1], a.files[2], a.skin)
    elif a.do == "measure":
        measure(s, np.load(a.files[0])["R"], a.files[1:])
    elif a.do == "film":
        film(s, *a.files)
    else:
        page(s, a.files[1:], a.files[0])
