"""The added fibres of train/fibres.patch against a sum by hand: a free bar that pulls along itself. Needs an NVIDIA card and the library with the patch.

    python tests/fibres_gpu.py

Nothing holds the bar, so its own firmness stands against the pull: for flesh that keeps its volume mu (1/l^2 - l) = k (l - s0), l: how long it is against rest."""

import ctypes
from pathlib import Path
import numpy as np
import uipc
from uipc import Engine, Logger, Scene, World, view
from uipc import constitution as law
from uipc import geometry as geo

MU, K, SLACK = 50e3, 100e3, 0.75
Logger.set_level(Logger.Level.Error)
engine = Engine("cuda", "/tmp/fibres")
world, c = World(engine), Scene.default_config()
c["dt"], c["gravity"], c["contact"]["enable"], c["newton"]["velocity_tol"] = 1 / 120, [[0.0]] * 3, 0, 0.001
scene = Scene(c)
nx, ny = 3, 13
P = np.stack(np.meshgrid(range(nx), range(ny), range(nx), indexing="ij"), -1).reshape(-1, 3) * 0.01
at = lambda i, j, k: (i * ny + j) * nx + k
T = []
for i in range(nx - 1):
    for j in range(ny - 1):
        for k in range(nx - 1):
            for a, b in ((0, 1), (1, 2), (2, 0)):
                for way in ((a, b), (b, a)):
                    q = [np.array([i, j, k])]
                    for w in (*way, 3 - a - b):
                        q.append(q[-1] + np.eye(3, dtype=int)[w])
                    T.append([at(*x) for x in q])
T = np.array(sorted(set(map(tuple, T))))
v = np.linalg.det(P[T[:, 1:]] - P[T[:, :1]])
T[v < 0] = T[v < 0][:, [0, 2, 1, 3]]
m = geo.tetmesh(P.astype(float), T.astype(np.int32))
geo.label_surface(m), geo.label_triangle_orient(m)
law.StableNeoHookean().apply_to(m, law.ElasticModuli.lame(100 * MU, MU), 1000.0)
slot = scene.objects().create("bar").geometries().create(m)[0]
world.init(scene)
lib = ctypes.CDLL(str(Path(uipc.__file__).parent / "_native/libuipc_backend_cuda.so"))
rows = np.tile([0, 1.0, 0, 0, SLACK], (len(T), 1))
where = lambda: np.array(view(slot.geometry().positions())).reshape(-1, 3)
for i in range(300):
    rows[:, 3] = K * min(i / 60, 1)
    lib.uipc_set_fibres(rows.ctypes.data_as(ctypes.c_void_p), len(rows))
    world.advance(), world.retrieve()
x = where()
long, wide = np.ptp(x[:, 1]) / 0.12, np.ptp(x[:, 0]) / 0.02
r = np.roots([1 + K / MU, -K * SLACK / MU, 0, -1])
want = float(r[(np.abs(r.imag) < 1e-9) & (r.real > 0)][0].real)
print(f"length {long:.4f} of rest, by hand {want:.4f}; width {wide:.4f}, by hand {want**-0.5:.4f}")
assert abs(long - want) < 0.01 and abs(wide - want**-0.5) < 0.01
print("ok")
