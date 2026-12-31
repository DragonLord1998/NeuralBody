"""Gives a character the shape in which the slow simulation left the trunk, in every file that holds that shape.

    python train/reshape.py alex.npz hang.npz ../NeuralCharacterEngine flesh/alex.blocks new.npz

alex.npz: the solid blocks as they were made; hang.npz: P, where chest.py has the corners of the trunk now.
Changed: examples/alex.glb and creator/data/alex.* there (the slider "Breast size" carries the change, so a small breast hangs less), and alex.blocks here,
whose blocks keep what they are and only move. new.npz: the same blocks for chest.py. Afterwards, as after every change of the points:
python examples/suit_marks.py and python -m nce prepare there, npm run shapes in NeuralShaders, python -m neuralbody prepare."""

import gzip
import json
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree
import chest

FAR = 0.02  # metres: skin farther from the trunk's own than this does not move


def shift(npz, P):
    """how far every place of the skin goes, left and right alike"""
    s = chest.trunk(npz)
    k = np.unique(s["skin"])
    X, D = s["X"][k], P[k] - s["X"][k]
    tree = cKDTree(X)

    def at(p, D=D):
        q, i = tree.query(p, 4)
        w = 1 / (q + 2e-4) ** 2
        d = (D[i] * (w / w.sum(1, keepdims=True))[..., None]).sum(1)
        d[q[:, 0] > FAR] = 0
        return d

    even = (D + at(X * [-1, 1, 1]) * [-1, 1, 1]) / 2
    return lambda p: at(np.asarray(p, float), even)


def glb(path, by):
    b = bytearray(path.read_bytes())
    n = struct.unpack("<I", b[12:16])[0]
    j, base = json.loads(b[20 : 20 + n]), 28 + n

    def read(k):
        a = j["accessors"][k]
        v, wide = j["bufferViews"][a["bufferView"]], 3 if a["type"] == "VEC3" else 1
        kind = {5126: "<f4", 5125: "<u4", 5123: "<u2"}[a["componentType"]]
        return np.frombuffer(b, kind, a["count"] * wide, base + v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, wide)

    parts = j["meshes"][0]["primitives"]
    V, N = ([read(p["attributes"][k]).copy() for p in parts] for k in ("POSITION", "NORMAL"))
    off = np.cumsum([0] + [len(v) for v in V])
    A = np.concatenate(V).astype(float)
    F = np.concatenate([read(p["indices"]).reshape(-1, 3).astype(int) + o for p, o in zip(parts, off)])
    d = by(A)
    one = np.unique(np.round(A, 6), axis=0, return_inverse=True)[1].ravel()

    def normals(x):
        f, r = np.cross(x[F[:, 1]] - x[F[:, 0]], x[F[:, 2]] - x[F[:, 0]]), np.zeros((one.max() + 1, 3))
        for k in range(3):
            np.add.at(r, one[F[:, k]], f)
        return (r / np.maximum(np.linalg.norm(r, axis=1), 1e-12)[:, None])[one]

    # the normals keep what is special about them, such as hems
    n1 = np.concatenate(N) + normals(A + d) - normals(A)
    n1 /= np.maximum(np.linalg.norm(n1, axis=1), 1e-9)[:, None]
    moved = np.linalg.norm(d, axis=1) > 1e-5
    for k, p in enumerate(parts):
        on, part = moved[off[k] : off[k + 1]], slice(off[k], off[k + 1])
        V[k][on], N[k][on] = (A + d)[part][on], n1[part][on]
        for name, x in (("POSITION", V[k]), ("NORMAL", N[k])):
            read(p["attributes"][name])[:] = x
            if name == "POSITION":
                a = j["accessors"][p["attributes"][name]]
                a["min"], a["max"] = [float(q) for q in x.min(0)], [float(q) for q in x.max(0)]
    head = json.dumps(j, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    body = bytes(b[20 + n :])
    path.write_bytes(bytes(b[:8]) + struct.pack("<III", 20 + len(head) + len(body), len(head), 0x4E4F534A) + head + body)
    print(f"{path}: {moved.sum()} points moved, {1000 * np.linalg.norm(d, axis=1).max():.0f} mm at most")


def calm(B, read, meta, who, X, below=0.02, rounds=30):
    """No slider may turn a triangle of the suit over: there its shift is evened out with that of the neighbours. X stays as it is."""
    points = read("points")
    suit = next(d for d in meta["draws"] if meta["materials"][d["material"]]["name"] == "Suit")
    T = read("triangles").reshape(-1, 3)[suit["first"] // 3 : (suit["first"] + suit["count"]) // 3].astype(int)
    one = np.unique(np.round(X, 6), axis=0, return_inverse=True)[1].ravel()
    n, t = one.max() + 1, one[T]
    e = np.unique(np.sort(np.concatenate((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]])), 1), axis=0)
    A = coo_matrix((np.ones(2 * len(e)), (e.ravel(), e[:, ::-1].ravel())), (n, n)).tocsr()
    A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    turned = lambda P: np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    first, center = turned(X), np.zeros((n, 3))
    center[one] = X
    for i, s in enumerate(meta["sliders"][: B.shape[1]]):
        v = s["value"]
        was, D = B[:, i].copy(), np.zeros((len(X), 3))
        for k in range(rounds):
            D[who] = B[:, i]
            bad = np.zeros(len(T), bool)
            for end in (s["low"], s["high"]):
                bad |= (first * turned(X + (end - v) * D)).sum(1) <= 0
            if not bad.any():
                break
            far = cKDTree(center[np.unique(t[bad])]).query(center)[0]
            w = np.exp(-((far / below) ** 2))[:, None] * (far < 2 * below)[:, None]
            d = np.zeros((n, 3))
            d[one] = D
            for _ in range(3):
                d += w * (A @ d - d)
            B[:, i] = np.where((w > 0)[one][who], d[one][who], B[:, i])
        D[who] = B[:, i]
        for end in ("low", "high"):  # what cannot be evened out: the slider ends sooner
            while (((first * turned(X + (s[end] - v) * D)).sum(1)) <= 0).any():
                s[end] = round(v + 0.9 * (s[end] - v), 2)
                print(f"{s['name']}: {end} is now {s[end]}")
        print(f"{s['name']}: {bad.sum()} triangles turned over, evened out by {1000 * abs(max(s['high'] - v, v - s['low'], key=abs)) * np.linalg.norm(B[:, i] - was, axis=1).max():.1f} mm at most") if k else None
        points[who, :3] -= ((B[:, i] - was) * v).astype(np.float32)


def creator(folder, by, name="Breast size"):
    meta, b = json.loads((folder / "alex.json").read_text()), bytearray((folder / "alex.bin").read_bytes())
    kinds = dict(float32="<f4", uint32="<u4", int32="<i4", uint16="<u2", int16="<i2", uint8="u1")
    read = lambda k: np.frombuffer(b, kinds[meta["arrays"][k]["type"]], int(np.prod(meta["arrays"][k]["shape"])), meta["arrays"][k]["offset"]).reshape(meta["arrays"][k]["shape"])
    x = read("points")[:, :3].astype(float)
    for q in meta["blocks"]:
        value = [s["value"] for s in meta["sliders"][q["start"] : q["start"] + q["count"]]]
        x[read(q["name"] + "_vertices")] += np.einsum("ncd,c->nd", read(q["name"])[:, : q["count"]], value * read(q["name"] + "_scale").astype(float) / 32767)
    d = by(x)
    X = x + d
    q = meta["blocks"][0]
    c = [s["name"] for s in meta["sliders"]].index(name) - q["start"]
    table, scale, who = read(q["name"]), read(q["name"] + "_scale"), read(q["name"] + "_vertices")
    assert np.abs(np.delete(d, who, 0)).max() < 1e-5, "a point moves that no slider reaches"
    B = table[:, : q["count"]] * (scale.astype(float) / 32767)[None, :, None]
    B[:, c] += d[who] / meta["sliders"][c]["value"]
    calm(B, read, meta, who, X)
    for i in range(q["count"]):
        scale[i] = np.abs(B[:, i]).max()
        table[:, i] = np.round(B[:, i] / scale[i] * 32767)
    # the waist is measured where the trunk is thin, and that has to be under the breasts
    front = X[(np.abs(X[:, 0]) < 0.12) & (X[:, 2] > 0.05)]
    low = min(y for y in np.arange(1.08, 1.2, 0.005) if front[np.abs(front[:, 1] - y) < 0.006][:, 2].max() > 0.12)
    edge = np.unique(read("tape_waist"))
    meta["carriers"]["waist"] = int(edge[np.argmin(np.linalg.norm(X[edge] - [0.022, low - 0.025, -0.047], axis=1))])
    meta["made"] = "alex 2026-12-31, points only"
    (folder / "alex.bin").write_bytes(b)
    (folder / "alex.json").write_text(json.dumps(meta, ensure_ascii=False))
    print(f"{folder}: {(np.linalg.norm(d, axis=1) > 1e-5).sum()} points moved")
    return x


def blocks(npz, P, path, out):
    from neuralbody.solid import morton

    d, s = dict(np.load(npz)), chest.trunk(npz)
    k = cKDTree(d["points"]).query(s["X"])[1]
    assert np.abs(d["points"][k] - d["file_points"][k]).max() < 3e-3, "the trunk is posed otherwise in the file"
    order = morton(d["file_points"])  # that of the .blocks
    for name in ("points", "file_points"):
        d[name] = d[name].copy()
        d[name][k] += P - s["X"]
    print(f"{out}: the flattest block keeps {(chest.volumes(P, s['T']) / s['volume']).min():.2f} of its volume")
    np.savez_compressed(out, **d)
    data = bytearray(gzip.decompress(path.read_bytes()))
    end = data.index(b"\n") + 1
    kind, at, shape, *_ = json.loads(data[: end - 1])["arrays"]["at"]
    assert kind == "f"
    x = np.frombuffer(data, "<f4", int(np.prod(shape)), end + at).reshape(shape)
    old = np.load(npz)["file_points"][order]
    x_ = x.T if x.shape[0] == 3 else x
    assert np.abs(x_ - old).max() < 1e-4, "these blocks are not those of the .npz"
    x_[:] = d["file_points"][order]
    path.write_bytes(gzip.compress(bytes(data), 9, mtime=0))


if __name__ == "__main__":
    npz, hang, engine, solid, out = sys.argv[1:]
    P = np.load(hang)["P"].astype(float)
    by = shift(npz, P)
    blocks(npz, P, Path(solid), out)
    glb(Path(engine) / "examples/alex.glb", by)
    creator(Path(engine) / "creator/data", by)
