"""Gives a character fuller legs, in every file that holds the shape: the skin goes out by so much on each side, the bones stay, the flesh between them follows.

    python train/legs.py alex.npz ../NeuralCharacterEngine flesh/alex.blocks new.npz

Files as in reshape.py. OUT was read off tailored pictures of Alex, less what the fabric adds; most of it is on the outside, so the thighs do not rub.
Afterwards, as after every change of the points: python examples/suit_marks.py and python -m nce prepare there, npm run shapes in NeuralShaders,
python -m neuralbody prepare."""

import gzip
import json
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
import reshape

# height in metres: how many centimetres the skin goes out at the outside, the inside, the front and the back of a leg
OUT = {
    0.07: (0, 0, 0, 0), 0.10: (0.1, 0.1, 0, 0.1), 0.17: (0.5, 0.4, 0.2, 0.4), 0.24: (0.9, 0.6, 0.3, 0.7), 0.32: (1.2, 0.8, 0.3, 1.2),
    0.40: (1.3, 1.0, 0.4, 1.5), 0.48: (1.4, 0.9, 0.5, 1.2), 0.547: (1.6, 0.8, 0.6, 0.9), 0.60: (2.2, 0.9, 0.9, 1.0), 0.68: (2.9, 0.6, 1.1, 1.3),
    0.74: (3.2, 0, 1.1, 1.3), 0.80: (3.0, 0, 0.9, 1.1), 0.85: (2.7, 0, 0.6, 0.8), 0.90: (2.3, 0, 0.3, 0.4), 0.95: (1.6, 0, 0.1, 0.1), 1.05: (0, 0, 0, 0),
}  # fmt: skip
KNEE, CALF = (0.097, -0.012), (0.097, -0.03)  # the middle of the leg, x and z


def by(p):
    p = np.asarray(p, float)
    side = np.where(p[:, 0] < 0, -1.0, 1.0)
    y = np.clip(p[:, 1], 0.07, 1.05)
    a, b, f, r = PchipInterpolator(list(OUT), np.array(list(OUT.values())) / 100)(y).T
    low = np.clip((0.55 - y) / 0.15, 0, 1)
    low = low * low * (3 - 2 * low)
    x = np.abs(p[:, 0]) - (KNEE[0] * (1 - low) + CALF[0] * low)
    z = p[:, 2] - (KNEE[1] * (1 - low) + CALF[1] * low)
    n = np.maximum(np.hypot(x, z), 0.02)
    u, w = x / n, z / n
    soft = lambda t, out, back: (out + back) / 2 * t + (out - back) / 2 * t * t  # out at t = 1, back at t = -1, without an edge between
    d = np.zeros_like(p)
    d[:, 0] = side * soft(u, a, b) * np.clip(np.abs(p[:, 0]) / 0.01, 0, 1)
    d[:, 2] = soft(w, f, r)
    off = np.clip((np.abs(p[:, 0]) - 0.2) / 0.06, 0, 1)  # hands hang beside the thighs in some files
    return d * ((1 - off) * ((p[:, 1] > 0.07) & (p[:, 1] < 1.05)))[:, None]


def creator(folder):
    """here the legs are part of the body itself: every slider stands where it stood"""
    meta, b = json.loads((folder / "alex.json").read_text()), bytearray((folder / "alex.bin").read_bytes())
    kinds = dict(float32="<f4", uint32="<u4", int32="<i4", uint16="<u2", int16="<i2", uint8="u1")
    a = lambda k: meta["arrays"][k]
    read = lambda k: np.frombuffer(b, kinds[a(k)["type"]], int(np.prod(a(k)["shape"])), a(k)["offset"]).reshape(a(k)["shape"])
    x = read("points")[:, :3].astype(float)
    d = by(x)
    read("points")[:, :3] += d.astype(np.float32)
    meta["made"] = "alex 2027-01-01, points only"
    (folder / "alex.bin").write_bytes(b)
    (folder / "alex.json").write_text(json.dumps(meta, ensure_ascii=False))
    print(f"{folder}: {(np.linalg.norm(d, axis=1) > 1e-5).sum()} points moved")


def volumes(x, t):
    a, b, c, d = (x[t[:, k]] for k in range(4))
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6


def blocks(npz, path, out):
    from neuralbody.solid import morton

    d = dict(np.load(npz, allow_pickle=True))
    x, t = d["file_points"].astype(float), d["blocks"]
    skin, bone = np.zeros(len(x), bool), np.zeros(len(x), bool)
    skin[np.unique(d["skin"])] = True
    bone[np.unique(t[d["kind"] == [str(k) for k in d["kinds"]].index("bone")])] = True
    far = (x[:, 1] < 0.07) | (x[:, 1] > 1.05)
    held = skin | bone | far
    D = np.where((skin & ~bone)[:, None], by(x), 0)
    # the flesh in between: as even as it can be
    e = np.concatenate([t[:, [i, j]] for i in range(4) for j in range(4) if i != j])
    w = 1 / np.maximum(np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1), 1e-3) ** 2
    A = coo_matrix((w, (e[:, 0], e[:, 1])), (len(x),) * 2).tocsr()
    L = diags(np.asarray(A.sum(1)).ravel()) - A
    free = ~held & (np.asarray(A.sum(1)).ravel() > 0)
    D[free] = spsolve(L[free][:, free].tocsc(), -L[free][:, held] @ D[held])
    was = volumes(x, t)
    for _ in range(40):  # thin blocks that would turn over move as one
        bad = volumes(x + D, t) < 0.2 * was
        if not bad.any():
            break
        D[t[bad].ravel()] = np.repeat(D[t[bad]].mean(1), 4, 0)
    new = x + D
    left = volumes(new, t) / was
    print(f"{out}: blocks keep {left.min():.2f} to {left.max():.2f} of their volume, {(left < 0.2).sum()} under a fifth")
    # in the pose of `points` the same shift goes along with its bones
    k = np.linalg.norm(d["points"] - x, axis=1)
    print(f"the legs of `points` stand up to {1000 * k[(x[:, 1] < 1.05) & (np.abs(x[:, 0]) < 0.2)].max():.1f} mm from the file")
    order = morton(d["file_points"])
    old = d["file_points"][order].copy()  # elsewhere the .npz may be older than the .blocks, so only the shift goes over
    d["points"], d["file_points"] = (d["points"] + D).astype(d["points"].dtype), new.astype(d["file_points"].dtype)
    np.savez_compressed(out, **d)
    data = bytearray(gzip.decompress(path.read_bytes()))
    end = data.index(b"\n") + 1
    kind, at, shape, *_ = json.loads(data[: end - 1])["arrays"]["at"]
    assert kind == "f"
    q_ = np.frombuffer(data, "<f4", int(np.prod(shape)), end + at).reshape(shape)
    q = q_.T if q_.shape[0] == 3 else q_
    legs = old[:, 1] < 1.05
    assert np.abs(q - old)[legs].max() < 1e-3, "these blocks are not those of the .npz"
    q += D[order]
    path.write_bytes(gzip.compress(bytes(data), 9, mtime=0))


if __name__ == "__main__":
    npz, engine, solid, out = sys.argv[1:]
    blocks(npz, Path(solid), out)
    reshape.glb(Path(engine) / "examples/alex.glb", by)
    creator(Path(engine) / "creator/data")
