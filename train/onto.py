"""What the two networks of train/learn.py know, carried over to the skin of Alex as every page draws it.

    PYTHONPATH=../NeuralCharacterEngine python train/onto.py ../NeuralCharacterEngine/examples/alex.glb alex.npz flesh/alex.flesh flesh/alex.learned \\
        chest.net.npz clips/ lower.net.npz clips.lower/

js/learned.js reads it. The slow simulation has a skin of its own; every point of the drawn one gets the shapes of the place of it that lies nearest. At the
edges of what was simulated the networks fade, and the springs of js/tissue.js go on from there. The largest and smallest number the networks were ever told,
and that they ever said, go along: beyond them nobody knows what they would do. The prepared file (alex.flesh) gets the name of the new one written in.
"""

import gzip
import json
import sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.spatial import cKDTree

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import chest  # noqa: E402
import forces  # noqa: E402
import learn  # noqa: E402
import lower  # noqa: E402

NEAR, FAR = 0.003, 0.008  # metres from the simulated skin: all of it, nothing
WAIST = 1.06, 1.13  # below only the one network, above only the other
KNEE = 0.44, 0.52
SWINGS = 0.006, 0.012  # metres: what swings by so much belongs to the breasts, however low it hangs
ROOM = 1.15  # times as far as in training
STEEP = 1.0, 2.0  # metres that the flesh moves more, a metre further on the skin: from here on it is a fold, and gets smoothed; wholly
SMOOTH = 30  # times
FRONT, GROIN = (0.02, 0.06), (0.78, 0.86, 1.02, 1.08)  # where that is done: the seat has no such folds


def ramp(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def nearest(P, x, F, look=24):
    """the places on the triangles that lie nearest: corners, shares, metres"""
    _, near = cKDTree(x[F].mean(1)).query(P, k=look)
    best, at, by = np.full(len(P), np.inf), np.zeros((len(P), 3), int), np.zeros((len(P), 3))
    dot = lambda u, v: (u * v).sum(1)
    for f in (F[near[:, k]] for k in range(look)):
        a, b, c = x[f[:, 0]], x[f[:, 1]], x[f[:, 2]]
        e, g, p = b - a, c - a, P - a
        ee, eg, gg, pe, pg = dot(e, e), dot(e, g), dot(g, g), dot(p, e), dot(p, g)
        D = np.maximum(ee * gg - eg * eg, 1e-18)
        v, w = (gg * pe - eg * pg) / D, (ee * pg - eg * pe) / D
        s, t, u = np.clip(pe / ee, 0, 1), np.clip(pg / gg, 0, 1), np.clip(dot(P - b, c - b) / dot(c - b, c - b), 0, 1)
        for q in (np.c_[1 - v - w, v, w], np.c_[1 - s, s, 0 * s], np.c_[1 - t, 0 * t, t], np.c_[0 * u, 1 - u, u]):
            r = np.linalg.norm(P - (q[:, :, None] * x[f]).sum(1), axis=1)
            i = (q >= -1e-9).all(1) & (r < best)
            best[i], at[i], by[i] = r[i], f[i], q[i]
    return at, by, best


def unfolded(S, z, P, faces, there):
    """In the groin of a deeply bent hip the simulated skin buckles into folds finer than the triangles that are drawn. There the shapes are evened out over the skin;
    how much, says how much more than its neighbours a place ever moves. -> the shapes, and how much each place was evened out"""
    n = len(P)
    a, b = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).T
    a, b = np.unique(np.sort(np.c_[a, b], 1), axis=0).T
    long = np.maximum(np.linalg.norm(P[a] - P[b], axis=1), 0.003)
    much = np.zeros(n)
    for k in range(0, len(z), 23):
        x = np.tensordot(z[k], S, 1)
        steep = np.linalg.norm(x[a] - x[b], axis=1) / long
        np.maximum.at(much, a, steep)
        np.maximum.at(much, b, steep)
    net = csr_matrix((np.r_[1 / long, 1 / long], (np.r_[a, b], np.r_[b, a])), (n, n))
    net = diags(1 / np.maximum(np.asarray(net.sum(1)).ravel(), 1e-9)) @ net
    much = ramp(much, *STEEP)
    for _ in range(4):
        much = np.maximum(much, 0.9 * (net @ much))  # and a little around it
    much = much * there
    flat = S.transpose(1, 0, 2).reshape(n, -1)
    for _ in range(SMOOTH):
        flat = flat + 0.5 * much[:, None] * (net @ flat - flat)
    return flat.reshape(n, len(S), 3).transpose(1, 0, 2), much


def flesh(path):
    """the arrays of a prepared file that are needed here"""
    data = gzip.open(path).read()
    end = data.index(b"\n") + 1
    head = json.loads(data[:end])
    kind, at, shape = head["arrays"]["one"][:3]
    return np.frombuffer(data, {"i": "<i4", "f": "<f4"}[kind], int(np.prod(shape)), end + at), head


def main():
    import nce

    character, blocks, prepared, out = sys.argv[1:5]
    c = nce.load(character)
    P = np.asarray(c.file_points)
    one, head = flesh(prepared)
    if len(one) != len(P):
        raise SystemExit("the prepared file is for another character")
    first = np.unique(one, return_index=True)[1]
    P = P[first]  # of the closed skin
    s = chest.trunk(blocks)
    s["at"] = s["X"]  # the trunk stands in the file as it does here, to 3 mm; `file_points` of a file that train/reshape.py made still have the old breasts
    pieces = []
    for name, s, net, clips in (("chest", s, *sys.argv[5:7]), ("lower", lower.piece(blocks), *sys.argv[7:9])):
        rim, F = np.unique(s["skin"], return_inverse=True)
        at, by, off = nearest(P, s["at"][rim], F.reshape(-1, 3))
        inside = (off < 3 * FAR).sum()
        if (off < FAR).sum() < 0.8 * inside:
            raise SystemExit(f"{name}: the simulated skin is not that of this character: {(off < FAR).sum()} of {inside} points near it lie on it")
        net, clips = dict(np.load(net)), [dict(np.load(p)) for p in sorted(Path(clips).glob("*.npz"))]
        learn.feels(clips)
        V, big = net.pop("shapes"), float(net.pop("big"))
        Z = [c["U"] @ (c["S"] @ V.T) / big for c in clips]
        told = np.concatenate([learn.loads(c) for c in clips])
        S = (V * big).reshape(len(V), -1, 3)
        S = (S[:, at] * by[None, :, :, None]).sum(2)
        z = np.concatenate(Z)
        swings = np.sqrt(sum((np.tensordot(z[k::97], S, 1) ** 2).sum(2).mean(0) for k in (0, 31)) / 2)
        touched = next((forces.places(s) for c in clips if "force" in c), None) if name == "chest" else None  # where the network feels what touches the skin
        pieces.append(dict(name=name, places=[] if touched is None else touched[1].round(5).tolist(), net=net, S=S, near=1 - ramp(off, NEAR, FAR), swings=swings * (off < FAR), z=z, told=told, clips=clips))
    a, b = pieces
    y = P[:, 1]
    a["share"] = a["near"] * np.maximum(ramp(y, *WAIST), ramp(a["swings"], *SWINGS))
    b["share"] = b["near"] * ramp(y, *KNEE) * (1 - ramp(y, *WAIST)) * (1 - a["share"])
    faces = one[np.asarray(c.faces)]
    b["S"], much = unfolded(b["S"], b["z"], P, faces, (b["near"] > 0) * ramp(P[:, 2], *FRONT) * ramp(y, *GROIN[:2]) * (1 - ramp(y, *GROIN[2:])))
    print(f"folds: {(much > 0.5).sum()} points evened out")
    names = head["bones"]
    say, body = [], b""
    for p, parts, about in ((a, [names.index("spine_3")], [learn.HIP]), (b, None, learn.LOWER)):
        if parts is None:
            parts = [names.index(n) for n in ("hips", "spine_1", "left_leg", "right_leg")]
        on = np.flatnonzero(p["share"] > 1e-3)
        T = p["S"][:, on] * p["share"][on][None, :, None]
        size = np.abs(T).max((1, 2))
        lo, hi = p["told"].min(0), p["told"].max(0)
        middle, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-6) * ROOM
        most = np.abs(p["z"]).max(0) * ROOM
        muscles = []
        if "names" in p["clips"][0]:
            have = [str(n) for n in p["clips"][0]["names"]]
            muscles = [[head["muscles"].index(n) for n in have if n.endswith(q) and any(k in n for k in g.split(","))] for g in learn.GROUPS.split("|") for q in ("_l", "_r")]
        layers = [[k, *np.atleast_2d(v).shape] if v.ndim > 1 else [k, len(v), 1] for k, v in p["net"].items()]
        say.append(dict(name=p["name"], points=len(on), shapes=len(T), parts=parts, about=np.asarray(about).tolist(), muscles=muscles, layers=layers, told=len(lo), **(dict(places=p["places"], near=forces.NEAR) if p["places"] else {})))
        body += b"".join(v.astype("<f4").tobytes() for v in (size, most, middle - half, middle + half, *p["net"].values()))
        body += on.astype("<i4").tobytes() + p["share"][on].astype("<f4").tobytes() + (P[on].astype("<f4").tobytes() if p["places"] else b"") + np.round(T / size[:, None, None] * 32767).astype("<i2").tobytes()
        body += b"\0" * (-len(body) % 4)
        print(f"{p['name']}: {len(on)} points of the skin, {(p['share'] > 0.99).sum()} of them wholly")
    # Where a hip bends, what the lower network says is as large as the folds that the bones make. Which way that skin looks can only be seen in the pose, so
    # the page has to know how these places, and those next to them, hang on the bones
    of = np.zeros(len(P), bool)
    of[np.unique(faces[(b["share"][faces] > 1e-3).any(1)])] = True
    of = np.flatnonzero(of)
    who, much = np.asarray(c.bones)[first][of], np.asarray(c.weights, float)[first][of]
    body += of.astype("<i4").tobytes() + who.astype("<i4").tobytes() + (much / much.sum(1, keepdims=True)).astype("<f4").tobytes()
    line = json.dumps(dict(learned_flesh=1, points=len(P), pieces=say, posed=[len(of), who.shape[1]])).encode()
    line += b" " * (-(len(line) + 1) % 4) + b"\n"
    Path(out).write_bytes(gzip.compress(line + body, 9, mtime=0))
    print(f"{out}: {Path(out).stat().st_size / 1e6:.2f} MB")
    named(prepared, Path(out).name)


def named(path, learned):
    """the prepared file says itself which file of networks belongs to it: so nobody asks for one that is not there, or takes one for another shape"""
    data = gzip.open(path).read()
    end = data.index(b"\n") + 1
    head = json.dumps(json.loads(data[:end]) | dict(learned=learned), separators=(",", ":")).encode()
    head += b" " * (-(len(head) + 1) % 4) + b"\n"
    Path(path).write_bytes(gzip.compress(head + data[end:], 9, mtime=0))


if __name__ == "__main__":
    main()
