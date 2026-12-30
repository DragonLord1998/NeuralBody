"""The solid blocks: the file in flesh/ belongs to Alex as she is now, fills her without a gap, and weighs what she weighs. And a simulation can stand on them.

`solid` fills her anew (about a minute); that needs pip install "neuralbody[solid]" and is left out without it."""

import functools
import importlib.util
from pathlib import Path
from unittest import SkipTest

import numpy as np

from neuralbody.shape import measure, volume
from neuralbody.solid import BONE, GLAND, GLAND_PART, KINDS, MUSCLE, STUFF, angles, load, volumes
from people import alex, run

FILE = Path(__file__).resolve().parents[1] / "flesh" / "alex.blocks"


@functools.lru_cache
def file():
    return load(FILE)


def faces(T):
    f = np.sort(np.concatenate([np.delete(T, i, 1) for i in range(4)]), 1)
    return np.unique(f, axis=0, return_counts=True)


def test_file_is_for_this_alex():
    """the corners on the skin lie on the skin of the .glb of this engine"""
    about, d = file()
    c, s = alex(), measure(alex())
    assert about["points"] == len(c.file_points) and about["bones"] == list(c.names)
    f, many = faces(d["blocks"])
    rim = np.unique(f[many == 1])
    by = d["by"][rim] / np.maximum(d["by"][rim].sum(1, keepdims=True), 1)
    off = np.linalg.norm(d["at"][rim] - np.einsum("nk,nka->na", by, c.file_points[d["three"][rim]]), axis=1)
    print(f"corners on the skin: {len(rim)}, half of them within {1000 * np.median(off):.1f} mm of it, 95 % within {1000 * np.quantile(off, 0.95):.1f}, the furthest {1000 * off.max():.1f}")
    assert np.quantile(off, 0.95) < 0.0025 and off.max() < 0.02
    litres = 1000 * volumes(d["at"], d["blocks"]).sum()
    skin = 1000 * abs(volume(s.file_points, s.faces))
    print(f"blocks {litres:.1f} litres in the pose of the file, skin {skin:.1f}")
    assert abs(litres / skin - 1) < 0.02


def test_no_gap():
    _, d = file()
    T, v = d["blocks"], volumes(d["at"], d["blocks"])
    f, many = faces(T)
    rim = f[many == 1]
    e = np.sort(np.concatenate((rim[:, [0, 1]], rim[:, [1, 2]], rim[:, [2, 0]])), 1)
    closed = np.unique(e, axis=0, return_counts=True)[1]
    low, _ = angles(d["at"], T)
    soft = d["breast"] > 0
    print(f"{len(T)} blocks, {(v <= 0).sum()} turned over; every face has one or two: {many.max()}; the outside is closed: {(closed == 2).all()}")
    print(f"smallest angle in a block of the breasts: one in a hundred below {np.quantile(low[soft], 0.01):.0f} degrees, half above {np.median(low[soft]):.0f}")
    assert (v > 0).all() and many.max() == 2 and (closed == 2).all() and np.quantile(low[soft], 0.01) > 8


def test_what_they_are_made_of():
    from neuralbody.muscles import Muscles

    about, d = file()
    kind, v, soft = d["kind"], volumes(d["at"], d["blocks"]), d["breast"] > 0
    dense = np.array([STUFF[k]["dense"] for k in KINDS])
    kg = np.bincount(kind, v, len(KINDS)) * dense
    whole = measure(alex()).weight
    print(", ".join(f"{k} {m:.1f} kg" for k, m in zip(KINDS, kg)), f"; together {kg.sum():.1f}, Alex {whole:.1f}")
    assert abs(kg.sum() / whole - 1) < 0.03
    gland = v[kind == GLAND].sum() / v[soft].sum()
    print(f"gland: {100 * gland:.0f} % of the breasts")
    assert abs(gland - GLAND_PART) < 0.02 and soft[kind == GLAND].all()
    m = Muscles(alex())
    on = d["muscle"] < 255
    got, want = np.bincount(d["muscle"][on], v[on], m.n), m.volume
    off = np.abs(np.log(got * want.sum() / got.sum() / want))
    print(f"share of each of {m.n} muscles, against the table: half of them within {100 * (np.exp(np.median(off)) - 1):.0f} %, {(got == 0).sum()} without a block")
    assert (got > 0).all() and np.median(off) < 0.15 and (kind[on] == MUSCLE).all()


def test_ligaments():
    _, d = file()
    soft, hard = (np.unique(d["blocks"][k]) for k in (d["breast"] > 0, (d["kind"] == BONE) | (d["kind"] == 1) | (d["kind"] == MUSCLE)))
    c = d["cables"]
    long = np.linalg.norm(d["at"][c[:, 0]] - d["at"][c[:, 1]], axis=1)
    # every chain ends at something that carries it
    group = np.arange(len(d["at"]))
    for _ in range(60):
        low = np.minimum(group[c[:, 0]], group[c[:, 1]])
        np.minimum.at(group, c[:, 0], low), np.minimum.at(group, c[:, 1], low)
    chains = np.unique(group[c])
    held = np.isin(chains, group[hard])
    print(f"{len(c)} pieces of 1 to {1000 * long.max():.0f} mm in {len(chains)} nets, {held.sum()} of them held by muscle, rib or bone")
    assert held.all() and np.isin(c, np.r_[soft, hard]).mean() > 0.95 and set(np.unique(d["cable_kind"])) == {0, 1}


def test_solid():
    if any(importlib.util.find_spec(k) is None for k in ("igl", "mmgpy", "pyvista", "skimage", "tetgen", "trimesh")):
        raise SkipTest("solid: what makes blocks is not installed")
    import scipy.sparse as sp
    from scipy.sparse.linalg import cg

    from neuralbody.solid import Blocks

    b = Blocks(alex())
    assert abs(len(b.blocks) / len(file()[1]["blocks"]) - 1) < 0.02, "the file in flesh/ is not what the code makes now"
    A, (dense, _) = b.forces(), b.stuff()
    m = np.zeros(len(b.points))
    np.add.at(m, b.blocks, (dense * b.volume / 4)[:, None])
    free = np.zeros(len(m), bool)
    free[b.blocks[b.breast]] = True
    free[b.blocks[~b.breast]] = False
    i = np.flatnonzero(np.repeat(free, 3))
    K = A[i][:, i]
    for way in np.eye(3):
        load_ = (m[:, None] * 0.981 * way).ravel()[i]
        u, bad = cg(K, load_, rtol=1e-6, maxiter=3000, M=sp.diags(1 / K.diagonal()))
        U = np.zeros(3 * len(m))
        U[i] = u
        U = U.reshape(-1, 3)
        v = volumes(b.points + U, b.blocks)
        grown = v[b.breast].sum() / b.volume[b.breast].sum() - 1
        print(f"a tenth of its weight along {way.astype(int)}: the breast moves by {1000 * np.linalg.norm(U, axis=1).max():.1f} mm, volume {100 * grown:+.2f} %, {(v <= 0).sum()} blocks turned over")
        assert not bad and (v > 0).all() and abs(grown) < 0.005


if __name__ == "__main__":
    run(globals())
