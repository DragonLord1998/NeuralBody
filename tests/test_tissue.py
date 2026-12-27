"""The soft tissue: quiet when nothing moves, sagging when softer, never running away, the same in Python and in the browser."""

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from scipy.spatial import cKDTree

from neuralbody import movements
from neuralbody.layer import Layer, regions
from neuralbody.shape import volume
from neuralbody.tissue import NETWORK, Tissue
from people import alex, frames, heavy, run, sam, who

HERE = Path(__file__).resolve().parents[1]


def test_points():
    """10 to 15 mm apart"""
    for c in (sam(), heavy(), alex()):
        l = Layer(c)
        near = 1000 * cKDTree(l.points).query(l.points, 2)[0][:, 1]
        print(f"{who(c)}: {len(near)} points, the next one {np.median(near):.1f} mm away (95 % below {np.percentile(near, 95):.1f} mm)")
        assert 9 < np.median(near) < 15


def test_hangs_as_modelled():
    """standing still, everything has the shape of the file; only a deep chest hangs a little by its own weight, and what is made softer"""
    for c in (sam(), alex()):
        still = c.matrices(np.swapaxes(c.made, 1, 2), c.file_joints)  # the pose of the file
        down = {}
        for softer in (None, dict(belly=1.6)):
            t = Tissue(c, softer=softer)
            for _ in range(60):
                move = t.step(still, 1 / 60)
            r = regions(t.layer.shape, t.layer.shape.points, t.layer.shape.normal, t.layer.shape.segment)
            down[softer is not None] = {k: -1000 * move[r[k] > 0.3, 1].min() for k in ("belly", "chest", "thighs")}
            assert softer or np.abs(move[(r["thighs"] > 0.3) | (r["calves"] > 0.3)]).max() < 5e-4  # the file shows these as they hang
        print(
            f"{who(c)}: the chest hangs {down[0]['chest']:.1f} mm lower than on a firm body, a belly made 1.6 times softer {down[1]['belly']:.1f} mm"
        )
        assert 0.3 < down[0]["chest"] < 25 and 0.5 < down[1]["belly"] < 12


def test_moves_and_settles():
    for c in (heavy(), alex()):
        t = Tissue(c)
        s, big, grown = t.layer.shape, 0, []
        still = volume(s.points, s.faces)
        for turns, places in frames(c, movements.jumps(c, 2.0)):
            move = t.step(c.matrices(turns, places), 1 / 60)
            big = max(big, np.linalg.norm(move, axis=1).max())
            grown.append(volume(s.points + move, s.faces) / still - 1)
        at = c.matrices(turns, places)
        for _ in range(180):
            move = t.step(at, 1 / 60)
        before = t.step(at, 1 / 60).copy()
        rest = np.abs(t.step(at, 1 / 60) - before).max()
        print(
            f"{who(c)}, jumping: up to {1000 * big:.1f} mm, volume of the body within {100 * np.abs(grown).max():.2f} %; 3 s later it moves {1e6 * rest:.1f} um a step"
        )
        assert 0.004 < big < 0.12 and np.abs(grown).max() < 0.015 and rest < 5e-5


def test_skin_does_not_fold():
    """in a jump hardly a face of the skin turns over against how it lay before"""
    for c, apart in ((heavy(), 0.020), (alex(), 0.020), (alex(), 0.0105)):
        t = Tissue(c, apart=apart)
        s, turned, plain = t.layer.shape, [], []
        out = lambda x: np.cross(x[s.faces[:, 1]] - x[s.faces[:, 0]], x[s.faces[:, 2]] - x[s.faces[:, 0]])
        still, stretched = out(s.points), t.layer.spread()
        for k, (turns, places) in enumerate(frames(c, movements.jumps(c, 1.0))):
            move = t.step(c.matrices(turns, places), 1 / 60)
            if k % 3 == 0:
                turned.append(((out(s.points + move) * still).sum(1) < 0).sum())
                plain.append(((out(s.points + stretched @ t.moved) * still).sum(1) < 0).sum())
        print(
            f"{who(c)}, points {1000 * apart:.1f} mm apart: at most {max(turned)} of {len(s.faces)} faces turn over, {max(plain)} if skin is not evened out"
        )
        assert max(turned) <= 12 and max(turned) <= max(plain)


def test_never_runs_away():
    c, dice = alex(), np.random.default_rng(0)
    t = Tissue(c)
    turns, places = next(frames(c, movements.stand(c)))
    for k in range(400):  # shaken by up to 5 cm from picture to picture (more than 10 g), with pictures of uneven length
        move = t.step(c.matrices(turns, places + dice.uniform(-0.05, 0.05, 3)), dice.choice([1 / 120, 1 / 60, 1 / 30, 0.2]))
        assert np.isfinite(move).all() and np.linalg.norm(move, axis=1).max() < 1.8 * t.net.most.max()
    for _ in range(240):
        move = t.step(c.matrices(turns, places), 1 / 60)
    assert np.abs(move).max() < 0.03


def test_any_region():
    c = sam()
    t = Tissue(c, use=("forearms", "back"))
    on = np.abs(t.lay).sum(1).A1 > 0 if hasattr(np.abs(t.lay).sum(1), "A1") else np.asarray(np.abs(t.lay).sum(1)).ravel() > 0
    for k, (turns, places) in enumerate(frames(c, movements.jumps(c, 1.0))):
        move = t.step(c.matrices(turns, places), 1 / 60)
    assert np.abs(move[~on]).max() == 0 and np.abs(move[on]).max() > 1e-4


def test_unseen_movement():
    """jumping jacks, which no training clip shows, and running, quicker than in any of them, against the slow simulation. That one knows only the
    left half of a body. Here the whole body moves, once as in the simulation to look at the left side, once as in a mirror to look at the right one, with points strewn in two
    ways (0: as everybody gets them). unseen.npz keeps the reference for places on the skin, not for numbered points: the numbers change with the
    smallest change of the character"""
    sys.path.insert(0, str(HERE / "train"))
    from simulate import TABLE, firmness, pose, scene

    kept = np.load(Path(__file__).with_name("unseen.npz"))
    usual, other, coarse = (0.0105, 0), (0.0105, 5), (0.020, 0)
    for name, clip, nets in (
        ("Sam, jumping jacks", "test_jacks", (usual, other, coarse)),
        ("heavy, running", "test_run", (usual,)),
        ("Alex, jumping jacks", "alex_test_jacks", (usual, other, coarse)),
        ("Alex, running", "alex_test_run", (usual,)),
    ):
        c, _, motion, _ = scene(clip)
        places, true = kept[f"{clip}_places"], kept[f"{clip}_moved"].astype(float)
        print(f"{name}: soft skin moves by {np.sqrt((true[15:] ** 2).sum(2).mean()):.1f} mm; error on the left and on the right")
        sides = [([c.matrices(*pose(c, motion, (k + 1) / 60, m)) for k in range(2 * len(true))], np.array([1 - 2 * m, 1, 1])) for m in (0, 1)]
        for apart, seed in nets:
            layer = Layer(c, shallow=clip in TABLE, apart=apart, seed=seed)
            off = {}
            for network in (False, True):
                for moves, mirror in sides:
                    t = Tissue(None, layer=layer, firmer=firmness(clip, layer), network=network)
                    moved = 1000 * np.array([t.step(m, 1 / 60) for m in moves])[::2]
                    far, i = cKDTree(layer.shape.file_points).query(places * mirror)
                    there = far < 0.004  # the character may have changed a little since, and nobody is quite the same on both sides
                    assert there.mean() > 0.6, f"{name}: another shape than in unseen.npz, simulate the test clips again, then train.py --sample"
                    want = (true[:, there] * mirror)[15:]
                    wrong = ((moved[15:, i[there]] - want) ** 2).sum(2).mean() / (want**2).sum(2).mean()
                    off.setdefault(network, []).append(100 * np.sqrt(wrong))
            s, w = off[False], off[True]
            print(f"    points {1000 * apart:.1f} mm apart, strewn {seed}: springs {s[0]:.0f} and {s[1]:.0f} %, network {w[0]:.0f} and {w[1]:.0f} %")
            assert max(s) < 55 and abs(s[0] - s[1]) < 8
            assert not NETWORK or max(w) < min(s)  # it is only used if it is better on both sides


def test_browser():
    """js/tissue.js gives the same numbers (needs node)"""
    node = shutil.which("node")
    if not node:
        return print("no node here, not tested")
    for apart in (0.0105, 0.020):
        for network in (False, True):
            browser(node, apart, network)


def browser(node, apart, network):
    c = alex()
    t = Tissue(c, apart=apart, network=network)
    if network:  # and with the options, too
        t.bears = 3.0
        t.soften(1.4)
    M = np.array([c.matrices(*f) for f in frames(c, movements.jumps(c, 1.5), 30)], np.float32)
    want, begun = [], time.process_time()
    for m in M:
        want.append(t.step(m, 1 / 30)[t.layer.shape.one])
    ms = 1000 * (time.process_time() - begun) / len(M)
    with tempfile.TemporaryDirectory() as d:
        t.save(f"{d}/alex.tissue")
        M.tofile(f"{d}/m.bin")
        code = f"""
            import {{ readFileSync, writeFileSync }} from 'node:fs';
            import {{ Tissue }} from {json.dumps((HERE / "js" / "tissue.js").as_uri())};
            const cut = (p) => {{ const b = readFileSync(p); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); }};
            const t = new Tissue(cut('{d}/alex.tissue')), m = new Float32Array(cut('{d}/m.bin')), k = m.length / {len(M)};
            if (t.network) {{ t.bears = 3; t.soften(1.4); }}
            const out = [];
            const start = process.cpuUsage().user;
            for (let i = 0; i < {len(M)}; i++) out.push(t.step(m.subarray(i * k, (i + 1) * k), 1 / 30).slice());
            console.log(((process.cpuUsage().user - start) / 1000 / {len(M)}).toFixed(1));
            writeFileSync('{d}/out.bin', Buffer.concat(out.map((v) => Buffer.from(v.buffer))));"""
        Path(f"{d}/run.mjs").write_text(code)
        js = subprocess.run([node, f"{d}/run.mjs"], capture_output=True, text=True, check=True).stdout.strip()
        got = np.fromfile(f"{d}/out.bin", np.float32).reshape(len(M), -1, 3)
    worst = 1000 * np.abs(got - np.array(want)).max()
    print(
        f"{t.net.n} points, {'network' if network else 'springs'}: largest difference {worst:.4f} mm; a picture (two steps) costs {ms:.1f} ms in Python, {js} ms in JavaScript"
    )
    assert worst < 0.05


if __name__ == "__main__":
    run(globals())
