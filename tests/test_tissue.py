"""The network of the soft tissue: quiet when nothing moves, sagging when softer, never running away, the same in Python and in the browser."""

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from neuralbody import movements
from neuralbody.layer import Layer, regions
from neuralbody.shape import volume
from neuralbody.tissue import Tissue
from people import alex, frames, heavy, run, sam, who

HERE = Path(__file__).resolve().parents[1]


def test_points():
    """10 to 15 mm apart"""
    from scipy.spatial import cKDTree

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
        assert 0.004 < big < 0.12 and np.abs(grown).max() < 0.01 and rest < 5e-5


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
    """jumping jacks, which no training clip shows, on both characters, against the slow simulation (some of its points are kept in unseen.npz)"""
    sys.path.insert(0, str(HERE / "train"))
    from simulate import pose, scene

    kept = np.load(Path(__file__).with_name("unseen.npz"))
    springs = {k.removeprefix("springs_"): v for k, v in kept.items() if k.startswith("springs_")}
    for name, clip in (("Sam", "test_jacks"), ("Alex", "alex_test_jacks")):
        jacks(name, *scene(clip), kept[f"{clip}_points"], kept[f"{clip}_moved"].astype(float), springs, pose)


def jacks(who, c, layer, motion, firmer, points, true, springs, pose):
    bodies = dict(network=Tissue(None, layer=layer, firmer=firmer), springs=Tissue(None, layer=layer, firmer=firmer, network=False, weights=springs))
    off = {}
    for name, t in bodies.items():
        moved = []
        for k in range(2 * len(true)):
            t.step(c.matrices(*pose(c, motion, (k + 1) / 60)), 1 / 60)
            moved.append(1000 * t.u[0][points])
        size = np.sqrt((true[15:] ** 2).sum(2).mean())
        off[name] = np.sqrt(((np.array(moved)[::2] - true)[15:] ** 2).sum(2).mean()) / size
    print(
        f"{who}: soft points move by {size:.1f} mm; error of the network {100 * off['network']:.0f} %, of the best plain springs {100 * off['springs']:.0f} %"
    )
    assert off["network"] < 0.4 and off["network"] < 0.8 * off["springs"]


def test_browser():
    """js/tissue.js gives the same numbers (needs node)"""
    node = shutil.which("node")
    if not node:
        return print("no node here, not tested")
    c = alex()
    t = Tissue(c)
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
            const out = [];
            const start = process.cpuUsage().user;
            for (let i = 0; i < {len(M)}; i++) out.push(t.step(m.subarray(i * k, (i + 1) * k), 1 / 30).slice());
            console.log(((process.cpuUsage().user - start) / 1000 / {len(M)}).toFixed(1));
            writeFileSync('{d}/out.bin', Buffer.concat(out.map((v) => Buffer.from(v.buffer))));"""
        Path(f"{d}/run.mjs").write_text(code)
        js = subprocess.run([node, f"{d}/run.mjs"], capture_output=True, text=True, check=True).stdout.strip()
        got = np.fromfile(f"{d}/out.bin", np.float32).reshape(len(M), -1, 3)
    worst = 1000 * np.abs(got - np.array(want)).max()
    print(f"largest difference {worst:.4f} mm; a picture (two steps) costs {ms:.1f} ms in Python, {js} ms in JavaScript")
    assert worst < 0.05


if __name__ == "__main__":
    run(globals())
