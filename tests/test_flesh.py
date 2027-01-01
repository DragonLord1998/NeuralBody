"""The file for a web page and js/flesh.js that uses it: does all of it do what the bodies here do?"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from people import alex, flesh_file, frames, head, need_node, run, sam, strewn

from neuralbody import flesh, movements
from neuralbody.breath import Breath
from neuralbody.muscles import Muscles
from neuralbody.shape import SEGMENTS
from neuralbody.tissue import firmer

HERE = Path(__file__).resolve().parents[1]


def test_ready_files():
    """the files in flesh/ are for the example characters as the engine has them today"""
    for name, c in (("alex", alex()), ("sam", sam())):
        about, middles = head(flesh_file(c))
        assert about["neural_flesh"] == 2 and about["bones"] == list(c.names) and about["arrays"]["one"][2] == [len(c.file_points)]
        far = np.linalg.norm(middles - flesh.total(c.file_points), axis=1).max()
        assert far < 1e-4, f"{name}.glb has changed by {1000 * far:.1f} mm: python -m neuralbody prepare it again"


def mesh(c, folder, name):
    """points, normals and faces as a page has them, and somebody who stands"""
    x, f = np.asarray(c.file_points, float), np.asarray(c.faces)
    n = np.zeros_like(x)
    flat = np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], flat)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    parts = x.astype("<f4"), n.astype("<f4"), f.astype("<u4")
    (folder / f"{name}.mesh").write_bytes(b"".join(p.tobytes() for p in parts))
    leg = [c.names.index(b) if isinstance(b, str) else int(b) for b in (c.roles["shin_l"], c.roles["foot_l"])]
    turns, places = next(frames(c, movements.jumps(c, 1.0)))
    stand = c.matrices(turns, places).ravel().tolist()
    calm = c.matrices(*next(frames(c, movements.stand(c, 1.0)))).ravel().tolist()  # ready to jump, and at rest
    (folder / f"{name}.json").write_text(json.dumps(dict(points=len(x), faces=len(f), stand=stand, calm=calm, names=c.names, leg=leg)))


def test_page():
    """js/flesh.js, its worker and js/skin.js (needs node)"""
    node = need_node()
    c = alex()
    M = np.array([c.matrices(*f) for f in frames(c, movements.jumps(c, 2.0), 30)], np.float32)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for name, who in (("alex", c), ("sam", sam())):
            mesh(who, d, name)
            shutil.copy(flesh_file(who), d / f"{name}.flesh")
        M.tofile(d / "moves.bin")
        done = subprocess.run([node, HERE / "tests" / "flesh.mjs", d], capture_output=True, text=True)
        print(done.stdout.rstrip(), done.stderr[-2000:])
        assert done.returncode == 0
        got = 1000 * np.fromfile(d / "offsets.bin", np.float32).reshape(len(M), -1, 3)
    t = flesh.calmest(c, flesh.APART, strewn=strewn(c))  # the points strewn as they are in the file
    t.soften(1.6)
    k = flesh.Chest(c)
    way = k.set(0.4e-3)
    made = np.einsum("nk,nkab->nab", k.shape.weights, c.made[k.shape.bones])
    air = np.einsum("nba,nb->na", made, way)[k.shape.one]
    want = 1000 * (np.array([t.step(m, 1 / 30)[k.shape.one] for m in M]) + air)
    worst = np.linalg.norm(got - want, axis=2).max()
    print(f"    flesh 1.6 times softer, in a jump: at most {worst:.2f} mm between the page and Python")
    assert worst < 0.3  # the page has the breath as a mixture of three ways to move, and numbers of half the size


def test_learned():
    """the networks that copy the slow simulation, on the whole Alex: js/learned.js (needs node)"""
    node, c = need_node(), alex()
    M = [c.matrices(*f) for m in (movements.jumps(c, 2.0), movements.squats(c, 2.0)) for f in frames(c, m, 30)]
    with tempfile.TemporaryDirectory() as d:
        mesh(c, Path(d), "alex")
        np.array(M, np.float32).tofile(Path(d) / "moves.bin")
        done = subprocess.run([node, HERE / "tests" / "learned.mjs", d, flesh_file(c)], capture_output=True, text=True)
    print(done.stdout.rstrip(), done.stderr[-2000:])
    assert done.returncode == 0


def test_asks_again():
    """a server that is busy for a moment does not stop a page (needs node)"""
    done = subprocess.run([need_node(), HERE / "tests" / "again.mjs"], capture_output=True, text=True)
    print(done.stdout.rstrip(), done.stderr[-2000:])
    assert done.returncode == 0


def arms_up(c, seconds=2.0):
    """both arms to the side and up over the shoulders, and down again"""

    def pose(t):
        p, s = movements.Pose(), 0.5 - 0.5 * np.cos(2 * np.pi * t / seconds)
        for q in "lr":
            p.arm[q] = [0.12 + 1.9 * s, 0.0, 0.15]
        return p

    return movements.build(c, pose, seconds, "arms up")


def test_muscles_on_a_page():
    """js/muscles.js does the same as muscles.py, at the same moment; and what js/skin.js makes of it (needs node)"""
    node = need_node()
    ways = dict(stand=movements.stand, squats=movements.squats, jumps=movements.jumps, arms=arms_up, walk=movements.walk, sit=movements.sit)
    ways |= dict(lie=movements.lie)
    want, slow, chest = {}, {}, {}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for who, c in (("alex", alex()), ("sam", sam())):
            mesh(c, d, who)
            shutil.copy(flesh_file(c), d / f"{who}.flesh")
            m = Muscles(c)
            order = np.argsort(m.shape.first)
            t = flesh.calmest(c, flesh.APART, strewn=strewn(c))
            above = cKDTree(m.shape.points).query(t.layer.points)[1]
            s = m.shape
            front = (s.up[above] > 0.55) & (s.up[above] < 0.85) & (t.layer.points[:, 2] > s.joint["chest"][2])
            chest[who] = np.flatnonzero(front & np.isin(s.segment[above], [SEGMENTS.index(k) for k in ("chest", "spine")])).tolist()
            assert len(chest[who]) > 10
            a = flesh.muscles(c, t)[0]
            at = np.repeat(np.arange(len(order)), a["thick_many"])
            room = np.bincount(a["thick_of"], a["thick_by"][0] * a["thick_by"][1] * m.shape.area[order][at], m.n)
            whole = np.asarray(m.shape.area @ m.thick).ravel()
            assert np.allclose(room, whole, rtol=2e-3), "a muscle takes as much room under the skin on a page as it does in Python"
            for name, make in ways.items():
                m.clear()
                M, up, firm, soft = [], [], [], []
                t.clear()
                for turns, places in frames(c, make(c, 2.0), 30):
                    M.append(c.matrices(turns, places))
                    up.append((1e6 * m.step(turns, places, 1 / 30)[order]).astype(np.int16)), firm.append(m.active.astype(np.float32))
                    if name != "stand":
                        t.tense(firmer(t.layer.muscle, m.firm()[above]))
                        soft.append(t.step(M[-1], 1 / 30)[m.shape.one].astype(np.float32))
                np.array(M, np.float32).tofile(d / f"{who}_{name}.bin")
                want[who, name] = np.array(up), np.array(firm), np.array(soft)
        breath, helps = Breath(60), {}
        for _ in range(20 * 60):  # until both halves of a hard breath have been there
            breath.step(1.0, 0.05)
            helps |= breath.helpers()
        (d / "moves.json").write_text(json.dumps(dict(who={who: list(ways) for who in ("alex", "sam")}, helps=helps, chest=chest)))
        done = subprocess.run([node, HERE / "tests" / "muscles.mjs", d], capture_output=True, text=True)
        print(done.stdout.rstrip(), done.stderr[-2000:])
        for (who, name), (up, firm, soft) in want.items():
            got = np.fromfile(d / f"{who}_{name}.up", np.int16).reshape(up.shape) / 1000
            off = {k: np.abs(np.roll(got, -k, 0)[3:-3] - up[3:-3] / 1000).max() for k in (-2, -1, 0, 1, 2)}
            tense = np.abs(np.fromfile(d / f"{who}_{name}.firm", np.float32).reshape(firm.shape) - firm).max()
            slow[who, name] = min(off, key=off.get)
            most = np.abs(up).max() / 1000
            other = 1000 * np.abs(np.fromfile(d / f"{who}_{name}.flesh", np.float32).reshape(soft.shape) - soft).max(initial=0)
            print(
                f"    {who} {name}: skin up to {most:.1f} mm, page and Python differ by {off[0]:.2f} mm, {100 * tense:.1f} % of firmness and {other:.2f} mm of flesh",
                end="",
            )
            print("" if most < 1 else f"; best with a lag of {slow[who, name]} moments")
            assert off[0] < 0.3 and tense < 0.02 and other < 1.0 and (most < 1 or slow[who, name] == 0)
            assert name != "stand" or most == 0, "somebody who stands relaxed looks as they were made"
        assert done.returncode == 0


def test_command():
    """python -m neuralbody prepare"""
    from neuralbody.example import sam as path

    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, "-m", "neuralbody", "prepare", str(path()), "--out", f"{d}/sam.flesh"], check=True, cwd=HERE)
        a, b = head(f"{d}/sam.flesh"), head(HERE / "flesh" / "sam.flesh")
    assert a[0]["arrays"].keys() == b[0]["arrays"].keys() and np.allclose(a[1], b[1], atol=1e-5)


if __name__ == "__main__":
    run(globals())
