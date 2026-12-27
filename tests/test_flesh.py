"""The file for a web page and js/flesh.js that uses it: does all of it do what the bodies here do?"""

import gzip
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from people import alex, frames, run, sam

from neuralbody import flesh, movements
from neuralbody.tissue import Tissue

HERE = Path(__file__).resolve().parents[1]


def head(path):
    data = gzip.decompress(Path(path).read_bytes())
    end = data.index(b"\n") + 1
    about = json.loads(data[:end])
    kind, at, shape = about["arrays"]["sum"][:3]
    assert kind == "f"
    return about, np.frombuffer(data, "<f4", int(np.prod(shape)), end + at).reshape(shape)


def test_ready_files():
    """the files in flesh/ are for the example characters as the engine has them today"""
    for name, c in (("alex", alex()), ("sam", sam())):
        about, middles = head(HERE / "flesh" / f"{name}.flesh")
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
    (folder / f"{name}.json").write_text(json.dumps(dict(points=len(x), faces=len(f), stand=stand, names=c.names, leg=leg)))


def test_page():
    """js/flesh.js, its worker and js/skin.js (needs node)"""
    node = shutil.which("node")
    if not node:
        return print("no node here, not tested")
    c = alex()
    M = np.array([c.matrices(*f) for f in frames(c, movements.jumps(c, 2.0), 30)], np.float32)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for name, who in (("alex", c), ("sam", sam())):
            mesh(who, d, name)
            shutil.copy(HERE / "flesh" / f"{name}.flesh", d)
        M.tofile(d / "moves.bin")
        done = subprocess.run([node, HERE / "tests" / "flesh.mjs", d], capture_output=True, text=True)
        print(done.stdout.rstrip(), done.stderr[-2000:])
        assert done.returncode == 0
        got = 1000 * np.fromfile(d / "offsets.bin", np.float32).reshape(len(M), -1, 3)
    t = Tissue(c, apart=flesh.APART)
    t.soften(1.6)
    k = flesh.Chest(c)
    way = k.set(0.4e-3)
    made = np.einsum("nk,nkab->nab", k.shape.weights, c.made[k.shape.bones])
    air = np.einsum("nba,nb->na", made, way)[k.shape.one]
    want = 1000 * (np.array([t.step(m, 1 / 30)[k.shape.one] for m in M]) + air)
    worst = np.linalg.norm(got - want, axis=2).max()
    print(f"    flesh 1.6 times softer, in a jump: at most {worst:.2f} mm between the page and Python")
    assert worst < 0.3  # the page has the breath as a mixture of three ways to move, and numbers of half the size


def test_command():
    """python -m neuralbody prepare"""
    from neuralbody.example import sam as path

    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, "-m", "neuralbody", "prepare", str(path()), "--out", f"{d}/sam.flesh"], check=True, cwd=HERE)
        a, b = head(f"{d}/sam.flesh"), head(HERE / "flesh" / "sam.flesh")
    assert a[0]["arrays"].keys() == b[0]["arrays"].keys() and np.allclose(a[1], b[1], atol=1e-5)


if __name__ == "__main__":
    run(globals())
