"""All parts together, as NeuralStudio uses them: shapes, sizes, effort that shows, water, a cut, the engine, and the time it takes."""

import functools
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import nce
from neuralbody import movements
from neuralbody.body import Body
from people import alex, frames, run


@functools.lru_cache
def whole():
    """all parts of Alex; building them takes a few seconds, so the tests share them"""
    return Body(alex())


def go(body, motion, fps=30, effort=None, meanwhile=None):
    for turns, places in frames(body.character, motion, fps):
        body.step(turns, places, effort, 1 / fps)
        if meanwhile:
            meanwhile(body)


def test_offset_and_values():
    c = alex()
    b, n, big = whole(), len(c.file_points), []
    go(b, movements.squats(c, 4.0), meanwhile=lambda b: big.append(np.linalg.norm(b.offset, axis=1).max()))
    assert b.offset.shape == (n, 3) and np.isfinite(b.offset).all()
    print(f"squats: the skin moves by up to {1000 * max(big):.1f} mm; the body works at {b.work:.2f} of its most; {b.report()}")
    assert 0.004 < max(big) < 0.12 and 0.15 < b.work < 0.9
    assert set(b.values) == {"blood", "sweat", "wet", "cold"} and all(v.shape == (n,) for v in b.values.values())
    # points of the file that lie on each other stay together
    one = b.shape.one
    apart = np.abs(b.offset - b.offset[b.shape.first][one]).max()
    assert apart == 0


def test_effort_shows():
    c = alex()
    b = Body(c, parts=("breathing", "circulation"))
    turns, places = next(frames(c, movements.stand(c)))
    for _ in range(240):
        b.step(turns, places, 0.0, 0.25)
    calm = b.report() | dict(cheeks=b.blood.mean("blood", "cheeks"))
    for _ in range(2400):
        b.step(turns, places, 0.75, 0.25)
    busy = b.report() | dict(cheeks=b.blood.mean("blood", "cheeks"))
    print("calm", calm, "\nbusy", busy)
    assert busy["heart"] > calm["heart"] + 60 and busy["breaths"] > 1.5 * calm["breaths"] and busy["cheeks"] > calm["cheeks"] + 0.3
    assert b.values["sweat"].max() > 0.1


def test_with_the_engine():
    c = alex()
    e, b = nce.Engine(c), whole()
    b.clear()
    e.play(movements.squats(c, 3.0))
    for k in range(60):
        e.step(1 / 30)
        b.step(e.turns, e.places, e.effort, 1 / 30)
        if k == 20:
            b.wet(np.arange(200), 0.8)
        if k == 40:
            e.push("chest", force=(60, 0, 0))
    print("with the engine:", b.report())
    assert np.isfinite(b.offset).all() and np.abs(b.offset).max() < 0.08 and b.values["wet"].max() > 0.5


def test_quick_enough():
    c = alex()
    f = list(frames(c, movements.walk(c, 3.0), 30))
    for name, b in (("points 11 mm apart", whole()), ("points 20 mm apart", Body(c, apart=0.020))):
        b.clear()
        each = []
        for turns, places in f:
            t = time.process_time()
            b.step(turns, places, None, 1 / 30)
            each.append(1000 * (time.process_time() - t))
        ms = np.median(each[20:])
        print(f"{ms:.1f} ms of one processor core a picture, {len(c.file_points)} points, {b.tissue.net.n} points of tissue ({name})")
        assert ms < 45  # 33 is wanted; a laptop that is busy with other things needs longer


def test_list_for_the_browser():
    """browser.json names what a page loads from here while it runs. All of it is there, and its Python runs alone: with NumPy, but without SciPy,
    the engine and the other modules of this package"""
    # This repo goes online before the studio that is built for it, so what the older studio takes stays until it has changed over: Breath from
    # breathing.py, which needs SciPy, until it has Life; and the soft tissue step by step until it has createFlesh
    until = ("breathing.py", "shape.py")
    root = Path(__file__).resolve().parents[1]
    d = json.loads((root / "browser.json").read_text(encoding="utf-8"))
    assert d["interface"] == 1 and set(until) <= set(d["python"]["neuralbody"]["files"]) and {"tissue", "skin", "flesh"} <= set(d["modules"])
    for f in (*d.get("modules", {}).values(), *(f for v in d.get("files", {}).values() for f in v)):
        assert (root / f).is_file(), f
    for name, p in d["python"].items():
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / name).mkdir()
            for f in p["files"]:
                shutil.copy(root / p["at"] / f, Path(folder) / name)
            names = [name if f == "__init__.py" else f"{name}.{Path(f).stem}" for f in p["files"] if f not in until]
            code = f"""
import importlib, sys
sys.path.insert(0, {folder!r})
sys.modules.update(dict.fromkeys(("scipy", "nce", "mujoco")))  # None: an import of it fails
for n in {names!r}:
    assert importlib.import_module(n).__file__.startswith({folder!r}), n
"""
            done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
            assert done.returncode == 0, done.stderr
            old = f"import sys; sys.path.insert(0, {folder!r}); from neuralbody.breathing import Breath; import neuralbody; print(neuralbody.__file__, Breath(60))"
            done = subprocess.run([sys.executable, "-c", old], capture_output=True, text=True)
            assert done.returncode == 0 and done.stdout.startswith(folder), done.stderr


if __name__ == "__main__":
    run(globals())
