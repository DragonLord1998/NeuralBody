"""The bodies of the tests: Sam, a taller and heavier variant of Sam made by rule, and Alex, a body of another build."""

import functools
import gzip
import json
import shutil
import sys
import time
from pathlib import Path
from unittest import SkipTest

import nce
import numpy as np
from neuralbody import example
from neuralbody.flesh import APART, total
from neuralbody.layer import Layer
from neuralbody.variant import vary


@functools.lru_cache
def sam():
    return nce.load(example.sam())


@functools.lru_cache
def heavy():
    return vary(sam(), 1.09, 1.25)


@functools.lru_cache
def alex():
    return nce.load(example.alex())


def flesh_file(c):
    """the file in flesh/ that is for this very shape: a character that was made anew has two for a while"""
    name, want = who(c).lower(), total(c.file_points)
    for path in sorted((Path(__file__).resolve().parents[1] / "flesh").glob(f"{name}*.flesh")):
        if np.linalg.norm(head(path)[1] - want, axis=1).max() < 1e-4:
            return path
    raise AssertionError(f"no file in flesh/ is for the {name}.glb of this engine: python -m neuralbody prepare it")


def opened(path):
    """what a flesh file says about itself, all of it, and where the numbers begin"""
    data = gzip.decompress(Path(path).read_bytes())
    end = data.index(b"\n") + 1
    return json.loads(data[:end]), data, end


def head(path):
    """what a flesh file says about itself, and its sums of points"""
    about, data, end = opened(path)
    kind, at, shape = about["arrays"]["sum"][:3]
    assert kind == "f"
    return about, np.frombuffer(data, "<f4", int(np.prod(shape)), end + at).reshape(shape)


@functools.lru_cache
def strewn(c):
    """which way the points are strewn in its file. Files made before 28 December 2026 do not say it: then it is the one that gives the same points"""
    about, data, end = opened(flesh_file(c))
    if "strewn" in about:
        return about["strewn"]
    kind, at, shape = about["arrays"]["x"][:3]
    assert kind == "f"
    x = np.frombuffer(data, "<f4", int(np.prod(shape)), end + at).reshape(shape)
    for seed in range(4):
        mine = Layer(c, apart=APART, seed=seed).file_points
        if mine.shape == x.shape and np.abs(mine - x).max() < 1e-4:
            return seed
    raise AssertionError(f"{flesh_file(c).name}: its points are strewn in no way that `prepare` tries")


def full_pace():
    """does the core this runs on keep 88 % of its highest clock? tests/clock.mjs says why. True where nobody says how fast it is"""
    try:
        core = Path("/proc/self/stat").read_text().rsplit(") ")[-1].split()[36]
        now, most = (int(Path(f"/sys/devices/system/cpu/cpu{core}/cpufreq/{k}").read_text()) for k in ("scaling_cur_freq", "cpuinfo_max_freq"))
        return now >= 0.88 * most
    except OSError:
        return True


def who(c):
    return "Sam" if c is sam() else "heavy" if c is heavy() else "Alex"


def frames(c, motion, fps=60):
    for k in range(int(motion.seconds * fps)):
        turns, hips = motion.on(c, k / fps)
        yield turns, c.places(turns, hips)


def need_node():
    """node, for the parts in JavaScript"""
    found = shutil.which("node")
    if not found:
        raise SkipTest("no node here")  # pytest knows it, too
    return found


def run(tests):
    """without pytest: python tests/test_....py, or only some of it: python tests/test_....py unseen browser"""
    names = [k for k in tests if k.startswith("test_") and (not sys.argv[1:] or any(part in k for part in sys.argv[1:]))]
    if not names:
        sys.exit(f"no test of this file is called like that: {', '.join(k for k in tests if k.startswith('test_'))}")
    skipped = 0
    for name in names:
        t = time.time()
        try:
            tests[name]()
            print(f"ok   {name} ({time.time() - t:.1f} s)", flush=True)
        except SkipTest as why:
            skipped += 1
            print(f"skip {name}: {why}, not tested", flush=True)
    print(f"{len(names) - skipped} ok, {skipped} skipped")
