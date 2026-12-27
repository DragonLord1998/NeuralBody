"""The bodies of the tests: Sam, a taller and heavier variant of Sam made by rule, and Alex, a body of another build."""

import functools
import shutil
import sys
import time
from pathlib import Path
from unittest import SkipTest

import nce
from neuralbody import example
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
