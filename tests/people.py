"""The two bodies of the tests: Alex, and a taller, heavier variant made by rule."""

import functools

import nce
from neuralbody.example import alex as path
from neuralbody.variant import vary


@functools.lru_cache
def alex():
    return nce.load(path())


@functools.lru_cache
def heavy():
    return vary(alex(), 1.09, 1.25)


def frames(c, motion, fps=60):
    for k in range(int(motion.seconds * fps)):
        turns, hips = motion.on(c, k / fps)
        yield turns, c.places(turns, hips)


def run(tests):
    """without pytest: python tests/test_....py"""
    import time

    for name, test in list(tests.items()):
        if name.startswith("test_"):
            t = time.time()
            test()
            print(f"ok   {name} ({time.time() - t:.1f} s)", flush=True)
