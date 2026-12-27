"""The bodies of the tests: Sam, a taller and heavier variant of Sam made by rule, and Alex, a body of another build."""

import functools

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


def who(c):
    return "Sam" if c is sam() else "heavy" if c is heavy() else "Alex"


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
