"""Heart, warmth, blood in the skin, sweat and pressed skin over time."""

import numpy as np

from neuralbody.circulation import Circulation
from people import alex, run


def go(c, work, seconds, dt=0.5, **room):
    for _ in range(int(seconds / dt)):
        c.step(work, dt, **room)


def test_work_and_rest():
    c = Circulation(alex(), age=35)
    go(c, 0, 60)
    rest = {k: c.mean("blood", k) for k in ("cheeks", "ears", "neck", "knees", "knuckles")}
    assert abs(c.beat - 65) < 3 and c.values["sweat"].max() < 0.02
    go(c, 0.8, 900)
    busy = {k: c.mean("blood", k) for k in rest}
    print(f"after 15 min of hard work: {c.beat:.0f} beats, core {c.core:.1f} C, sweat {c.sweats:.2f} l an hour")
    print("blood at rest and then:", {k: (round(rest[k], 2), round(busy[k], 2)) for k in rest})
    assert 150 < c.beat < 183.5 and 37.3 < c.core < 38.8 and 0.2 < c.sweats < 1.5
    assert all(busy[k] > rest[k] + 0.2 for k in rest) and busy["cheeks"] > busy["knees"]
    assert c.mean("sweat", "brow") > 1.5 * c.mean("sweat", "knees") > 0
    beat = c.beat
    go(c, 0, 55)
    print(f"one time constant later: {c.beat:.0f} beats")
    assert 0.25 < (c.beat - 65) / (beat - 65) < 0.5
    go(c, 0, 2400)
    assert c.values["sweat"].max() < 0.1, "it dries"


def test_cold():
    c = Circulation(alex())
    go(c, 0, 900, air=8.0, wind=0.3)
    cold = lambda k: c.mean("cold", k)
    print(
        {k: (round(c.mean("blood", k), 2), round(cold(k), 2)) for k in ("neck", "nose", "knees", "knuckles")},
        f"core {c.core:.1f}, skin {c.skin:.1f} C",
    )
    assert cold("knuckles") > cold("neck") and c.mean("blood", "knees") < -0.1 and c.core > 36.2


def test_pressed_skin():
    """it pales and is back in about a second (Schriger and Baraff 1988: 1.0 to 1.2 s; in cold skin 2.9 s)"""
    times = []
    for air in (22.0, 8.0):
        c = Circulation(alex())
        go(c, 0, 1200, 2.0, air=air)
        before = c.mean("blood", "knees")
        c.press("knees", 20)
        go(c, 0, 2, 1 / 30, air=air)
        pale, on, t = c.mean("blood", "knees"), c.places["knees"] > 0.7, 0
        c.press("knees", 0)
        while c.full[on].mean() < 0.95 and t < 10:
            c.step(0, 1 / 30, air=air)
            t += 1 / 30
        assert pale < before - 0.4
        times.append(t)
    print(f"blood is back after {times[0]:.1f} s, in the cold after {times[1]:.1f} s")
    assert 0.7 < times[0] < 1.6 and 1.6 < times[1] < 3.5


def test_water():
    c = Circulation(alex())
    where = np.flatnonzero(c.points("neck")[c.shape.one] > 0.5)
    c.wet(where, 0.9)
    assert c.mean("wet", "neck") > 0.5 and c.values["wet"].min() == 0
    go(c, 0, 1800, 2.0)
    assert c.values["wet"].max() < 0.05
    for k, v in c.values.items():
        assert len(v) == len(alex().file_points) and np.isfinite(v).all() and v.min() >= -1 and v.max() <= 1, k


if __name__ == "__main__":
    run(globals())
