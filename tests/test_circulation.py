"""Heart, warmth, blood in the skin, sweat and pressed skin over time."""

import numpy as np

import nce
from neuralbody.blood import ZONES, Blood, Life
from neuralbody.circulation import Circulation
from people import alex, run, sam


def go(c, work, seconds, dt=0.5, **room):
    for _ in range(int(seconds / dt)):
        c.step(work, dt, **room)


def test_work_and_rest():
    c = Circulation(sam(), age=35)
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
    c = Circulation(sam())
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
        c = Circulation(sam())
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
    c = Circulation(sam())
    where = np.flatnonzero(c.points("neck")[c.shape.one] > 0.5)
    c.wet(where, 0.9)
    assert c.mean("wet", "neck") > 0.5 and c.values["wet"].min() == 0
    go(c, 0, 1800, 2.0)
    assert c.values["wet"].max() < 0.05
    for k, v in c.values.items():
        assert len(v) == len(sam().file_points) and np.isfinite(v).all() and v.min() >= -1 and v.max() <= 1, k


def test_zones_tell_the_same_as_points():
    """blood.py has one number for each zone of any body; spread over a character that is nearly what every point says for itself"""
    for c in (sam(), alex()):
        points = Circulation(c)
        zones, spread = Blood(points.weight, points.shape.points[:, 1].max() - points.shape.points[:, 1].min()), points.zones()
        assert spread.shape == (points.n, len(ZONES)) and np.allclose(spread.sum(1), 1)
        first, part = points.shape.first, points.area / points.area.sum()
        for work, seconds, room in ((0, 60, {}), (0.8, 900, {}), (0, 300, {}), (0, 900, dict(air=8.0, wind=0.3))):
            go(points, work, seconds, **room), go(zones, work, seconds, **room)
            assert abs(points.beat - zones.beat) < 0.5 and abs(points.core - zones.core) < 0.02
            off = {k: np.sqrt(((points.values[k][first] - spread @ zones.values[k]) ** 2 * part).sum()) for k in points.values}
            assert max(off.values()) < 0.15 and off["blood"] < 0.07, off


def test_life_of_an_engine():
    """one effort drives all of it: after a run the heart beats faster, cheeks are redder than the seat, sweat comes, and it all goes again"""
    e = nce.Engine(sam())
    life = Life(e)
    life.blood.pace = 6
    look = lambda name, zone: life.tell()["values"][name][ZONES.index(zone)]

    def go(seconds, work):
        for _ in range(int(10 * seconds)):
            e.soul.breathe(0.1 / e.rig.beat, work)
        return life.blood.beat, life.pace[0], look("blood", "cheeks"), look("sweat", "brow")

    rest, busy, later = go(20, 0.2), go(120, 0.7), go(600, 0.2)
    print("beats and breaths a minute, blood in the cheeks, sweat on the brow:", *([round(float(v), 2) for v in x] for x in (rest, busy, later)))
    assert (
        abs(rest[0] - 65) < 4 and all(b > a + d for a, b, d in zip(rest, busy, (60, 5, 0.3, 0.1))) and look("blood", "seat") < look("blood", "cheeks")
    )
    assert later[0] < 70 and later[2] < rest[2] + 0.1 and later[3] < 0.05
    life.blood.wet("hand", 0.5)
    life.blood.press("knee_l", 20)
    go(2, 0.2)
    assert look("wet", "hand_l") > 0.4 and look("wet", "belly") == 0 and look("blood", "knee_l") < -0.5 < look("blood", "knee_r")
    life.blood.press("knee", 0)
    go(3, 0.2)
    assert look("blood", "knee_l") > look("blood", "knee_r") - 0.05
    life.asleep = True
    assert go(200, 0.1)[0] < 60


if __name__ == "__main__":
    run(globals())
