"""The air that goes in is the volume the body grows by and the volume the lungs gain; ribs, diaphragm; rate, depth and the debt."""

import numpy as np

from neuralbody.breathing import Breath, Chest
from neuralbody.shape import measure, volume
from people import alex, heavy, run, sam, who


def closed(f):
    e = np.sort(np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])), 1)
    return (np.unique(e, axis=0, return_counts=True)[1] == 2).all()


def test_air_is_volume():
    for c in (sam(), heavy(), alex()):
        s, chest = measure(c), Chest(c)
        before = volume(s.points, s.faces)
        for litres in (0.5, 1.5, 2.6):
            move = chest.set(litres / 1000)
            grown = 1000 * (volume(s.points + move, s.faces) - before)
            lungs = 1000 * (sum(volume(p, f) for p, f in chest.lungs()) - chest.empty)
            far = 1000 * np.linalg.norm(move, axis=1).max()
            print(
                f"{who(c)}, {litres} l of air: skin grew {grown:.3f} l, lungs {lungs:.3f} l, diaphragm {1000 * chest.down:.0f} mm, skin up to {far:.1f} mm"
            )
            assert abs(grown - litres) < 0.02 * litres and abs(lungs - litres) < 0.02 * litres
        assert all(closed(f) for _, f in chest.lungs())


def test_lungs_lie_inside_the_ribs():
    for c in (sam(), heavy(), alex()):
        chest = Chest(c)
        for p, _ in chest.lungs():
            assert chest.shape.under_ribs(p).max() < 0.002


def test_ribs():
    """quiet: diaphragm about 1 to 2 cm, pump and bucket alike; full: the pump about four times as far (Luu et al. 2021)"""
    chest = Chest(sam())
    chest.set(0.5e-3 * chest.size), chest.lungs()
    assert 0.010 < chest.down < 0.025 and 0.5 < chest.pump / chest.bucket < 1.5
    r = chest.ribs()
    assert r[6, 12, 0] > chest.rib[6, 12, 0] and r[2, -1, 2] > chest.rib[2, -1, 2], "lower ribs go out, upper ones ahead"
    chest.set(2.8e-3 * chest.size)
    assert 3 < chest.pump / chest.bucket < 5


def test_rate_depth_debt():
    b = Breath(70)

    def go(work, seconds):
        for _ in range(int(seconds * 10)):
            b.step(work, 0.1)
        return b.now[0], 1000 * b.now[1], b.debt * 1000

    rest, busy = go(0, 60), go(0.9, 240)
    after = go(0, 30)
    calm = go(0, 900)
    print("rate a minute, litres a breath, litres of oxygen owed:", *(tuple(round(v, 2) for v in q) for q in (rest, busy, after, calm)))
    assert 10 < rest[0] < 17 and 0.4 < rest[1] < 0.6
    assert busy[0] > 30 and busy[1] > 1.5 and busy[2] > 0.5
    assert after[0] * after[1] > 2 * rest[0] * rest[1], "out of breath for a while"
    assert abs(calm[0] - rest[0]) < 1 and calm[2] < 0.01


def test_deeper_and_faster():
    """from rest to the most this body can do, no breath gets slower or shallower, and a walk already shows in both"""
    for weight, scale in ((50, 0.9), (70, 1.0), (95, 1.1)):
        b, all_of_it = Breath(weight, scale), []
        for hard in np.linspace(0, 1, 21):
            b._pattern(b.rest + hard * (b.most - b.rest))
            all_of_it.append((b.rate, 1000 * b.depth))
        rate, depth = np.array(all_of_it).T
        print(f"{weight} kg: breaths a minute {', '.join(f'{v:.0f}' for v in rate[::5])}; litres {', '.join(f'{v:.2f}' for v in depth[::5])}")
        assert (np.diff(rate) >= 0).all() and (np.diff(depth) > 0).all()
        assert 1.3 * rate[0] < rate[4] < 1.7 * rate[0] and rate[-1] <= 60 and depth[-1] < 1.02 * 2.2 * scale**3


if __name__ == "__main__":
    run(globals())
