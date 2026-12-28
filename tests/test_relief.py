"""The relief of muscles that pull: where it is, alike on both sides, and the same on a page as here"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from people import alex, frames, need_node, run, sam, who
from test_flesh import mesh

from neuralbody import movements
from neuralbody.muscles import Muscles
from neuralbody.relief import BELLY, MOST, SAME, shown, relief
from neuralbody.shape import SEGMENTS

HERE = Path(__file__).resolve().parents[1]
MADE = {}


def made(c):
    if who(c) not in MADE:
        m = Muscles(c)
        MADE[who(c)] = m, *relief(m)
    return MADE[who(c)]


def test_where_it_is():
    """on arms, legs and belly, shallow, and on nothing else"""
    for c in (sam(), alex()):
        m, picture, say, more = made(c)
        s, much = m.shape, np.asarray(say.sum(1)).ravel()
        assert much.max() <= 1 + 1e-6 and say.nnz < 4 * (much > 0).sum() + 1, "few muscles have a say at a point"
        name, high = np.array(SEGMENTS)[more["part"]], np.abs(more["high"])
        for part in ("neck", "head", "hand_l", "hand_r", "foot_l", "foot_r"):
            assert high[name == part].max(initial=0) < 0.0003, part  # at its edge the forearm runs out over the wrist
        up = (more["x"][:, 1] - s.low[1]) / (s.top[1] - s.low[1])
        assert high[np.isin(name, ["spine", "chest"]) & (up > BELLY[3])].max(initial=0) < 1e-4, "breasts have none"
        for q in "lr":  # tendons lie side by side there, and a shin is smooth
            begin, end = s.joint[f"shin_{q}"], s.joint[f"foot_{q}"]
            low = (name == f"shin_{q}") & ((more["x"] - begin) @ (end - begin) / ((end - begin) @ (end - begin)) > 0.6)
            assert high[low].max(initial=0) < 0.0003, "the lower half of a shin has none"
        assert np.abs(more["high"]).max() <= MOST
        lean = np.linalg.norm(picture.view(np.int8)[..., :3], axis=2).max() / 254
        print(
            f"{who(c)}: {1000 * more['high'].min():.1f} to {1000 * more['high'].max():.1f} mm, leans by {np.degrees(np.arctan(lean)):.0f} degrees at most"
        )
        assert 0.1 < lean < 0.45


def test_both_sides_are_alike():
    for c in (sam(), alex()):
        m, _, say, more = made(c)
        x, high, right = more["x"], 1000 * more["high"], more["x"][:, 0] < -0.002
        far, k = cKDTree(x[~right] * [-1, 1, 1]).query(x[right])
        off = np.abs(high[~right][k] - high[right])[far < SAME]
        swap = [m.names.index(n[:-1] + ("r" if n[-1] == "l" else "l")) for n in m.names]
        far, k = cKDTree(m.shape.points * [-1, 1, 1]).query(m.shape.points)
        say = say.toarray()
        apart = np.abs(say - say[k][:, swap])[far < 1e-4].max()
        middle = np.abs(x[:, 0]) < 0.08
        belly = middle & (more["part"] == SEGMENTS.index("spine"))
        print(
            f"{who(c)}: left and right {np.quantile(off, 0.95):.2f} mm apart at 95 of 100 places; belly {1000 * np.abs(more['high'][belly]).max():.1f} mm at most"
        )
        assert np.quantile(off, 0.95) < 0.15 and apart < 1e-6
        # nothing but soft lines on a belly
        assert 0.0003 < np.abs(more["high"][belly]).max() < 0.0015


def test_every_place_shows_its_own():
    """a texture may lay one piece of skin over another, and a picture has only one value there: what belongs elsewhere is not shown"""
    for c in (sam(), alex()):
        m, picture, say, more = made(c)
        _, k = cKDTree(m.shape.points).query(more["x"])
        much = np.asarray(say.sum(1)).ravel()[k]
        lean = picture.view(np.int8)[more["spot"][:, 1], more["spot"][:, 0], :3] / 254
        off = np.linalg.norm(lean - np.clip(more["way"], -0.5, 0.5), axis=1) * much
        print(f"{who(c)}: at {100 * (off > 0.03).mean():.2f} % of the places the picture leans otherwise than it should by more than 0.03")
        assert (off > 0.03).mean() < 0.01


def test_half_of_it_on_a_suit():
    """a firm suit spans over grooves. At its hem nothing leaps"""
    c = alex()
    m, _, say, _ = made(c)
    s, much = m.shape, np.asarray(say.sum(1)).ravel()
    cloth = np.zeros(len(c.faces), bool)
    for name, a, b in c.parts:
        cloth[a:b] = name == "suit"
    faces = s.one[c.faces]
    on, off = (np.isin(np.arange(len(much)), faces[k]) for k in (cloth, ~cloth))
    limb = np.isin(np.array(SEGMENTS)[s.segment], ["thigh_l", "thigh_r", "upper_arm_l", "upper_arm_r"]) & (much > 0.05)
    under, bare = on & ~off, off & ~on
    # points on the suit against the closest ones on the skin, across the hem: the same muscles lie under both
    far, k = cKDTree(s.points[bare & limb]).query(s.points[under & limb])
    near = far < 0.06
    suit, skin, hem = much[under & limb][near], much[bare & limb][k[near]], np.median(much[on & off & limb])
    part = np.median(suit / skin)
    print(f"{near.sum()} points on the suit beside its hem: {part:.2f} of what shows on the skin beside it; at the hem {hem:.2f} of all")
    assert near.sum() > 10 and abs(part - 0.5) < 0.1 and np.median(suit) < hem < np.median(skin)


def test_on_a_page():
    """js/skin.js says as much as relief.py, and nothing as long as nobody pulls (needs node)"""
    node = need_node()
    with tempfile.TemporaryDirectory() as d:
        d, want = Path(d), {}
        for c in (alex(), sam()):
            name = who(c).lower()
            mesh(c, d, name)
            (d / f"{name}.flesh").write_bytes((HERE / "flesh" / f"{name}.flesh").read_bytes())
            m, picture, say, more = made(c)
            picture.tofile(d / f"{name}.relief")
            for move in ("stand", "squats"):
                m.clear()
                M, much = [], []
                for turns, places in frames(c, getattr(movements, move)(c, 2.0), 30):
                    M.append(c.matrices(turns, places))
                    m.step(turns, places, 1 / 30)
                    much.append(shown(m, say)[m.shape.one])
                np.array(M, np.float32).tofile(d / f"{name}_{move}.bin")
                want[name, move] = np.array(much)
        done = subprocess.run([node, HERE / "tests" / "relief.mjs", d], capture_output=True, text=True)
        print(done.stdout.rstrip(), done.stderr[-2000:])
        assert done.returncode == 0
        for (name, move), much in want.items():
            got = np.fromfile(d / f"{name}_{move}.tense", np.float32).reshape(much.shape)
            off = np.abs(got - much).max()
            print(f"    {name} {move}: up to {much.max():.2f} of it shows, page and Python differ by {off:.3f}")
            assert off < 0.02 and (move == "stand") == (much.max() == 0)


if __name__ == "__main__":
    run(globals())
