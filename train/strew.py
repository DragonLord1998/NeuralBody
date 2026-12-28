"""Where the points of the soft layer lie is chance, and how near the network comes to the slow simulation depends on it, most of all with the wide
gaps of a page: one side of the chest can swing much too far. This tries many ways to strew them and says which one is best on both sides.

    python train/strew.py alex_test_jacks --tries 10       -> a table, and the number for
    python -m neuralbody prepare alex.glb --strewn 3

Only for bodies that somebody has simulated: the clip has to be in tests/unseen.npz (train.py --sample). For all others `prepare` takes the calmest."""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "train")]
from simulate import TABLE, firmness, pose, scene  # noqa: E402

from neuralbody.flesh import APART, SOON, restless  # noqa: E402
from neuralbody.layer import Layer  # noqa: E402
from neuralbody.tissue import Tissue  # noqa: E402


class Unseen:
    """A movement that nothing has learned from, and what the slow simulation says about it. That one knows only the left half of a body. Here the
    whole body moves, once as in the simulation to look at the left side, once as in a mirror to look at the right one. unseen.npz keeps places on the
    skin, not numbered points: the numbers change with the smallest change of the character"""

    kept = np.load(HERE / "tests" / "unseen.npz")

    def __init__(self, clip):
        self.clip, (self.c, _, motion, _) = clip, scene(clip)
        moments = range(2 * len(self.kept[f"{clip}_moved"]))
        self.sides = [([self.c.matrices(*pose(self.c, motion, (k + 1) / 60, m)) for k in moments], np.array([1 - 2 * m, 1, 1])) for m in (0, 1)]

    def way(self):
        """how far soft skin moves in the simulation: mm, root mean square"""
        return np.sqrt((self.kept[f"{self.clip}_moved"][15:].astype(float) ** 2).sum(2).mean())

    def layer(self, apart, seed):
        return Layer(self.c, shallow=self.clip in TABLE, apart=apart, seed=seed)

    def wrong(self, layer, network=True, than=""):
        """-> how far the left and the right side are from the simulation, in % of the movement. than="before_": from the one of an earlier Alex"""
        out, (places, true) = [], (self.kept[f"{than}{self.clip}_{k}"].astype(float) for k in ("places", "moved"))
        for moves, mirror in self.sides:
            t = Tissue(None, layer=layer, firmer=firmness(self.clip, layer), network=network, carried=0)  # the simulation wears nothing
            moved = 1000 * np.array([t.step(m, 1 / 60) for m in moves])[::2]
            far, i = cKDTree(layer.shape.file_points).query(places * mirror)
            there = far < 0.004  # the character may have changed a little since, and nobody is quite the same on both sides
            assert there.mean() > 0.6, f"{self.clip}: another shape than in unseen.npz, simulate the test clips again, then train.py --sample"
            want = (true[:, there] * mirror)[15:]
            out.append(100 * np.sqrt(((moved[15:, i[there]] - want) ** 2).sum(2).mean() / (want**2).sum(2).mean()))
        return out


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("clip", help="test_jacks (Sam), alex_test_jacks, alex_test_run")
    a.add_argument("--tries", type=int, nargs="+", default=[10], help="how many, or from which to which one")
    a.add_argument("--apart", type=float, default=APART)
    a = a.parse_args()
    unseen, best = Unseen(a.clip), []
    print(f"{a.clip}: soft skin moves by {unseen.way():.1f} mm; how far the left and the right side are from the simulation")
    for seed in range(*a.tries):
        layer = unseen.layer(a.apart, seed)
        moves = restless(unseen.c, Tissue(unseen.c, layer=layer))
        s, w = unseen.wrong(layer, False), unseen.wrong(layer)
        print(f"  strewn {seed}: network {w[0]:.0f} and {w[1]:.0f} %, springs {s[0]:.0f} and {s[1]:.0f} %; calm to {1000 * moves:.3f} mm", flush=True)
        if moves < SOON:
            best.append((max(w), seed))
    print(f"best of the calm ones, by the worse side: --strewn {min(best)[1]}" if best else "none of them is calm")


if __name__ == "__main__":
    main()
