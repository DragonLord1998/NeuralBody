"""python -m neuralbody prepare character.glb --out character.flesh
python -m neuralbody solid character.glb --out character.blocks"""

import argparse
import time
from pathlib import Path


def main():
    a = argparse.ArgumentParser(prog="python -m neuralbody", description="flesh and breath of a character, ready for a web page")
    what = a.add_subparsers(dest="what", required=True)
    p = what.add_parser("prepare", help="work out the file that js/flesh.js needs for a character")
    p.add_argument("character", help="a .glb with a skeleton and weights")
    p.add_argument("--out", help="where to put it; next to the character if left out")
    p.add_argument("--apart", type=float, default=None, help="metres between the points of the soft layer, 0.020 if left out; smaller is slower")
    p.add_argument("--strewn", type=int, default=None, help="which way to strew them, a number train/strew.py found; the calmest of four if left out")
    q = what.add_parser("solid", help="fill a character with solid blocks of bone, muscle, fat and gland")
    q.add_argument("character", help="a .glb with a skeleton and weights")
    q.add_argument("--out", help="where to put the file for a web page; next to the character if left out")
    q.add_argument("--mesh", help="the same for a simulation: .npz has everything, .msh (Gmsh) the blocks and their kinds")
    a = a.parse_args()

    import nce

    if a.what == "solid":
        return solid(a, nce.load(a.character))

    from .flesh import APART, save

    out, start = Path(a.out or Path(a.character).with_suffix(".flesh")), time.time()
    save(nce.load(a.character), out, a.apart or APART, a.strewn)
    print(f"{out}: {out.stat().st_size / 1000:.0f} kB, {time.time() - start:.0f} s")


def solid(a, character):
    import gzip

    from .solid import Blocks

    out, start = Path(a.out or Path(a.character).with_suffix(".blocks")), time.time()
    blocks = Blocks(character, lambda text: print(f"{time.time() - start:4.0f} s  {text}", flush=True))
    out.write_bytes(gzip.compress(blocks.pack(), 9, mtime=0))
    print(f"{out}: {out.stat().st_size / 1000:.0f} kB")
    if a.mesh:
        blocks.save(a.mesh)
        print(a.mesh)


if __name__ == "__main__":
    main()
