"""python -m neuralbody prepare character.glb --out character.flesh"""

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
    a = a.parse_args()

    import nce

    from .flesh import APART, save

    out, start = Path(a.out or Path(a.character).with_suffix(".flesh")), time.time()
    save(nce.load(a.character), out, a.apart or APART, a.strewn)
    print(f"{out}: {out.stat().st_size / 1000:.0f} kB, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
