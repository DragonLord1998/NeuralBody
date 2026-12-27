"""What a web page needs to know about flesh, breath and skin of one character, worked out beforehand into one file for js/flesh.js: finding it
out takes SciPy and seconds, using it takes neither.

    python -m neuralbody prepare alex.glb --out alex.flesh

The file belongs to this character as it is now. It has a sum of its points, so that a page notices when the two do not fit."""

import gzip
from pathlib import Path

import numpy as np

from .blood import ZONES
from .breathing import Chest
from .circulation import Circulation
from .tissue import Tissue, pack, small

APART = 0.020  # metres between the points of the soft layer: with 0.0105 it looks hardly better and takes a page twice as long
WAYS = 3  # the skin over all depths of breath is a mixture of so many ways to move, within 0.13 mm
STIRS = 1e-4  # metres: what the deepest breath moves less than that stays where it is
PIECES = 256


def breath(c):
    """points of the file that move with the breath, and how, for the air in the lungs"""
    k = Chest(c)
    s = k.shape
    made = np.einsum("nk,nkab->nab", s.weights, c.made[s.bones])
    ways = np.einsum("nba,tnb->tna", made, k.table)[:, s.one]  # in the axes of the file, for its points
    at = np.flatnonzero(np.linalg.norm(ways, axis=2).max(0) > STIRS)
    u, much, v = np.linalg.svd(ways[:, at].reshape(len(ways), -1), full_matrices=False)
    most = np.abs(v[:WAYS]).max(1, keepdims=True)
    return dict(air=1000 * k.steps, breath_at=at, breath=(u * much)[:, :WAYS] * most.T, breath_by=small((v[:WAYS] / most).reshape(WAYS, len(at), 3)))


def zones(c):
    """how much every zone of blood.py counts at the closed points, in the order the file has them (see Tissue.arrays)"""
    b = Circulation(c)
    w = np.round(255 * b.zones()[np.argsort(b.shape.first)]).astype(int)
    w[w < 4] = 0  # what hardly counts
    at, of = np.nonzero(w)
    by = 255 * w[at, of] / w.sum(1)[at]
    return dict(zone_many=np.bincount(at, minlength=len(w)).astype(np.uint8), zone_of=of.astype(np.uint8), zone_by=np.round(by).astype(np.uint8))


def total(points):
    """the middles of 256 pieces of the list of points: the same for the same character, however its numbers were rounded"""
    ends = np.arange(PIECES + 1) * len(points) // PIECES
    return np.array([points[a:b].mean(0) if b > a else np.zeros(3) for a, b in zip(ends, ends[1:])])


def prepare(character, apart=APART):
    """-> the bytes of the file"""
    c = character
    arrays = Tissue(c, apart=apart).arrays() | breath(c) | zones(c) | dict(sum=total(c.file_points))
    return gzip.compress(pack(arrays, bones=c.names, zones=ZONES), 9, mtime=0)


def save(character, path, apart=APART):
    Path(path).write_bytes(prepare(character, apart))
