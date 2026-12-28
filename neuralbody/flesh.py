"""What a web page needs to know about flesh, breath and skin of one character, worked out beforehand into one file for js/flesh.js: finding it
out takes SciPy and seconds, using it takes neither.

    python -m neuralbody prepare alex.glb --out alex.flesh

The file belongs to this character as it is now. It has a sum of its points, so that a page notices when the two do not fit."""

import gzip
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import movements
from .blood import ZONES
from .breathing import Chest
from .circulation import Circulation
from .layer import Layer
from .muscles import Muscles
from .relief import relief
from .shape import SEGMENTS
from .tissue import Tissue, pack, small

SOON = 5e-5  # metres from picture to picture: calmer than that nobody can see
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


def muscles(c, tissue):
    """what js/muscles.js needs: the parts of the body, the ways of the muscles, and how the skin follows each"""
    m = Muscles(c)
    d, s = m.dynamics, m.shape
    order = np.argsort(s.first)
    byte = lambda v: np.asarray(v).astype(np.uint8)
    # what lifts the skin by less than a thirtieth of a millimetre when its muscle is 40 % thicker is left out, and the rest gets its room
    T, area = m.thick[order].tocoo(), s.area[order]
    on = T.data * (m.volume / m.usual)[T.col] * 0.4 > 0.03e-3
    room = lambda pick: np.bincount(T.col[pick], (T.data * area[T.row])[pick], m.n)
    by = T.data * (room(on | True) / np.maximum(room(on), 1e-12))[T.col]
    row, col, by = (v[on][np.lexsort((T.col[on], T.row[on]))] for v in (T.row, T.col, by))
    turn = m.round[order].tocsr()
    turn.sort_indices()
    cords = m.cords[order].tocoo()
    over = np.zeros(len(m.of), int)
    over[m.over] = 1 + m.sheath
    a = dict(part_bone=byte(d.bone), part_up=byte([255 if u < 0 else u for u in d.up]), part_made=c.made[d.bone], part_joint=c.file_joints[d.bone])
    a |= dict(part_mass=d.mass, part_inertia=d.inertia, part_middle=d.middle, part_aside=d.aside, part_round=small(d.round))
    a |= dict(soles=d.soles, sole_of=byte(d.foot), hold_a=byte(m.a), hold_b=byte(m.b), hold_o=m.o, hold_of=byte(m.of), hold_over=byte(over))
    a |= dict(way_joint=byte(m.way_joint), way_bone=byte(m.way_bone), way_axis=m.way_axis)
    a |= {k: getattr(m, k) for k in ("strong", "fibre", "slant", "volume", "usual", "low", "high", "calm", "line", "meat_long", "meat_stand")}
    a |= dict(thick_many=byte(np.bincount(row, minlength=len(order))), thick_of=byte(col), thick_by=small(by))
    a |= dict(round_many=byte(np.diff(turn.indptr)), round_of=byte(turn.indices), round_by=small(turn.data))
    a |= dict(cord_muscle=byte(m.cord_of), cord_at=cords.row.astype(int), cord_of=byte(cords.col), cord_by=small(cords.data))
    if c.uv.any():
        picture, say, more = relief(m)
        say = say[order].tocsr()
        say.sort_indices()
        some = np.flatnonzero(np.diff(say.indptr))
        a |= dict(
            relief=picture,
            tense_at=some,
            tense_many=byte(np.diff(say.indptr)[some]),
            tense_of=byte(say.indices),
            tense_by=byte(np.round(255 * say.data)),
        )
        a |= dict(relief_mirrored=byte([more["mirrored"]]))  # on the right side, whose texture lies on that of the left one
    at, of = np.nonzero(m.fold[order])
    a |= dict(fold_at=at.astype(int), fold_of=byte(of), fold_by=small(m.fold[order][at, of]), fold_part=byte([m.part[r] for r, _ in m.bends]))
    a |= dict(rides=byte(s.bones[np.arange(len(order)), s.weights.argmax(1)][order]))  # the bone every point goes with most
    assert len(c.names) < 256
    return a | firms(tissue, m), dict(muscles=m.names, parts=SEGMENTS)


def firms(tissue, m):
    """which muscles make each point of the soft layer firmer, and how much of what it gives way is muscle"""
    layer = tissue.layer
    F = m.firmness[cKDTree(m.shape.points).query(layer.points)[1]].tocsr()
    F.data[F.data < 0.02] = 0  # what hardly counts
    F.eliminate_zeros()
    F = F.multiply(1 / np.maximum(np.asarray(F.sum(1)), 1e-9)).tocsr()
    F.sort_indices()
    return dict(firm_many=np.diff(F.indptr).astype(np.uint8), firm_of=F.indices.astype(np.uint8), firm_by=small(F.data), muscle=small(layer.muscle))


def total(points):
    """the middles of 256 pieces of the list of points: the same for the same character, however its numbers were rounded"""
    ends = np.arange(PIECES + 1) * len(points) // PIECES
    return np.array([points[a:b].mean(0) if b > a else np.zeros(3) for a, b in zip(ends, ends[1:])])


def restless(c, tissue):
    """metres by which its skin still moves from picture to picture, three seconds after a shaking"""
    turns, hips = movements.stand(c).on(c, 0)
    places = c.places(turns, hips)
    up = lambda y: c.matrices(turns, places + [0, y, 0])
    for k in range(60):
        tissue.step(up(0.05 * np.sin(4 * np.pi * k / 30)), 1 / 30)
    seen = [tissue.step(up(0), 1 / 30).copy() for _ in range(90)][-15:]
    return max(float(np.linalg.norm(b - a, axis=1).max()) for a, b in zip(seen, seen[1:]))


def calmest(c, apart, tries=4, strewn=None):
    """The points of the soft layer are strewn by chance, and with the wide gaps of a page it depends on them how soon the network lets flesh come to
    rest. So a few ways to strew them are tried, until one is calm enough. strewn: the number of the way to take, if somebody knows a good one"""
    best = (np.inf, None)
    for seed in range(tries) if strewn is None else [strewn]:
        t = Tissue(c, layer=Layer(c, apart=apart, seed=seed))
        t.strewn = seed
        moves = restless(c, t)
        if moves < best[0]:
            best = moves, t
        if moves < SOON:
            break
    best[1].clear()
    return best[1]


def prepare(character, apart=APART, strewn=None):
    """-> the bytes of the file"""
    c = character
    tissue = calmest(c, apart, strewn=strewn)
    pull, names = muscles(c, tissue)
    arrays = tissue.arrays() | breath(c) | zones(c) | pull | dict(sum=total(c.file_points))
    return gzip.compress(pack(arrays, bones=c.names, zones=ZONES, strewn=tissue.strewn, **names), 9, mtime=0)


def save(character, path, apart=APART, strewn=None):
    Path(path).write_bytes(prepare(character, apart, strewn))
