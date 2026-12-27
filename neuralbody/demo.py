"""python -m neuralbody.demo [character.glb] [--out page.html] [--no-open]

Lets a character work out, writes down what happens under its skin, and makes one web page of it that needs no server and no network."""

import argparse
import base64
import json
import time
import webbrowser
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import nce
from nce.motion import matrices, spread, toward

from . import movements
from .body import Body
from .example import alex
from .shape import ramp

FPS = 20  # pictures kept a second; the body itself goes twice as fast
# name, movement, settings, seconds, what the body does before it that is not shown: (work, minutes)
CHAPTERS = [
    ("Rest", "stand", {}, 4.0, None),
    ("Squats", "squats", dict(pace=0.5), 6.0, None),
    ("Jumping", "jumps", {}, 5.0, None),
    ("Arm curls", "curls", dict(pace=0.5), 4.0, None),
    ("Twists", "twists", dict(pace=0.7), 4.0, None),
    ("Running, 12 minutes later", "run", {}, 6.0, (0.85, 12)),
    ("Getting its breath back", "stand", {}, 9.0, None),
]
FADE = 0.5
PLAIN = (0.62, 0.40, 0.29)  # skin, if the file says nothing


def pack(a, kind):
    a = np.ascontiguousarray(np.asarray(a).astype(kind))
    return dict(kind=kind[1:], shape=a.shape, data=base64.b64encode(a.tobytes()).decode())


def thin(a, many, name=""):
    """moments x numbers as a few patterns and how much of each there is: far less to keep"""
    a = np.asarray(a, np.float32)
    mean = a.mean(0)
    w, v = np.linalg.eigh((a - mean) @ (a - mean).T)  # moments are few, points are many
    v = v[:, ::-1][:, : min(many, len(a))]
    pattern = v.T @ (a - mean)
    pattern = np.concatenate((mean[None], pattern))
    much = np.concatenate((np.ones((len(a), 1), np.float32), v), 1)
    size = np.abs(pattern).max(1) + 1e-12
    return dict(pattern=pack(np.round(pattern / size[:, None] * 127), "<i1"), much=pack(much * size / 127, "<f4"))


def outside(c, s):
    """the skin as the page draws it: a point is repeated where two parts (skin, suit) or two edges of the picture meet"""
    part = np.zeros(len(c.file_points), int)
    for k, (_, a, b) in enumerate(c.parts):
        part[c.faces[a:b]] = k
    names = [name.lower() for name, *_ in c.parts]
    uv = np.array(c.uv, float)
    own = np.zeros(len(part))  # 0: a plain colour, 1: from the picture, 2: the front of an eye; the page paints the iris
    colour, picture = np.tile(np.array(PLAIN), (len(part), 1)), None
    for k, (name, *_) in enumerate(c.parts):
        look, on = c.looks.get(name), part == k
        if look:
            colour[on] = look["colour"][:3]
        if look and look["picture"] and picture in (None, look["picture"]):
            picture, own[on] = look["picture"], 1
        elif names[k].startswith("eye") and "lash" not in names[k] and "brow" not in names[k]:
            for side in (c.points[:, 0] > 0, c.points[:, 0] <= 0):
                i = np.flatnonzero(on & side)
                p = c.points[i] - c.points[i].mean(0)
                uv[i] = 0.5 + 0.5 * p[:, :2] / np.linalg.norm(p, axis=1).max()
                own[i[p[:, 2] > 0]] = 2
    bare = np.isin(part, [k for k, n in enumerate(names) if any(q in n for q in ("skin", "body", "face"))] if len(names) > 1 else [0])
    _, first, to = np.unique(np.c_[s.one, part, np.round(uv * 4096), own], axis=0, return_index=True, return_inverse=True)
    d = dict(of=pack(s.one[first], "<u4"), drawn=pack(to.ravel()[c.faces], "<u4"), uv=pack(np.c_[uv, own][first], "<f4"))
    d |= dict(colour=pack(colour[first], "<f4"), bare=pack(bare[first], "<u1"))
    if picture:
        d["picture"] = f"data:{picture[0]};base64,{base64.b64encode(picture[1]).decode()}"
    return d


def play(c):
    """(chapter, turns, places) forty times a second"""
    last = None
    for k, (name, move, settings, seconds, _) in enumerate(CHAPTERS):
        m = movements.ALL[move](c, seconds + 1.0, **settings)
        for i in range(int(round(seconds * 2 * FPS))):
            t = i / (2 * FPS)
            q, h = m.at(t)
            if last and t < FADE:
                q0, h0 = last[0].at(last[1] + t)
                f = float(ramp(t, 0, FADE))
                q, h = toward(q0, q, f), h0 + f * (h - h0)
            R = spread(c, dict(zip(m.bones, matrices(q))))
            yield k, R, c.places(R, h * c.tall)
        last = (m, seconds)


def record(c, path):
    body = Body(c)
    s, m, chest = body.shape, body.muscles, body.chest
    keep = {k: [] for k in ("turn", "place", "off", "blood", "sweat", "air", "line", "holds", "long", "active", "chapter")}
    now, begun = -1, time.time()
    for i, (k, R, at) in enumerate(play(c)):
        if k != now:
            now = k
            if CHAPTERS[k][4]:
                work, minutes = CHAPTERS[k][4]
                rest = (body.muscles, body.tissue)
                body.muscles = body.tissue = None  # only breath and blood go on
                for _ in range(int(minutes * 240)):
                    body.step(R, at, work, 0.25)
                body.muscles, body.tissue = rest
                body.watts = work * 0.8 * (body.breath.most - body.breath.rest) * 20.1e6
        body.step(R, at, None, 1 / (2 * FPS))
        if i % 2:
            continue
        keep["turn"].append(Rotation.from_matrix(R).as_quat()), keep["place"].append(at)
        keep["off"].append(body.offset[s.first].ravel()), keep["air"].append(body.chest.air)
        keep["blood"].append(body.values["blood"][s.first]), keep["sweat"].append(body.values["sweat"][s.first])
        knee = np.abs(m.torque[[j for j, (n, *_) in enumerate(ways()) if n.startswith("shin")]]).max()
        keep["line"].append([body.blood.beat, 1000 * body.chest.air, knee, body.breath.now[0], body.blood.core])
        keep["holds"].append(m.holds.copy()), keep["long"].append(m.length.copy()), keep["active"].append(m.active.copy())
        keep["chapter"].append(k)
    k = {q: np.array(v) for q, v in keep.items()}
    turn = k["turn"]
    for i in range(1, len(turn)):  # neighbours in time take the near way round
        turn[i] *= np.where((turn[i] * turn[i - 1]).sum(-1, keepdims=True) < 0, -1, 1)
    names = [n[:-2] for n in m.names]
    d = dict(fps=FPS, frames=len(turn), chapters=[[n, int(np.argmax(k["chapter"] == i))] for i, (n, *_) in enumerate(CHAPTERS)], muscles=names)
    rights = nce.gltf.Glb(path).json["asset"].get("copyright", "")
    d["about"] = dict(points=len(s.points), tissue=body.tissue.net.n, height=c.height, character=Path(path).stem.capitalize(), rights=rights)
    d |= outside(c, s)
    d |= dict(
        points=pack(s.file_points, "<f4"), faces=pack(s.faces, "<u4"), bones=pack(s.bones, "<u2"), weights=pack(np.round(s.weights * 65535), "<u2")
    )
    d |= dict(made=pack(c.made, "<f4"), joints=pack(c.file_joints, "<f4"))
    d |= dict(turn=pack(np.round(turn * 32767), "<i2"), place=pack(k["place"], "<f4"), line=pack(k["line"], "<f4"), air=pack(k["air"] * 1000, "<f4"))
    d |= dict(off=thin(k["off"], 40), blood=thin(k["blood"], 8), sweat=thin(k["sweat"], 6))
    # muscles: their ways ten times a second, how long and how tense
    d |= dict(holds=pack(np.round(k["holds"][::2] * 8000), "<i2"), start=pack(np.r_[m.start, m.end[-1:]], "<u2"), meat=pack(m.meat, "<f4"))
    d |= dict(volume=pack(m.volume * 1e6, "<f4"), long=pack(np.round(k["long"][::2] * 1e4), "<u2"), active=pack(np.round(k["active"] * 255), "<u1"))
    # chest: ribs, lungs and diaphragm for eight fillings, hung on the bones of the trunk
    air = np.linspace(0, float(k["air"].max()) * 1.02 + 1e-5, 8)
    ribs, lungs, dome = [], [], []
    for a in air:
        chest.set(a)
        ribs.append(chest.ribs()), lungs.append(chest.lungs()), dome.append(chest.diaphragm())
    parts = dict(ribs=np.array(ribs), lungs=np.array([np.concatenate([p for p, _ in q]) for q in lungs]), dome=np.array([p for p, _ in dome]))
    n = len(lungs[0][0][0])
    d |= dict(
        fill=pack(air * 1000, "<f4"), lung_faces=pack(np.concatenate((lungs[0][0][1], lungs[0][1][1] + n)), "<u4"), dome_faces=pack(dome[0][1], "<u4")
    )
    trunk = np.isin(s.segment, [0, 1, 2]) & (s.up < 0.9)
    for q, p in parts.items():
        d[q] = pack(p.reshape(len(air), -1, 3), "<f4")
        up = (p[0].reshape(-1, 3)[:, 1] - s.low[1]) / (s.top[1] - s.low[1])
        d[q + "_bones"], d[q + "_weights"] = hang(s, trunk, up)
    d["joint"] = pack(c.joints, "<f4")
    print(f"{len(turn)} pictures written down in {time.time() - begun:.0f} s")
    return d


def ways():
    from .muscles import WAYS

    return WAYS


def hang(s, trunk, up):
    """bones for points inside the trunk: the mean of the skin at the same height"""
    W = np.zeros((len(s.points), len(s.character.parent)))
    np.add.at(W, (np.arange(len(W))[:, None], s.bones), s.weights)
    w = np.exp(-(((up[:, None] - s.up[trunk][None]) / 0.03) ** 2)) @ W[trunk]
    b = np.argsort(-w, 1)[:, :4]
    w = np.take_along_axis(w, b, 1)
    return pack(b, "<u2"), pack(np.round(w / w.sum(1, keepdims=True) * 65535), "<u2")


def main():
    a = argparse.ArgumentParser(description="makes a web page that shows what lies under the skin of a character")
    a.add_argument("character", nargs="?", help="a .glb file; default: Alex, the example of the series")
    a.add_argument("--out", default="neuralbody-demo.html")
    a.add_argument("--no-open", action="store_true")
    a = a.parse_args()
    path = Path(a.character) if a.character else alex()
    d = record(nce.load(path), path)
    page = Path(__file__).with_name("demo.html").read_text(encoding="utf-8")
    out = Path(a.out).resolve()
    out.write_text(page.replace("/*DATA*/ null", json.dumps(d, separators=(",", ":"))), encoding="utf-8")
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")
    if not a.no_open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
