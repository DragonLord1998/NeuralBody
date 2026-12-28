"""What soft parts touch: the own forearms, furniture, the floor, and what is carried (js/contact.js, needs node)"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from people import alex, flesh_file, frames, need_node, run, sam, who
from test_flesh import mesh

import nce
from neuralbody import movements
from neuralbody.movements import turn
from neuralbody.shape import measure

HERE = Path(__file__).resolve().parents[1]


def forearm_in_front(c, inward, up=0.12):
    """The left forearm comes level in front of the chest, as if it lay in a sling, and goes down again. inward: radians it turns in from straight ahead"""

    def share(t):
        return movements.smooth(t / 1.2) if t < 2.0 else 1 - movements.smooth((t - 2.0) / 0.4)

    def pose(t):
        p, u = movements.Pose(), share(t)
        p.arm["l"] = [0.12 + 0.2 * u, 0.35 * u, 0.15 + 1.2 * u]
        return p

    elbow, wrist, hips = (c.roles[k] for k in ("forearm_l", "hand_l", "hips"))
    below = [j for j in range(len(c.parent)) if j == elbow or elbow in over(c, j)]
    for k, (turns, places) in enumerate(frames(c, movements.build(c, pose, 3.6, "forearm in front"), 30)):
        u, turns = share(k / 30), np.array(turns)
        now, goal = places[wrist] - places[elbow], np.array([-np.sin(inward), up, np.cos(inward)])
        now, goal = now / np.linalg.norm(now), goal / np.linalg.norm(goal)
        goal = (1 - u) * now + u * goal
        axis = np.cross(now, goal)
        if np.linalg.norm(axis) > 1e-9:
            turns[below] = turn(axis / np.linalg.norm(axis), np.arctan2(np.linalg.norm(axis), now @ goal)) @ turns[below]
        yield turns, c.places(turns, places[hips])


def arms_close(t):
    """both upper arms go ahead by 29 degrees and stay as near to the body as when they hang: so they go into the side of a full chest"""
    p, u = movements.Pose(), movements.smooth(t / 0.8) if t < 1.6 else 1 - movements.smooth((t - 1.6) / 0.4)
    for q in "lr":
        p.arm[q] = [0.12, 0.5 * u, 0.15 + 0.35 * u]
    return p


def over(c, j):
    """the bones that carry bone j"""
    out = set()
    while c.parent[j] >= 0 and c.parent[j] != j:
        j = c.parent[j]
        out.add(j)
    return out


def walking(c):
    """as the engine moves somebody"""
    e = nce.Engine(c)
    e.walk([0, 4])
    for _ in range(90):
        e.step(1 / 60), e.step(1 / 60)
        yield np.array(e.matrices)


def test_contact():
    """it gives way, keeps its volume and comes back; without contact nothing changes"""
    node = need_node()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for c in (alex(), sam()):
            name = who(c).lower()
            mesh(c, d, name)
            (d / f"{name}.flesh").write_bytes(flesh_file(c).read_bytes())
            s = measure(c)
            order = np.argsort(s.first)  # as the file counts the points of the closed skin
            np.asarray(s.bones[order], np.uint32).tofile(d / f"{name}.bones")
            np.asarray(s.weights[order], np.float32).tofile(d / f"{name}.weights")
            j = json.loads((d / f"{name}.json").read_text())
            (d / f"{name}.json").write_text(json.dumps(j | dict(each=int(s.bones.shape[1]))))
            ways = dict(stand=movements.stand(c, 1.5), jumps=movements.jumps(c, 2.0), sit=movements.sit(c, 1.5), lie=movements.lie(c, 1.5))
            all_ = {k: [c.matrices(*f) for f in frames(c, m, 30)] for k, m in ways.items()}
            all_ |= dict(walk=list(walking(c)), across=[c.matrices(*f) for f in forearm_in_front(c, 1.1 if c is alex() else 1.3)])
            all_ |= dict(close=[c.matrices(*f) for f in frames(c, movements.build(c, arms_close, 3.0, "arms close"), 30)])
            for k, moves in all_.items():
                np.array(moves, np.float32).tofile(d / f"{name}_{k}.bin")
        done = subprocess.run([node, HERE / "tests" / "contact.mjs", d], capture_output=True, text=True)
        print(done.stdout.rstrip(), done.stderr[-2000:])
        assert done.returncode == 0


if __name__ == "__main__":
    run(globals())
