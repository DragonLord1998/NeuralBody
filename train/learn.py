"""Teaches a small network what the slow simulation of the chest knows. PyTorch; minutes on a graphics card, longer without.

    python train/chest.py follow alex.npz rest.npz moves.npz clips/
    python train/learn.py clips/ moves.npz chest.net.npz --minutes 20
    python train/learn.py clips/ moves.npz chest.net.npz --test        only the numbers, on movements it never saw
    python train/learn.py clips/ moves.npz chest.net.npz --page chest/chest.net      for the page chest/, with those movements
    python train/learn.py clips.both/ moves.npz chest.net.npz --also forces.npz --shapes 80      with what touches the skin (train/forces.py)
    python train/learn.py clips.lower/ lower.learn.npz lower.net.npz --page chest/lower.net --blocks alex.npz      belly, seat and thighs

The skin is a sum of shapes, found from the clips it may see. The network gets how strongly each shape is there now and one step ago, and what pulls at the
flesh as seen from the rib cage: gravity less the push of the movement, how fast it turns and how fast that changes. It says how strongly each shape is
there a 60th of a second later, and goes on from its own answer. It is judged by how far the skin is off after many steps, which grow from 4 to 90.
Beside it stands the plain rule: the best linear one with the same input."""

import argparse
import gzip
import json
import time
from pathlib import Path
import numpy as np
import torch

DT, SHAPES, WIDE = 1 / 60, 48, 192
PUSH = 2.0  # newtons at one place that count as 1
HIP = np.array([0, 1.2, 0.05])


# the bones of train/lower.py, and the middle of the flesh on them: pelvis, spine, thighs
LOWER = np.array([[0, 0.95, 0], [0, 1.08, 0], [0.09, 0.72, 0], [-0.09, 0.72, 0]])


GROUPS = """gluteus maximus|gluteus medius,tensor|vastus,rectus femoris|biceps femoris,semi|adductor,gracilis|iliopsoas,sartorius|rectus abdominis|oblique|back,multifidus,quadratus"""


def loads(c):
    """a clip -> what the network is told in every step: `pulls`, and where there is one how hard each group of muscles pulls, left and right"""
    f = pulls(c["M"])[: len(c["U"])]
    if "force" in c:  # train/forces.py: what touches the skin
        return np.c_[f, c["force"][: len(f)].reshape(len(f), -1) / PUSH].astype(np.float32)
    if "pull" not in c:
        return f
    return np.c_[f, grouped(c)[: len(f)]].astype(np.float32)


def feels(clips):
    """where something touches the skin in one clip, nothing touches it in those that do not say so"""
    touched = {c["force"].shape[1:] for c in clips if "force" in c}
    for c in clips if touched else ():
        c.setdefault("force", np.zeros((len(c["U"]), *next(iter(touched))), np.float32))


def pulls(M, about=HIP):
    """T x 3 x 4: where the rib cage is -> T x 15: what pulls at the flesh in step t, in its own axes.
    T x bones x 3 x 4: the same for each bone, and how each is turned against the first (9 numbers)"""
    if M.ndim == 4:
        first = M[:, 0, :, :3]
        turned = [np.einsum("tba,tbc->tac", first, M[:, j, :, :3]).reshape(-1, 9) - np.eye(3).ravel() for j in range(1, M.shape[1])]
        return np.concatenate([pulls(M[:, j], LOWER[j]) for j in range(M.shape[1])] + turned, 1).astype(np.float32)
    M = np.concatenate((M[:1], M[:1], M)).astype(float)
    R, p = M[:, :, :3], M[:, :, :3] @ about + M[:, :, 3]
    a = (p[2:] - 2 * p[1:-1] + p[:-2]) / DT**2
    g = np.einsum("tba,tb->ta", R[2:], np.array([0, -9.81, 0]) - a)
    W = np.einsum("tba,tbc->tac", R[1:], (R[1:] - R[:-1]) / DT)
    w = np.stack((W[:, 2, 1] - W[:, 1, 2], W[:, 0, 2] - W[:, 2, 0], W[:, 1, 0] - W[:, 0, 1]), 1) / 2
    da, w = (w[1:] - w[:-1]) / DT, w[1:]
    i, j = np.triu_indices(3)
    return np.c_[g / 9.81 - [0, -1, 0], w / 4, da / 60, w[:, i] * w[:, j] / 16].astype(np.float32)


class Net(torch.nn.Module):
    def __init__(self, K, loads=15):
        super().__init__()
        self.line = torch.nn.Linear(2 * K + loads, K, bias=False)
        self.bent = torch.nn.Sequential(torch.nn.Linear(2 * K + loads, WIDE), torch.nn.ELU(), torch.nn.Linear(WIDE, WIDE), torch.nn.ELU(), torch.nn.Linear(WIDE, K))
        torch.nn.init.zeros_(self.bent[-1].weight), torch.nn.init.zeros_(self.bent[-1].bias)

    def forward(self, z, y, f):
        x = torch.cat((z, z - y, f), -1)
        return z + self.line(x) + self.bent(x)


def go(step, Z, F, start, many):
    """on its own from a true start: start x many x K"""
    z, y, out = Z[start], Z[start - 1], []
    for k in range(1, many + 1):
        z, y = step(z, y, F[start + k]), z
        out.append(z)
    return torch.stack(out, 1)


def grouped(c):
    """steps x 18: how hard each group of muscles pulls, left and right"""
    names = [str(n) for n in c["names"]]
    G = np.array([[n.endswith(q) and any(k in n for k in g.split(",")) for n in names] for g in GROUPS.split("|") for q in ("_l", "_r")], float)
    return (2 * c["pull"] @ (G / np.maximum(G.sum(1), 1)[:, None]).T).astype(np.float32)


def carriers(blocks, moves, parts):
    """the bones that carry the skin of belly, seat and thighs, in every movement 60 times a second; and which of them the network is told about"""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import lower

    s, d = lower.piece(blocks), np.load(moves)
    use = np.unique(s["bones"][np.unique(s["skin"])])
    return {n: d[n][::2][:, use] for n in d["kept"]}, np.searchsorted(use, parts).tolist()


def page(out, net, clips, kept, blocks=None, source=None, also=None):
    """what chest/net.js reads: the shapes, the network, and the movements it never saw, each as the simulation has it as well"""
    V, big = net["shapes"], float(net["big"])
    size = np.abs(V).max(1)
    moves = [(n, c["M"], c["U"] @ (c["S"] @ V.T) / big) for n, c in clips.items() if n in kept]
    keys = [k for k in net if k not in ("shapes", "big")]
    more, pulled = {}, {n: np.zeros((len(z), 0)) for n, _, z in moves}
    about = [HIP.tolist()]
    if blocks:
        M, parts = carriers(blocks, source, np.load(source)["parts"])
        for n, m, z in moves:
            assert np.abs(M[n][: len(z)][:, parts] - m[: len(z)]).max() < 1e-5
        moves, pulled, about = [(n, M[n], z) for n, _, z in moves], {n: grouped(clips[n]) for n in pulled}, LOWER.tolist()
        more = dict(parts=parts, bones=moves[0][1].shape[1], groups=2 * len(GROUPS.split("|")))
    touched = {n: clips[n]["force"][: len(z)].reshape(len(z), -1) for n, _, z in moves if "force" in clips[n] and np.any(clips[n]["force"])}
    if touched:
        more |= dict(places=np.load(also)["middles"].round(5).tolist(), push=PUSH)
    head = dict(points=V.shape[1] // 3, shapes=len(V), big=big, about=about, layers=[[k, *net[k].shape] for k in keys], moves=[dict(name=n, steps=len(z), touched=n in touched) for n, _, z in moves], **more)
    data = json.dumps(head).encode()
    data += b" " * (-(len(data) + 1) % 4) + b"\n"
    data += size.astype("<f4").tobytes() + b"".join(net[k].astype("<f4").tobytes() for k in keys)
    data += b"".join(m[: len(z)].astype("<f4").tobytes() + z.astype("<f4").tobytes() + pulled[n][: len(z)].astype("<f4").tobytes() + (touched[n].astype("<f4").tobytes() if n in touched else b"") for n, m, z in moves)
    data += np.round(V / size[:, None] * 32767).astype("<i2").tobytes()
    out.write_bytes(gzip.compress(data, 9, mtime=0))
    print(f"{out}: {out.stat().st_size / 1e6:.1f} MB")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("clips", type=Path), a.add_argument("moves"), a.add_argument("out", type=Path)
    a.add_argument("--minutes", type=float, default=20)
    a.add_argument("--test", action="store_true"), a.add_argument("--shapes", type=int, default=SHAPES), a.add_argument("--also", help="more movements kept for the test: forces.npz")
    a.add_argument("--page", type=Path), a.add_argument("--blocks")
    a = a.parse_args()
    at = "cuda" if torch.cuda.is_available() else "cpu"
    kept = set(np.load(a.moves)["kept"]) | (set(np.load(a.also)["kept"]) if a.also else set())
    clips = {p.stem: dict(np.load(p)) for p in sorted(a.clips.glob("*.npz")) if ".part" not in p.name}
    if a.page:
        return page(a.page, dict(np.load(a.out)), clips, kept, a.blocks, a.moves, a.also)
    feels(clips.values())
    names = [n for n in clips if n not in kept]
    print(f"{len(names)} movements to learn from, {sum(len(clips[n]['U']) for n in names) / 60:.0f} s; {len(clips) - len(names)} kept for the test")
    if a.test or a.out.exists():
        d = np.load(a.out)
        V, big = d["shapes"], d["big"]
    else:  # the shapes: the largest ones of all clips together
        S = np.concatenate([np.linalg.norm(clips[n]["U"], axis=0)[:, None] * clips[n]["S"] for n in names])
        e, Q = np.linalg.eigh(S @ S.T)
        V = (Q[:, ::-1][:, : a.shapes].T @ S) / np.sqrt(e[::-1][: a.shapes])[:, None]
        # first a movement's own numbers
        big = np.concatenate([c["U"] @ (c["S"] @ V.T) for c in (clips[n] for n in names)]).std(0)[0]
    many = V.shape[1] // 3
    Z = {n: torch.tensor(c["U"] @ (c["S"] @ V.T) / big, dtype=torch.float32, device=at) for n, c in clips.items()}
    F = {n: torch.tensor(loads(c), device=at) for n, c in clips.items()}
    miss = {n: np.sqrt((np.linalg.norm(c["U"] @ c["S"] - (c["U"] @ (c["S"] @ V.T)) @ V) ** 2) / len(c["U"]) / many) * 1000 for n, c in clips.items()}
    T = torch.cat([Z[n] for n in names])
    starts = lambda many: torch.cat([torch.arange(1, len(Z[n]) - many) + o for n, o in zip(names, np.cumsum([0] + [len(Z[n]) for n in names[:-1]]))]).to(at)
    G = torch.cat([F[n] for n in names])
    # the plain rule
    i = starts(1)
    A = torch.cat((T[i], T[i] - T[i - 1], G[i + 1]), 1).double()
    L = torch.linalg.solve(A.T @ A + 1e-3 * torch.eye(A.shape[1], device=at, dtype=torch.double), A.T @ (T[i + 1] - T[i]).double()).float()
    plain = lambda z, y, f: z + torch.cat((z, z - y, f), -1) @ L
    net = Net(len(V), G.shape[1]).to(at)
    net.line.weight.data[:] = L.T
    state = a.out.with_suffix(".pt")
    done = 0.0
    if state.exists():
        d = torch.load(state, map_location=at)
        net.load_state_dict(d["net"])
        done = d["minutes"]
    mm = 1000 * float(big) / np.sqrt(many)  # from the size of the numbers to mm of the skin, rms over its places

    def test(which):
        rows = []
        for n in which:
            with torch.no_grad():
                o = torch.tensor([1], device=at)
                off = [torch.linalg.norm(go(s, Z[n], F[n], o, len(Z[n]) - 2)[0] - Z[n][2:], dim=1) * mm for s in (net, plain)]
            still = torch.linalg.norm(Z[n][2:] - Z[n][:1], dim=1) * mm
            rows.append([float((still**2).mean().sqrt())] + [float(((q**2).mean() + miss[n] ** 2).sqrt()) for q in off] + [float(off[0].max()), miss[n]])  # off: with what the shapes cannot show
            print(f"  {n:14s} {len(Z[n]) / 60:5.1f} s  moves {rows[-1][0]:5.2f}  network off {rows[-1][1]:5.2f} (worst moment {rows[-1][3]:5.2f})  linear rule {rows[-1][2]:7.2f}  the shapes alone {rows[-1][4]:.2f}")
        return np.array(rows)

    if not a.test:
        params = sum(p.numel() for p in net.parameters())
        t0, step, shown, total, s, was = time.time(), 0, 0, a.minutes * 60, None, 0
        best = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
        while (gone := time.time() - t0) < total:
            u = gone / total
            long = int(min(90, 4 * (90 / 4) ** (u / 0.6)))
            for g in best.param_groups:
                g["lr"] = 1e-3 * min(1, step / 200) * 0.5 * (1 + np.cos(np.pi * u)) + 1e-6
            if long != was:
                s, was = starts(long), long
            i = s[torch.randint(len(s), (512,), device=at)]
            noise = 0.01 * torch.randn(2, len(i), len(V), device=at)  # its own small mistakes must die out
            z, y, off = T[i] + noise[0], T[i - 1] + noise[1], 0.0
            for k in range(1, long + 1):
                z, y = net(z, y, G[i + k]), z
                off = off + ((z - T[i + k]) ** 2).sum(1)
            loss = (off / long + 1e-8).sqrt().mean()
            best.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            best.step()
            step += 1
            if gone > shown:
                shown = gone + 30
                print(f"{gone / 60:5.1f} min  {long:2d} steps ahead: off by {loss.item() * mm:.3f} mm", flush=True)
        torch.save(dict(net=net.state_dict(), minutes=done + a.minutes), state)
        np.savez_compressed(a.out, shapes=V.astype(np.float32), big=np.float32(big), **{k.replace(".", "_"): v.cpu().numpy() for k, v in net.state_dict().items()})
        print(f"{params} numbers, trained for {done + a.minutes:.0f} minutes")
    print("mm of the skin of the whole trunk (rms), on its own from the first step to the last")
    print("movements it learned from:"), test(names[:6])
    print("movements it never saw:")
    r = test([n for n in clips if n in kept])
    if len(r):
        print(f"  together: moves {np.sqrt((r[:, 0] ** 2).mean()):.2f}, network off {np.sqrt((r[:, 1] ** 2).mean()):.2f}, linear rule {np.sqrt((r[:, 2] ** 2).mean()):.2f}")


if __name__ == "__main__":
    main()
