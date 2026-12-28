"""Teaches the small network of neuralbody/tissue.py what the slow simulation knows. PyTorch, on the processor.

The network goes on its own for a number of steps and is judged by how far it is from the simulation afterwards; the number grows from 4 to 48.
Half of the time left and right are exchanged. The state is saved every minute, and the next call goes on from there.

    python train/train.py clips/ --minutes 14      repeat it as often as you like; more time, better network
    python train/train.py clips/ --test            only the numbers, on movements and on a body it was not trained with
"""

import argparse
import sys
import time
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import simulate  # noqa: E402
from neuralbody.layer import APART, Layer  # noqa: E402
from neuralbody.tissue import SEEN, STATIC, STEP, Anchors, Net, Tissue, _tune, held, springs  # noqa: E402

WIDE = FAR = 24
LONGEST = 48
ACROSS = 7  # the number of a place that changes its sign in the mirror


class Clip:
    """one movement of the simulation, turned into what the network sees; kept in a file, so that the next start is quick"""

    def __init__(self, name, folder, dice=None):
        """dice: the points of the layer are strewn anew, now and then farther apart, so that the network does not learn one net of points by heart"""
        self.name, keep = name, folder / "seen" / f"{name}.npz"
        self.layer = None
        d = np.load(folder / f"{name}.npz")
        c, self.layer, _, firmer = simulate.scene(name)
        self.bones, self.firmer, moved = d["bones"].astype(float), firmer, d["moved"]
        if "points" in d and (d["points"].shape != self.layer.points.shape or np.abs(d["points"] - self.layer.points).max() > 1e-4):
            raise SystemExit(f"{name}: this clip was made with another version of the character or of the layer. Delete it and simulate it again")
        if dice:
            old = self.layer
            self.layer = Layer(
                c, half=True, shallow=name in simulate.TABLE, seed=int(dice.integers(1, 10000)), apart=dice.choice([APART, APART, 0.014, 0.020])
            )
            d, i = cKDTree(np.c_[old.points, 0.02 * old.normal]).query(np.c_[self.layer.points, 0.02 * self.layer.normal], 4)
            w = np.exp(-((d / 0.008) ** 2)) + 1e-9
            w /= w.sum(1, keepdims=True)
            moved, firmer = np.einsum("nk,tnka->tna", w, moved[:, i]).astype(np.float32), np.exp((w * np.log(firmer)[i]).sum(1))
            self.firmer = firmer
        self.net = Net(self.layer)
        self.static, self.own = map(torch.from_numpy, self.net.static(firmer / self.layer.softer))
        if dice or not keep.exists():
            on, F, x1, x2 = Anchors(self.layer, firmer / self.layer.softer), [], None, None
            for m in self.bones:
                x, R = on.at(m)
                x1, x2 = (x, x) if x1 is None else (x1, x2)
                F.append(on.load(R, (x - 2 * x1 + x2) / STEP**2))
                x1, x2 = x, x1
            F[0] = F[1] = F[2]  # the first two are not known, the simulation was already on its way
            k = dict(load=np.array(F), moved=np.einsum("nba,tnb->tna", self.layer.frame, moved).astype(np.float32))
            if not dice:
                keep.parent.mkdir(exist_ok=True)
                np.savez(keep, **k)
        else:
            k = np.load(keep)
        self.load, self.moved = torch.from_numpy(k["load"]), torch.from_numpy(k["moved"])
        self.most = torch.from_numpy(self.net.most)
        self.soft = torch.from_numpy(self.layer.soft.astype(np.float32))[:, None]
        # what a small way of each point adds to the volume of the body
        l, skin = self.layer, self.layer.shape
        out = np.zeros((len(l.points), 3))
        np.add.at(out, l.of, l.share[:, :, None] * (skin.file_normal * skin.area[:, None])[l.skin][:, None])
        self.out = torch.from_numpy(np.einsum("nba,nb->na", l.frame, out).astype(np.float32))
        self.m, self.like = {}, {}
        for flip in (0, 1):
            self.like[flip] = self.static * torch.tensor([1.0 - 2 * flip * (k == ACROSS) for k in range(STATIC)])
            n, m = self.net, {}
            for k in ("near", "far", "up", "down"):
                q = getattr(n, k)
                v = q.data.copy()
                if flip and k in ("near", "far"):  # what changes across changes the other way in the mirror
                    v[np.repeat(np.arange(q.shape[0]) % 3 == 2, np.diff(q.indptr))] *= -1
                m[k] = torch.sparse_csr_tensor(*(torch.from_numpy(i.astype(np.int64)) for i in (q.indptr, q.indices)), torch.from_numpy(v), q.shape)
            self.m[flip] = m


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.ParameterDict()

        def layer(name, a, b, size=1.0, start=True):
            self.w[name] = torch.nn.Parameter(torch.randn(a, b) * size / a**0.5)
            if start:
                self.w[name + "_start"] = torch.nn.Parameter(torch.zeros(b))

        layer("tune1", STATIC, 16)
        layer("tune2", 16, 6, 0.1)
        layer("seen", SEEN, WIDE, 1.4, False)
        layer("static", STATIC, WIDE, 0.7, False)
        self.w["start"] = torch.nn.Parameter(0.1 * torch.ones(WIDE))
        for k in ("far1", "far2"):
            layer(k, 4 * FAR, FAR)
        layer("near", 5 * WIDE, WIDE, 1.2)
        layer("out", WIDE, 3, 0.02, False)

    def correct(self, seen, known, m):
        w = self.w
        h = torch.relu(seen @ w["seen"] + known)
        c = m["down"] @ h
        for k in ("far1", "far2"):
            c = c + torch.relu(torch.cat((c, (m["far"] @ c).reshape(len(c), -1)), 1) @ w[k] + w[k + "_start"])
        h = torch.relu(torch.cat((h, (m["near"] @ h).reshape(len(h), -1), m["up"] @ c), 1) @ w["near"] + w["near_start"])
        return h @ w["out"]

    def run(self, clip, at, steps, flip=0, noise=0.0, network=True, quiet=0):
        """goes on alone from moment `at` for so many steps -> steps x points x 3.
        quiet: nothing pulls any more after `at` but a steady load; so many steps go by before the ones that count"""
        m = clip.m[flip]
        s = torch.tensor([1.0, -1.0 if flip else 1.0, 1.0])
        a, b, c = springs(clip.own, _tune(clip.like[flip], self.w, torch), torch)
        z = (c.mean(1, keepdim=True) / (1 - a - b).mean(1, keepdim=True)).detach()
        known = clip.like[flip] @ self.w["static"] + self.w["start"]
        still = self.correct(torch.zeros(len(a), SEEN), known, m) if network else 0
        u = [clip.moved[at - k] * s for k in range(3)]
        if noise:
            off = noise * z * torch.randn_like(u[0])
            u = [q + off * (1 + 0.15 * torch.randn(1)) for q in u]
        out = []
        for k in range(1 - quiet, steps + 1):
            f = [clip.load[0 if quiet else max(at + k - q, 0)] * s for q in range(3)]
            with torch.set_grad_enabled(k > 0 and torch.is_grad_enabled()):
                base = a * u[0] + b * u[1] + c * f[0]
                new = base
                if network:
                    seen = torch.cat((u[0] / z, (u[0] - u[1]) / z, (u[1] - u[2]) / z, (base - u[0]) / z, *f), 1)
                    new = base + (self.correct(seen, known, m) - still) * z
                new = held(new, clip.most, torch)
            u = [new, u[0], u[1]]
            if k > 0:
                out.append(new * s)
        return torch.stack(out)


def judge(model, clips, network=True):
    """the whole movement in one go, from the first moments on: error in mm (root mean square over soft points and time), and part of the movement"""
    out = {}
    with torch.no_grad():
        for c in clips:
            on = c.soft[:, 0] > 0.3
            u = model.run(c, 2, len(c.moved) - 3, network=network)
            true = c.moved[3:]
            e, t = (((u - true)[:, on] ** 2).sum(2).mean() ** 0.5).item() * 1000, ((true[:, on] ** 2).sum(2).mean() ** 0.5).item() * 1000
            out[c.name] = (e, t)
    return out


def show(title, r):
    print(title, "  ".join(f"{k} {e:.2f} of {t:.2f} mm ({100 * e / t:.0f} %)" for k, (e, t) in r.items()), flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("folder")
    a.add_argument("--minutes", type=float, default=14)
    a.add_argument("--state", default=None, help="where the state of the training is kept (default: in the folder of the clips)")
    a.add_argument("--rate", type=float, default=3e-3)
    a.add_argument("--whole", type=float, default=50, help="minutes of the whole training: the learning rate falls to a tenth until then")
    a.add_argument("--test", action="store_true")
    a.add_argument("--sample", help="writes a few places of the test clips into this file, for tests/test_tissue.py")
    a = a.parse_args()
    begun, folder = time.time(), Path(a.folder)
    state = Path(a.state or folder / "training.pt")
    there = [n for n in simulate.CLIPS if (folder / f"{n}.npz").exists()]
    tests = [Clip(n, folder) for n in there if "test_" in n]
    torch.manual_seed(0)
    model, dice = Model(), np.random.default_rng(int(time.time()))
    plain = Model()  # springs alone, taught in the same way: what the network has to beat
    plain.load_state_dict(model.state_dict())
    best = torch.optim.Adam(model.parameters(), lr=a.rate)
    best0 = torch.optim.Adam(plain.parameters(), lr=a.rate)
    n, used, mean = 0, 0.0, None
    if state.exists():
        s = torch.load(state)
        model.load_state_dict(s["model"]), plain.load_state_dict(s["plain"]), best.load_state_dict(s["best"]), best0.load_state_dict(s["best0"])
        n, used, mean = s["n"], s["used"], s["mean"]
        print(f"going on after {n} steps, {used / 60:.0f} minutes", flush=True)

    def save():
        torch.save(
            dict(model=model.state_dict(), plain=plain.state_dict(), best=best.state_dict(), best0=best0.state_dict(), n=n, used=used, mean=mean),
            str(state) + ".new",
        )
        Path(str(state) + ".new").rename(state)
        w = {k: v.detach().numpy() for k, v in (mean or model.state_dict()).items()}
        np.savez(folder / "tissue.npz", **{k.removeprefix("w."): v.astype(np.float16) for k, v in w.items()})
        w = {k.removeprefix("w."): v.numpy().astype(np.float16) for k, v in plain.state_dict().items() if "tune" in k}
        np.savez(folder / "springs.npz", **w)

    if not a.test:
        clips = [Clip(n, folder, dice) for n in there if "test_" not in n]
        print(f"{len(clips)} clips to learn from, ready after {time.time() - begun:.0f} s", flush=True)
        start, saved, total, count = time.time(), time.time(), 0.0, 0
        used0 = used
        while time.time() - start < 60 * a.minutes:
            used = used0 + time.time() - start
            part = min(used / 60 / a.whole, 1.0)
            steps = int(4 + (LONGEST - 4) * min(part * 1.6, 1.0) ** 1.5)
            for g in best.param_groups + best0.param_groups:
                g["lr"] = a.rate * 0.05**part * min(1.0, (n + 1) / 100)
            c = clips[dice.integers(len(clips))]
            at, flip = int(dice.integers(2, len(c.moved) - steps - 1)), int(dice.integers(2))
            true = c.moved[at + 1 : at + 1 + steps]
            for m, o, net in ((model, best, True), (plain, best0, False)):
                if not net and n % 4:
                    continue  # so few numbers learn quickly
                u = m.run(c, at, steps, flip, noise=0.02, network=net)
                off = (u - true) * 1000 * (0.3 + 0.7 * c.soft)
                size = (true * 1000).square().sum(2).mean() + 0.3
                loss = off.square().sum(2).mean() / size
                fast = (off[1:] - off[:-1]).square().sum(2).mean() / ((true[1:] - true[:-1]) * 1000).square().sum(2).mean().add(0.05)
                wrong = ((u - true) * c.out).sum((1, 2)).square().mean() / (true.norm(dim=2) * c.out.norm(dim=1)).sum(1).square().mean()
                o.zero_grad()
                (loss + 0.3 * fast + 20 * wrong).backward()  # wrong: volume that the simulation neither wins nor loses
                if net and n % 4 == 0:  # two seconds after the last movement nothing may go on trembling, not even a few points
                    u = m.run(c, at, 6, flip, quiet=120) * 1000
                    speed = (u[1:] - u[:-1]).square().sum(2).mean(0).topk(20).values.mean()  # mm a step
                    (0.2 * torch.log1p(speed / 0.05**2)).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                o.step()
                if net:
                    total, count = total + loss.item() ** 0.5, count + 1
            n += 1
            keep = min(0.998, n / (n + 20))
            now = {k: v.detach().clone() for k, v in model.state_dict().items()}
            mean = now if mean is None else {k: keep * mean[k] + (1 - keep) * v for k, v in now.items()}
            if time.time() - saved > 60:
                saved = time.time()
                save()
                print(
                    f"{used / 60:.1f} min, {n} steps of training, {steps} steps alone, error {100 * total / count:.0f} % of the movement", flush=True
                )
                total, count = 0.0, 0
        used = used0 + time.time() - start
        save()
    if mean:
        model.load_state_dict(mean)
    if tests:
        show("springs:", judge(plain, tests, False))
        show("network:", judge(model, tests))
        if (folder / "tissue.npz").exists():
            check(tests[0], folder)
        if a.sample:
            simulate.sample(folder, a.sample)


def check(clip, folder):
    """the version without torch must do the same"""
    t = Tissue(None, weights=folder / "tissue.npz", layer=clip.layer, firmer=clip.firmer, network=True, carried=0)
    out = []
    begun = time.time()
    for m in clip.bones:
        t.step(m, STEP)
        out.append(t.u[0].copy())
    ms = 1000 * (time.time() - begun) / len(out)
    on, d = clip.layer.soft > 0.3, 1000 * (np.array(out) - clip.moved.numpy())
    print(
        f"with numpy alone, from standing still: {clip.name} {np.sqrt((d[30:, on] ** 2).sum(2).mean()):.2f} mm; {ms:.1f} ms a step for {len(on)} points"
    )


if __name__ == "__main__":
    main()
