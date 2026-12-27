"""Everything under the skin of one character, in time.

    body = Body(character)                      a neural-character-engine Character
    body.step(turns, places, effort, dt)        J x 3 x 3 and J x 3 in the room, {role: 0..1} from an engine or None
    body.offset                                 n x 3 metres, added to character.file_points before the bones move them
    body.values                                 {"blood", "sweat", "wet", "cold"}, one number for every point
    body.wet(where, how_much)                   water from outside

Each part also works alone: muscles.Muscles, breathing.Chest, breath.Breath, circulation.Circulation, tissue.Tissue."""

import numpy as np

from .breath import Breath
from .breathing import Chest
from .circulation import Circulation
from .layer import APART, USUAL
from .muscles import Muscles
from .shape import measure
from .tissue import NETWORK, Tissue, firmer

BURNS = 89.0  # W for every kg of fully tensed muscle that does not move (Umberger et al. 2003, half of it fast fibres)
MUSCLE = 1060.0  # kg/m3
OXYGEN = 20.1e6  # J from a cubic metre of oxygen


class Body:
    """
    use, softer    which regions are soft tissue and how much softer than usual, as {"belly": 1.5}
    parts          leave some out to save time, or because you only need one: ("muscles", "breathing", "circulation", "tissue")
    apart          metres between the points of the soft tissue; 0.020 makes that part about four times quicker
    network        False: the soft tissue goes without its network, every point swings for itself; quicker, but farther from the simulation
    work           0..1: what the body is doing now against the most it can keep up for minutes
    room           dict(air=22, wind=0.15, humid=0.5): degrees C, m/s, 0..1; change it whenever you like
    """

    PARTS = ("muscles", "breathing", "circulation", "tissue")

    def __init__(self, character, use=USUAL, softer=None, age=35, seed=0, parts=PARTS, apart=APART, network=NETWORK):
        c = self.character = character
        s = self.shape = measure(c)
        self.muscles = Muscles(c) if "muscles" in parts else None
        self.chest = Chest(c) if "breathing" in parts else None
        self.blood = Circulation(c, age=age, seed=seed) if "circulation" in parts else None
        self.tissue = Tissue(c, use=use, softer=softer, apart=apart, network=network) if "tissue" in parts else None
        self.breath = Breath(s.weight, s.scale, seed)
        self.room = dict(air=22.0, wind=0.15, humid=0.5)
        self.offset = np.zeros((len(c.file_points), 3), np.float32)
        self.values = self.blood.values if self.blood else {}
        self.work, self.watts, self.long, self.firm = 0.0, 0.0, None, 0.0
        # breathing is worked out in the common pose, the offset is wanted in the axes of the file
        if self.chest:
            made = np.einsum("nk,nkab->nab", s.weights, c.made[s.bones])
            self.air = np.einsum("nba,tnb->tna", made, self.chest.table).astype(np.float32)
        self.normal = s.file_normal.astype(np.float32)

    def step(self, turns, places, effort=None, dt=1 / 30, torque=None, rests=None):
        """effort: {role: 0..1} how hard an engine says the joints work, or one number 0..1 for the whole body instead of what the muscles burn.
        torque: of every joint (muscles.JOINTS x 3, Nm in the room) if an engine knows it; pushes and loads are then right too
        rests: the parts of the body that lie on something, as ("hips", "thigh_l", "thigh_r"), or () for none. None: it is found out"""
        s, c = self.shape, self.character
        turns, places, dt = np.asarray(turns, float), np.asarray(places, float), min(float(dt), 0.25)
        whole = effort if isinstance(effort, (int, float)) else None
        move = np.zeros((len(s.points), 3), np.float32)
        if self.muscles:
            m = self.muscles
            m.step(turns, places, dt, None if whole is not None else effort, torque, self.breath.helpers(), rests)
            self.watts += (self.burnt(dt) - self.watts) * (1 - np.exp(-dt / 2))
            move += (m.lift.astype(np.float32))[:, None] * self.normal
        free = 0.8 * (self.breath.most - self.breath.rest) * OXYGEN  # watts on top of rest, without what oxygen debt adds
        self.work = float(whole if whole is not None else self.watts / free)
        air = self.breath.step(self.work, dt)
        if self.chest:
            k = self.chest
            k.set(air)
            t = k.air / k.steps[1]
            i = min(int(t), len(k.steps) - 2)
            move += self.air[i] + np.float32(t - i) * (self.air[i + 1] - self.air[i])
        if self.blood:
            self.blood.step(max(self.work, self.breath.hard * 0.6), dt, **self.room)
            self.values = self.blood.values
        if self.tissue:
            if self.muscles:  # tensed muscles are firmer
                firm = self.muscles.firm()[self.nearest()]
                if np.abs(firm - self.firm).max() > 0.002:
                    self.firm = firm
                    self.tissue.tense(firmer(self.tissue.layer.muscle, firm))
            move += self.tissue.step(c.matrices(turns, places), dt)
        self.offset = move[s.one]
        return self

    def nearest(self):
        """the closed point of the skin nearest to each point of the soft layer"""
        if not hasattr(self, "_nearest"):
            from scipy.spatial import cKDTree

            self._nearest = cKDTree(self.shape.points).query(self.tissue.layer.points)[1]
        return self._nearest

    def burnt(self, dt):
        """watts: heat of tensed muscle, and the work of those that shorten"""
        m = self.muscles
        now = m.length.copy()
        shorter = np.maximum((now if self.long is None else self.long) - now, 0)
        self.long = now
        heat = BURNS * MUSCLE * float((m.volume * np.maximum(m.active - 0.02, 0)).sum())
        return heat + 1.25 * float((m.pull * shorter).sum()) / dt

    def wet(self, where, how_much):
        """water on the skin, 0..1. where: point numbers of the file, a value for each point, or a name (circulation.places)"""
        if self.blood:
            self.blood.wet(where, how_much)
            self.values = self.blood.values

    def press(self, where, kpa):
        """something presses there from now on, until you call it with 0; about 10 kPa make skin pale"""
        if self.blood:
            self.blood.press(where, kpa)

    def clear(self):
        """after a cut: forget how it moved before, keep warmth, sweat and breath"""
        if self.muscles:
            self.muscles.dynamics.clear()
        if self.tissue:
            self.tissue.clear()
        self.long = None

    def report(self):
        """a few numbers for people"""
        out = dict(work=self.work, breaths=self.breath.now[0], litres=1000 * self.breath.air)
        if self.blood:
            b = self.blood
            out |= dict(heart=b.beat, core=b.core, skin=b.skin, sweat_litres_an_hour=b.sweats)
        return {k: round(float(v), 3) for k, v in out.items()}
