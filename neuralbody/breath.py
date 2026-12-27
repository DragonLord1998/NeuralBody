"""How somebody breathes: how fast and how deep, from how hard the muscles work. Needs NumPy alone, so it also runs where SciPy would be too much
to load, as in Pyodide. What the air does to ribs and skin is in breathing.py, and for a page in js/flesh.js.

    breath = Breath(weight, height / 1.70)        breath.step(work, dt); breath.litres
    lungs = Lungs(engine)                         an engine of NeuralCharacterEngine breathes by it from now on; lungs.litres"""

import math

import numpy as np

USUAL = 1.70  # metres; the volumes below are those of somebody this tall
QUIET = 0.5e-3  # cubic metres, a breath at rest
FULL = 2.8e-3  # what can go in on top of a quiet breath out (inspiratory capacity)
DEEPER = 0.65  # with twice the air, breaths are 2 ** 0.65 times as deep and 2 ** 0.35 times as fast; our own choice
ASLEEP, SHALLOW = 9.0, 0.9  # breaths a minute, and how much of the air of somebody awake; slower than most, so that one sees that they sleep


def ramp(x, a, b):
    """0 up to a, 1 from b on; the one in shape.py is for whole arrays, and needs SciPy"""
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


class Breath:
    """How somebody breathes, from how hard the muscles work.

    Work needs oxygen at once, but heart and lungs follow slowly (tau 35 s). What is missing meanwhile is a debt; it is paid back afterwards, a
    quick part (tau 50 s) and a slow one (15 min). Air follows oxygen: 25 litres for one of oxygen, more when the work is hard. Breaths get
    deeper and faster from the start, a little more of the one than of the other; once a breath takes half of what fits, only faster.

    step(power, dt)   power: watts the muscles burn, or work as 0..1 of the most this body can do for minutes
    air               cubic metres in the lungs on top of a quiet breath out
    rate, depth       breaths a minute, cubic metres
    litres            the same air in litres, as js/flesh.js wants it
    pace              breaths a minute and litres a breath, as they are just now
    strain            0..1, how much neck, shoulders and belly help
    asleep            True: slow breaths with a little less air than awake
    much              how deep it is made to look, 1 as it is
    """

    REST = 3.5e-6 / 60  # cubic metres of oxygen a second for every kg at rest
    MOST = 42e-6 / 60  # and the most, an ordinary adult

    def __init__(self, weight=70.0, scale=1.0, seed=0):
        self.weight, self.size = weight, scale**3
        self.dice = np.random.default_rng(seed)
        self.rest, self.most = self.REST * weight, self.MOST * weight
        self.oxygen, self.quick, self.slow = self.rest, 0.0, 0.0
        self.phase, self.uneven, self.air, self.hold = 0.0, np.ones(2), 0.0, 0.0
        self.time, self.asleep, self.much, self.inward = 0.0, False, 1.0, True
        self._pattern(self.rest)
        self.now = [self.rate, self.depth]

    def _pattern(self, oxygen):
        hard = self.hard = min(max((oxygen - self.rest) / (self.most - self.rest), 0.0), 1.15)
        dead = 1.3e-3 / 60 * self.size
        ventilation = dead + 26 * oxygen * (1 + 0.55 * max(0.0, hard - 0.55) / 0.45)  # cubic metres of air a second
        small, big = QUIET * self.size, 0.5 * (FULL + 1.6e-3) * self.size
        # deeper and faster from the start; once a breath takes half of what fits, only faster
        depth = small * (ventilation / (dead + 26 * self.rest)) ** DEEPER
        depth /= (1 + (depth / big) ** 8) ** (1 / 8)
        self.rate, self.depth = min(max(60 * ventilation / depth, 8.0), 60.0), depth
        self.strain = ramp(hard, 0.35, 0.95)

    def step(self, work, dt):
        need = self.rest + min(max(float(work), 0.0), 2.5) * (self.most - self.rest)  # what the muscles want now
        pay = (self.quick / 50 + self.slow / 900) * (1 - ramp(work, 0.05, 0.3))  # a debt is paid when the work is over
        goal = min(need + pay, 1.05 * self.most)
        self.oxygen += (goal - self.oxygen) * (1 - math.exp(-dt / 35))
        missing = need - self.oxygen
        if missing > 0:
            late = 0.15 + 0.4 * self.hard  # hard work leaves more behind that takes long
            self.quick += (1 - late) * missing * dt
            self.slow += late * missing * dt
        else:  # what is taken in beyond the need pays
            given = -missing * dt
            q = min(self.quick, given * self.quick / 50 / max(pay, 1e-12))
            self.quick -= q
            self.slow = max(0.0, self.slow - (given - q))
        self.debt = self.quick + self.slow
        self._pattern(self.oxygen)
        rate, depth = (ASLEEP, SHALLOW * self.depth * self.rate / ASLEEP) if self.asleep else (self.rate, self.depth)
        k = 1 - math.exp(-dt / 6)
        self.now[0] += k * (rate - self.now[0])
        self.now[1] += k * (depth - self.now[1])
        self.phase += dt * self.now[0] / 60 * self.uneven[0]
        if self.phase >= 1:
            self.phase -= 1
            self.uneven = 1 + np.clip(self.dice.normal(0, 0.05, 2), -0.12, 0.12)  # no breath like the last
        p, into = self.phase, 0.40 + 0.08 * self.hard  # in a little faster than out; out is quick when it is hard
        pause = 0.10 * (1 - self.hard)
        s = ramp(p, 0, into) if p < into else 1 - ramp(p, into, 1 - pause) ** (1 - 0.2 * self.hard)
        goal = self.now[1] * self.uneven[1] * s
        self.time += dt
        self.air = float(self.much * goal * min(1.0, self.time / 1.0))  # softly from the start
        self.inward = p < into
        return self.air

    @property
    def litres(self):
        return 1000 * self.air

    @property
    def pace(self):
        return self.now[0], 1000 * self.now[1]

    def helpers(self):
        """muscles that help when it is hard: {muscle: activation}, for Muscles.step(extra=...)"""
        a = self.strain
        if a < 0.02:
            return {}
        if self.inward:
            return {"sternocleidomastoid": 0.45 * a, "scalenes": 0.6 * a, "trapezius": 0.2 * a, "pectoralis upper": 0.12 * a}
        return {"external oblique": 0.35 * a, "internal oblique": 0.4 * a, "rectus abdominis": 0.25 * a}


class Lungs(Breath):
    """The breath of an engine of NeuralCharacterEngine. With every step the engine tells how hard the joints work; chest and shoulders then rise by
    the same air as the skin above the lungs.

    work    0..1, as Breath takes it
    """

    STANDING = 0.2  # what the engine calls the work of somebody who only stands: that costs next to nothing
    HARD = 1.8  # times what is on top of it: a walk is then a fifth of the most somebody can do for minutes, jumping a third and more
    DEEPEST = 3.2  # quiet breaths; with more, the shoulders of the engine would go up to the ears

    def __init__(self, engine, seed=0):
        super().__init__(float(engine.weight), engine.character.height / USUAL, seed)
        self.quiet, self.work, soul = self.depth, 0.0, engine.soul

        def breathe(dt, work):
            self.work = min(1.0, self.HARD * max(0.0, work - self.STANDING))
            self.step(self.work, dt * engine.rig.beat)  # the engine counts time by the size of the body
            deep = self.now[1] / self.quiet
            soul.breath = self.air / self.quiet * min(1.0, self.DEEPEST / deep)

        soul.breathe = breathe
