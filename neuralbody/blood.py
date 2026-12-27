"""Heart, warmth, blood in the skin and sweat, from one value: how hard the body works. Needs NumPy alone, as breath.py does, so it also runs in
Pyodide.

    heart     65 beats a minute at rest, 208 - 0.7 x age at most (Tanaka et al. 2001); after work it calms down with a time constant of 55 s
    warmth    two temperatures, core and skin, with the regulation of Gagge et al. 1986 (blood in the skin, sweat, shivering is left out)
    sweat     how much each region gives: Taylor and Machado-Moreira 2013, their figures at rest and in exercise. It stays on the skin,
              dries, and runs down where there is too much
    pressing  pushes the blood out; it comes back in about a second, in cold skin more slowly (Schriger and Baraff 1988)

    blood = Blood(weight, height)      blood.step(work, dt); blood.values      one number for every zone of the body (ZONES)
    life = Life(engine)                an engine of NeuralCharacterEngine: one effort drives breath, pulse, colour and sweat; life.tell()

js/flesh.js spreads the numbers of the zones over the points of a character. circulation.py has the same laws for every single point."""

import numpy as np

from .breath import Lungs

CORE, SKIN = 36.8, 33.7  # degrees C, comfortable
STAYS = 35.0  # g/m2 of water that cling to the skin before it runs
SHOWS = 60.0  # g/m2 that count as 1: with that much on it, skin is covered in drops
SELDOM = 0.1  # seconds between two looks at warmth and sweat
REFILL = 0.36  # seconds: skin that was pressed is its old self after about three of these
SIDES = ("armpit", "upper_arm", "elbow", "forearm", "hand", "palm", "knuckles", "thigh", "knee", "shin", "foot", "sole")
MIDDLE = ("head", "brow", "face", "cheeks", "nose", "ears", "chin", "neck", "upper_chest", "chest", "belly", "back", "seat")
ZONES = MIDDLE + tuple(f"{z}_{q}" for q in "lr" for z in SIDES)
# share of the skin; how much of a flush it shows, and what of it is always there; degrees C against the mean of the skin; how much it cools and pales
# first; sweat at rest and at work against the mean of the body. The means of what circulation.py finds on the two example characters
TABLE = dict(
    head=(0.0581, 0.42, 0.00, 1.20, 0.25, 1.51, 2.17),
    brow=(0.0041, 0.52, 0.00, 1.20, 0.25, 2.05, 2.95),
    face=(0.0187, 0.52, 0.00, 1.20, 0.25, 1.51, 2.16),
    cheeks=(0.0020, 1.09, 0.20, 1.20, 0.25, 1.55, 2.23),
    nose=(0.0003, 0.88, 0.16, -0.80, 0.85, 1.56, 2.24),
    ears=(0.0014, 0.91, 0.16, -0.80, 0.85, 1.51, 2.16),
    chin=(0.0006, 0.70, 0.00, 1.20, 0.25, 1.51, 2.61),
    neck=(0.0124, 0.61, 0.00, 1.19, 0.25, 1.52, 2.23),
    upper_chest=(0.0209, 0.56, 0.00, 1.22, 0.25, 1.23, 1.27),
    chest=(0.0382, 0.42, 0.00, 1.21, 0.25, 1.20, 1.22),
    belly=(0.0840, 0.42, 0.00, 0.97, 0.25, 1.07, 0.94),
    back=(0.1062, 0.42, 0.00, 1.25, 0.25, 1.77, 1.49),
    seat=(0.0291, 0.42, 0.00, -0.12, 0.25, 1.27, 0.45),
    armpit=(0.0086, 0.42, 0.00, 0.83, 0.25, 1.02, 0.82),
    upper_arm=(0.0792, 0.42, 0.00, -0.03, 0.24, 0.74, 0.51),
    elbow=(0.0080, 0.42, 0.12, -0.55, 0.45, 0.99, 0.71),
    forearm=(0.0475, 0.42, 0.00, -0.97, 0.60, 1.15, 0.80),
    hand=(0.0257, 0.42, 0.00, -2.62, 1.00, 1.58, 1.68),
    palm=(0.0209, 0.42, 0.00, -2.60, 1.00, 0.89, 1.25),
    knuckles=(0.0028, 0.42, 0.17, -2.59, 1.00, 1.53, 1.63),
    thigh=(0.2175, 0.42, 0.00, -0.01, 0.25, 0.54, 0.62),
    knee=(0.0153, 0.52, 0.13, -0.23, 0.33, 0.57, 0.67),
    shin=(0.1357, 0.42, 0.00, -1.01, 0.61, 0.58, 0.79),
    foot=(0.0443, 0.42, 0.00, -2.64, 1.01, 1.19, 0.85),
    sole=(0.0182, 0.42, 0.00, -2.59, 1.00, 0.68, 0.36),
)  # fmt: skip
# where sweat and water run when there is too much. From the nose, the chin, the hands and the soles it drips, and at the hips the suit takes it
RUNS = dict(head="neck", brow="face", face="neck", cheeks="neck", ears="neck", neck="upper_chest", upper_chest="chest", chest="belly", back="seat")
RUNS |= dict(armpit="chest", upper_arm="forearm", elbow="forearm", forearm="hand", thigh="knee", knee="shin", shin="foot")


def zone_maps():
    of = [z[:-2] if z[-2:] in ("_l", "_r") else z for z in ZONES]
    names = ("area", "shows", "always", "cool", "far", "sweat_rest", "sweat_work")
    maps = {k: np.array([TABLE[z][i] for z in of], np.float32) for i, k in enumerate(names)}
    maps["area"] = maps["area"] * [0.5 if z != q else 1 for z, q in zip(of, ZONES)]
    below = np.zeros((len(ZONES), len(ZONES)))
    for i, (z, q) in enumerate(zip(ZONES, of)):
        if q in RUNS:
            to = RUNS[q] if RUNS[q] in MIDDLE else RUNS[q] + z[-2:]
            below[ZONES.index(to), i] = maps["area"][i] / maps["area"][ZONES.index(to)]
    return maps | dict(below=below, patch=1.0)


def ramp(x, a, b):
    """0 up to a, 1 from b on; the same as in shape.py, which needs SciPy"""
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Blood:
    """
    step(work, dt, air, wind, humid)    work 0..1 of the most this body can keep up for minutes; or watts= the heat the body makes
    values        {"blood" -1..1, "sweat" 0..1, "wet" 0..1, "cold" 0..1}, one number for every zone, in the order of ZONES
    beat          heart beats a minute;  pulse  0..1, the wave of the present beat
    core, skin    temperatures in degrees C;  sweats  litres an hour
    press(zone, kPa)     from now on this much presses there (0 lifts it); "knee_l", or "knee" for both
    wet(zone, how_much)  water from outside, 0..1; "all" for a shower
    pace          warmth and sweat go so many times faster than in life, where sweat takes minutes to show
    """

    def __init__(self, weight=65.0, height=1.70, age=35, resting=65.0, maps=None):
        self.weight, self.square = weight, 0.007184 * weight**0.425 * (100 * height) ** 0.725  # Du Bois
        self.most_beat, self.rest_beat, self.beat = 208 - 0.7 * age, resting, resting
        self.core, self.skin, self.pace = CORE, SKIN, 1.0
        for k, v in (maps or zone_maps()).items():
            setattr(self, k, v)
        z = lambda: np.zeros(len(self.area), np.float32)
        self.phase, self.pulse, self.time = 0.0, 0.0, 0.0
        self.film, self.water, self.full, self.pressure, self.long = z(), z(), z() + 1, z(), z()
        self.local = self.skin + self.cool
        self.flush = 0.0
        self.sweats = 0.0  # litres an hour
        self.late, self.values, self.flow, self.pressed = 0.0, {}, 6.3, False
        self.look()

    # ---- what is meant, and in which form it is given ----
    def points(self, where):
        """a zone, or all of them -> how much each is meant"""
        out = np.array([where in ("all", z, z[:-2]) for z in ZONES], np.float32)
        if not out.any():
            raise KeyError(f"no zone {where!r}; there are {', '.join(MIDDLE + SIDES)}")
        return out

    def out(self, v):
        return v.astype(np.float32)

    def runs(self, over):
        """what runs off a zone, on those below it"""
        return (self.below @ over).astype(np.float32)

    # ---- from outside ----
    def press(self, where, kpa):
        w = self.points(where)
        self.pressure = np.where(w > 0.01, np.float32(kpa) * w, self.pressure)  # softly less towards the edge of a place
        self.pressed = True

    def wet(self, where, how_much):
        self.water = np.maximum(self.water, self.points(where) * np.float32(how_much * SHOWS))
        self.look()

    # ---- time ----
    def step(self, work, dt, air=22.0, wind=0.15, humid=0.5, watts=None):
        work = float(np.clip(work, 0, 1.2))
        self.time += dt
        # the heart: a fast part (the brake of the vagus nerve lets go) and a slow one
        goal = self.rest_beat + (self.most_beat - self.rest_beat) * min(work, 1.0) + 9 * np.clip(self.core - 37.0, 0, 3)
        tau = 22 if goal > self.beat else 55
        self.beat += (min(goal, self.most_beat) - self.beat) * (1 - np.exp(-dt / tau))
        # breath and chance make it a little uneven, less so when it beats fast
        self.phase += dt * self.beat / 60 * (1 + 0.04 * (1 - work) * np.sin(self.time * 1.6))
        self.pulse = float(np.exp(-(((self.phase % 1) - 0.18) ** 2) / 0.012) + 0.3 * np.exp(-(((self.phase % 1) - 0.5) ** 2) / 0.01))
        # blood: the flush of hard work in the face comes before warmth does
        self.flush += (work**1.3 - self.flush) * (1 - np.exp(-dt / (25 if work > self.flush else 70)))
        self.late += dt
        pressed = self.pressed
        if pressed:
            self.refill(dt)
        slow = self.late >= SELDOM
        if slow:  # everything that needs seconds to change
            self.warm(work, self.late * self.pace, air, wind, humid, watts)
            self.late = 0.0
        if slow or pressed:
            self.look()
        return self

    def warm(self, work, dt, air, wind, humid, watts):
        # watts per m2
        a = self.square
        heat = watts / a if watts is not None else 58 + 0.78 * work * 20.1e6 * 42e-6 / 60 * self.weight / a  # four fifths of the burnt oxygen
        warm, warm_skin = max(0.0, self.core - CORE), max(0.0, self.skin - SKIN)
        flow = float(np.clip((6.3 + 120 * warm) / (1 + 0.5 * max(0.0, SKIN - self.skin)), 0.5, 90))  # litres of blood per m2 and hour
        body = 0.1 * self.skin + 0.9 * self.core - (0.1 * SKIN + 0.9 * CORE)
        rate = min(170 * max(0.0, body) * np.exp(warm_skin / 10.7), 800.0)  # g per m2 and hour
        blow = max(3.1, 8.6 * max(wind + 0.6 * work, 0.05) ** 0.53)  # W/m2/K; a working body makes its own wind
        dry = (blow + 4.7) * (self.skin - air)
        damp = lambda t: 0.6105 * np.exp(17.27 * t / (t + 237.3))  # kPa of vapour
        most = 16.5 * blow * max(damp(self.skin) - humid * damp(air), 0.0)  # W/m2, if all skin were wet
        carry = (5.28 + 1.163 * flow) * (self.core - self.skin)
        breath = 0.0014 * heat * (34 - air) + 0.0173 * heat * (5.87 - 7.5 * humid * damp(air))
        wet = self.film + self.water
        covered = wet / (wet + 12.0)  # part of the skin that is wet
        dries = (most / 0.68) * (0.06 + 0.94 * covered)  # g per m2 and hour, everywhere; 0.68 Wh evaporate one gram
        lost = 0.68 * float((dries * self.area).sum() / self.area.sum())
        self.core += dt * (heat - breath - carry) * a / (3490 * 0.9 * self.weight)
        self.skin += dt * (carry - dry - lost) * a / (3490 * 0.1 * self.weight)
        self.sweats = rate * a / 1000
        # on the skin, g/m2
        h = dt / 3600
        hard = np.clip((self.sweats - 0.4) / 0.6, 0, 1)
        part = self.sweat_rest + np.float32(hard) * (self.sweat_work - self.sweat_rest)
        self.film += np.float32(rate * h) * part * self.patch
        take = np.minimum(np.float32(h) * dries.astype(np.float32), wet)
        own = self.film / np.maximum(wet, 1e-6)
        self.film = np.maximum(self.film - take * own, 0)
        self.water = np.maximum(self.water - take * (1 - own), 0)
        for name in ("film", "water"):
            q = getattr(self, name)
            over = np.maximum(q - STAYS, 0) * np.float32(1 - np.exp(-dt / 4))
            q = q - over + self.runs(over)
            setattr(self, name, np.minimum(q, 2 * SHOWS))
        # skin of each place
        chill = max(0.0, SKIN - self.skin)
        goal = self.skin + self.cool * (1 + 0.5 * chill) - np.float32(0.03 * max(most, 0)) * covered * self.far
        self.local += (np.maximum(goal, air) - self.local) * np.float32(1 - np.exp(-dt / 90))
        self.flow = flow

    def refill(self, dt):
        """pressing: above the pressure of the small vessels (about 3 to 7 kPa) the blood is pushed out"""
        left = 1 - ramp(self.pressure, 1.5, 9.0)
        slow = np.clip(1 + 0.16 * (31.0 - self.local), 1, 3)
        self.full += (left - self.full) * (1 - np.exp(-dt / np.where(left < self.full, 0.12, REFILL * slow))).astype(np.float32)
        self.long = np.where(self.pressure > 3, np.minimum(self.long + dt, 60), self.long * np.float32(np.exp(-dt / 8)))
        self.pressed = bool(self.pressure.any() or (self.full < 0.995).any() or (self.long > 1).any())

    def look(self):
        open_ = 0.55 * np.log(max(self.flow, 0.5) / 6.3) / np.log(90 / 6.3)  # 0 at rest, 0.55 wide open
        cold = 1 - ramp(self.local, 22.0, 30.0)
        blood = (
            self.always
            + self.shows * (max(open_, 0) + 0.45 * self.flush)
            + (1.3 * min(open_, 0) * self.far - 0.45 * cold) * (1 - 0.6 * np.clip(self.always * 6, 0, 1))
        )  # cold skin pales, noses and knuckles less
        blood = blood + 0.02 * (self.pulse - 0.3)
        if self.pressed:
            back = 0.25 * ramp(self.long, 5, 40) * ramp(self.full, 0.6, 1.0) * (self.pressure < 1)  # long pressed skin is redder for a while
            blood = (blood + back) * self.full - (1 - self.full)
        on = lambda v: self.out(np.clip(v, 0, 1))
        sweat = 1.15 * (1 - np.exp(-1.6 * self.film / SHOWS))
        self.values = dict(blood=self.out(np.clip(blood, -1, 1)), sweat=on(sweat), wet=on(self.water / SHOWS), cold=on(cold))


class Life(Lungs):
    """Breath and blood of an engine of NeuralCharacterEngine from the same effort: whoever works hard breathes deeper, their heart beats faster, they
    flush and then sweat, and all of it calms down again by itself.

    blood        Blood; life.blood.wet("hand", 0.8), life.blood.press("seat", 8)
    room         dict(air=22, wind=0.15, humid=0.5): degrees C, m/s, 0..1; change it whenever you like
    tell()       what a page needs of it, ready for JSON: flesh.moment({ time, bones, ...what tell() gave })
    """

    def __init__(self, engine, age=35, seed=0):
        super().__init__(engine, seed)
        self.blood = Blood(float(engine.weight), engine.character.height, age)
        self.room, self.calm = dict(air=22.0, wind=0.15, humid=0.5), self.blood.rest_beat

    def step(self, work, dt):
        super().step(work, dt)
        self.blood.rest_beat = self.calm * (0.87 if self.asleep else 1)
        self.blood.step(max(work, 0.6 * self.hard), dt, **self.room)  # the breath knows of the debt that is paid back after work
        return self.air

    def tell(self):
        b = self.blood
        values = {k: [round(float(x), 3) for x in v] for k, v in b.values.items()}
        out = dict(air=round(self.litres, 4), beat=round(b.beat, 1), pulse=round(b.pulse, 2), values=values)
        helps = {k: round(v, 3) for k, v in self.helpers().items()}  # muscles of neck and belly, when breathing is hard
        return out | (dict(helps=helps) if helps else {})
