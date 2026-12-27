"""Heart, warmth, blood in the skin and sweat, from one value: how hard the body works.

    heart     65 beats a minute at rest, 208 - 0.7 x age at most (Tanaka et al. 2001); after work it calms down with a time constant of 55 s
    warmth    two temperatures, core and skin, with the regulation of Gagge et al. 1986 (blood in the skin, sweat, shivering is left out)
    sweat     how much each region gives: Taylor and Machado-Moreira 2013, their figures at rest and in exercise. It stays on the skin,
              dries, and runs down where there is too much
    pressing  pushes the blood out; it comes back in about a second, in cold skin more slowly (Schriger and Baraff 1988)

Works alone: Circulation(character).step(work, dt).values"""

import numpy as np

from .shape import SEGMENTS, measure, ramp

CORE, SKIN = 36.8, 33.7  # degrees C, comfortable
# mg of sweat per cm2 and minute: resting in the heat (whole body about 0.4 l an hour), working (about 1 l an hour)
SWEAT = dict(
    head=(0.489, 2.450), chest=(0.393, 1.403), belly=(0.346, 1.053), back=(0.564, 1.658), seat=(0.400, 0.553), thigh=(0.179, 0.706), shin=(0.189, 0.886),
    foot=(0.372, 0.932), sole=(0.240, 0.464), upper_arm=(0.250, 0.606), forearm=(0.370, 0.927), hand=(0.495, 1.851), palm=(0.312, 1.461), armpit=(0.312, 0.850),
)  # fmt: skip
STAYS = 35.0  # g/m2 of water that cling to the skin before it runs
SHOWS = 60.0  # g/m2 that count as 1: with that much on it, skin is covered in drops
SELDOM = 0.1  # seconds between two looks at warmth and sweat
REFILL = 0.36  # seconds: skin that was pressed is its old self after about three of these


class Circulation:
    """
    step(work, dt, air, wind, humid)    work 0..1 of the most this body can keep up for minutes; or watts= the heat the body makes
    values        {"blood" -1..1, "sweat" 0..1, "wet" 0..1, "cold" 0..1}, one number for every point of the file
    beat          heart beats a minute;  pulse  0..1, the wave of the present beat
    core, skin    temperatures in degrees C
    press(where, kPa)     from now on this much presses on these points (0 lifts it)
    wet(where, how_much)  water from outside, 0..1
    """

    def __init__(self, character, age=35, resting=65.0, seed=0):
        s = self.shape = measure(character)
        self.n = len(s.points)
        self.most_beat, self.rest_beat, self.beat = 208 - 0.7 * age, resting, resting
        self.weight, self.square = s.weight, 0.007184 * s.weight**0.425 * (100 * (s.points[:, 1].max() - s.points[:, 1].min())) ** 0.725  # Du Bois
        self.core, self.skin = CORE, SKIN
        self.phase, self.pulse, self.time = 0.0, 0.0, 0.0
        self.dice = np.random.default_rng(seed)
        self.find()
        z = lambda: np.zeros(self.n, np.float32)
        self.film, self.water, self.full, self.pressure, self.long = z(), z(), np.ones(self.n, np.float32), z(), z()
        self.local = self.skin + self.cool
        self.flush = 0.0
        self.sweats = 0.0  # litres an hour
        self.late, self.values, self.flow, self.pressed = 0.0, {}, 6.3, False
        self.look()

    # ---- where things are ----
    def find(self):
        s = self.shape
        p, n, k, z = s.points, s.normal, s.segment, s.scale
        is_ = lambda *names: np.isin(k, [SEGMENTS.index(q) for q in names]).astype(float)
        both = lambda name: is_(f"{name}_l", f"{name}_r")
        spot = lambda q, r: np.exp(-(((p - q) ** 2).sum(1)) / (2 * r * r))
        head = p[k == SEGMENTS.index("head")]
        low, top, wide = head[:, 1].min(), head[:, 1].max(), np.abs(head[:, 0]).max()
        tall = min(top - low, 0.24 * z)  # hair on top does not count
        front = head[(np.abs(head[:, 0]) < 0.02) & (head[:, 1] < low + 0.6 * tall)][:, 2].max()
        face = ramp(n[:, 2], 0.1, 0.6) * is_("head")
        at = lambda x, y, back: np.array([x, low + y * tall, front - back * z])
        cheeks = sum(spot(at(m * 0.036 * z, 0.40, 0.022), 0.016 * z) for m in (1, -1)) * face
        nose = spot(at(0, 0.44, 0.0), 0.011 * z) * is_("head")
        chin = spot(at(0, 0.10, 0.015), 0.016 * z) * face
        brow = spot(at(0, 0.74, 0.020), 0.032 * z) * face
        ears = ramp(np.abs(p[:, 0]), wide - 0.014 * z, wide - 0.004 * z) * is_("head") * (p[:, 1] < low + 0.7 * tall)
        J = s.joint
        knees = sum(spot(J[f"shin_{q}"] + [0, 0, 0.05 * z], 0.045 * z) for q in "lr") * ramp(n[:, 2], 0, 0.5)
        elbows = sum(spot(J[f"forearm_{q}"] + [0, 0, -0.04 * z], 0.035 * z) for q in "lr") * ramp(-n[:, 2], 0, 0.5)
        knuckles = np.zeros(self.n)
        for q in "lr":
            hand = k == SEGMENTS.index(f"hand_{q}")
            far = np.abs(p[:, 0] - J[f"hand_{q}"][0]) / z
            knuckles += hand * np.exp(-(((far - 0.095) / 0.012) ** 2)) * ramp(n[:, 1], 0.2, 0.7)
        neck = is_("neck")
        upper = is_("chest") * ramp(s.up, 0.70, 0.95) * ramp(n[:, 2], 0, 0.5)
        # how much of a flush each place shows; and what of it is always there
        self.shows = np.clip(
            0.42 + 0.58 * cheeks + 0.45 * ears + 0.30 * nose + 0.18 * chin + 0.10 * face + 0.16 * neck + 0.14 * upper + 0.1 * knees, 0, 1
        ).astype(np.float32)
        self.always = (0.20 * cheeks + 0.16 * ears + 0.14 * nose + 0.13 * knees + 0.12 * elbows + 0.17 * knuckles).astype(np.float32)
        self.places = dict(cheeks=cheeks, ears=ears, nose=nose, knees=knees, elbows=elbows, knuckles=knuckles, neck=neck, brow=brow)
        # fingers, toes, nose and ears cool first (degrees C against the mean of the skin)
        ends = both("hand") + both("foot")
        self.cool = (
            1.2 * is_("head", "neck", "chest", "spine") - 1.0 * both("forearm") - 1.0 * both("shin") - 2.6 * ends - 2.0 * np.maximum(nose, ears)
        ).astype(np.float32)
        self.far = (0.25 + 0.75 * ends + 0.35 * (both("forearm") + both("shin")) + 0.6 * np.maximum(nose, ears)).astype(np.float32)
        # sweat
        side = ramp(n[:, 2], -0.3, 0.3)
        w = dict(
            head=is_("head", "neck"), foot=both("foot"), shin=both("shin"), upper_arm=both("upper_arm"), forearm=both("forearm"), hand=both("hand")
        )
        w["chest"], w["back"] = is_("chest") * side, (is_("chest") + is_("spine")) * (1 - side)
        w["belly"], w["thigh"] = (is_("spine") + is_("hips")) * side, both("thigh")
        w["seat"] = is_("hips") * (1 - side)
        w["palm"], w["sole"] = w["hand"] * ramp(-n[:, 1], 0, 0.5), w["foot"] * ramp(-n[:, 1], 0.3, 0.8)
        w["hand"], w["foot"] = w["hand"] - w["palm"], w["foot"] - w["sole"]
        pit = sum(spot(J[f"upper_arm_{q}"] + [0, -0.055 * z, 0], 0.035 * z) for q in "lr") * ramp(-n[:, 1], 0, 0.5)
        w = {q: v * (1 - pit) for q, v in w.items()} | dict(armpit=pit)
        total = sum(w.values())
        rest, work = (sum(w[q] * SWEAT[q][i] for q in w) / np.maximum(total, 1e-9) for i in (0, 1))
        rest, work = rest * (1 + 0.35 * brow), work * (1 + 0.35 * brow + 0.2 * chin)
        mean = lambda v: v / (v * s.area).sum() * s.area.sum()
        self.sweat_rest, self.sweat_work = mean(rest).astype(np.float32), mean(work).astype(np.float32)  # against the mean of the body
        # glands are not spread evenly: patches about 2 cm wide
        q = self.dice.normal(0, 60 / z, (24, 3))
        patch = np.sin(p @ q.T + self.dice.uniform(0, 6.28, 24)).mean(1)
        self.patch = np.clip(1 + 1.1 * patch, 0.4, 1.8).astype(np.float32)
        # where drops run: to the lowest neighbour, on the standing body
        f = s.faces
        a = np.concatenate((f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]))
        b = np.concatenate((f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]))
        o = np.lexsort((p[b, 1], a))
        first = np.flatnonzero(np.r_[True, np.diff(a[o]) > 0])
        self.below = np.arange(self.n)
        self.below[a[o][first]] = b[o][first]
        self.below = np.where(p[self.below, 1] < p[:, 1] - 1e-4, self.below, self.n)  # those with nothing below let it drip
        self.gives = (s.area / np.r_[s.area, 1][self.below]).astype(np.float32)

    # ---- from outside ----
    def points(self, where):
        """points of the file, a mask over them, or a place by name (cheeks, knees ...) -> how much each closed point is meant"""
        if isinstance(where, str):
            return np.clip(self.places[where], 0, 1).astype(np.float32)
        where, out = np.asarray(where), np.zeros(self.n, np.float32)
        if where.dtype == bool or (where.ndim == 1 and len(where) == len(self.shape.one) and where.dtype.kind == "f"):
            np.maximum.at(out, self.shape.one, where.astype(np.float32))
        else:
            out[self.shape.one[where]] = 1
        return out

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
            self.warm(work, self.late, air, wind, humid, watts)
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
        area = self.shape.area
        lost = 0.68 * float((dries * area).sum() / area.sum())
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
            q = q - over + np.bincount(self.below, over * self.gives, self.n + 1)[:-1].astype(np.float32)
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
        s = self.shape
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
        on = lambda v: np.clip(v, 0, 1).astype(np.float32)[s.one]
        sweat = 1.15 * (1 - np.exp(-1.6 * self.film / SHOWS))
        self.values = dict(blood=np.clip(blood, -1, 1).astype(np.float32)[s.one], sweat=on(sweat), wet=on(self.water / SHOWS), cold=on(cold))

    def mean(self, name, place):
        """the mean of a value on a named place (cheeks, ears, knees ...)"""
        w = self.places[place][self.shape.one]
        return float((self.values[name] * w).sum() / w.sum())
