// How the skin looks at every point: redness, sweat, water and cold, from one number for each zone of the body (neuralbody/blood.py), in the form in
// which NeuralShaders takes it. Water (water.js) makes places wet, redder if it is hot and paler if it is cold. And places that something presses, a
// finger for example: they pale, and the blood comes back within about a second.
import { SHOWS as FULL } from './water.js';

const REFILL = 0.36; // seconds, as in blood.py
const NAMES = ['blood', 'sweat', 'wet', 'cold'];
const SHOWS = 0.004; // less than that is no change

const ramp = (x, a, b) => {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
};

export class Colour {
  // d: the file as `read` of tissue.js gives it; points: the mesh, three numbers each
  constructor(d, points) {
    this.d = d;
    this.points = points;
    this.last = {};
    this.skin = new Float32Array(d.zone_many.length); // one of the four values, at the closed points
    this.spots = new Map();
    this.water = null; // as soon as there was any
    this.touched = new Map(); // closed point: { full, long }: how much blood is there, and for how long it has been pressed
    // sweat glands are not spread evenly: patches about 2 cm wide
    this.patch = new Float32Array(this.skin.length).fill(1);
    const waves = Array.from({ length: 24 }, (_, k) => [1, 2, 3, 4].map((q) => Math.sin(12.9898 * (k + 1) * q + 78.233 * q) * 43758.5453 % 1)); // prettier-ignore
    const seen = new Uint8Array(this.skin.length);
    d.one.forEach((o, i) => {
      if (seen[o]++) return;
      let sum = 0;
      for (const [a, b, c, e] of waves) sum += Math.sin(110 * (a * points[3 * i] + b * points[3 * i + 1] + c * points[3 * i + 2]) + 6.28 * e);
      this.patch[o] = Math.min(Math.max(1 + (1.1 * sum) / 24, 0.4), 1.8);
    });
  }

  // from now on something presses there with so many kPa; 0 lifts it. at: the number of a point, or a place in the axes of the file; size: metres
  press({ at, size = 0.012, kpa = 20 }) {
    const { points, d } = this;
    const name = String(at);
    if (!kpa) return void this.spots.delete(name);
    const [x, y, z] = typeof at === 'number' ? points.subarray(3 * at, 3 * at + 3) : at;
    const spot = new Map();
    for (let i = 0; i < d.one.length; i++) {
      const far = Math.hypot(points[3 * i] - x, points[3 * i + 1] - y, points[3 * i + 2] - z);
      if (far < 1.4 * size) spot.set(d.one[i], kpa * (1 - ramp(far, 0.7 * size, 1.4 * size)));
    }
    for (const o of spot.keys()) if (!this.touched.has(o)) this.touched.set(o, { full: 1, long: 0, cold: this.coldAt(o) });
    this.spots.set(name, spot);
  }

  coldAt(o) {
    const { zone_many, zone_by, zone_of } = this.d;
    let q = 0;
    for (let k = 0; k < o; k++) q += zone_many[k];
    let sum = 0;
    for (const end = q + zone_many[o]; q < end; q++) sum += (zone_by[q] * (this.last.cold?.[zone_of[q]] ?? 0)) / 255;
    return sum;
  }

  refill(dt) {
    for (const [o, t] of this.touched) {
      let kpa = 0;
      for (const spot of this.spots.values()) kpa = Math.max(kpa, spot.get(o) ?? 0);
      const left = 1 - ramp(kpa, 1.5, 9);
      const slow = 1.16 + 1.28 * t.cold; // cold skin takes longer
      t.full += (left - t.full) * (1 - Math.exp(-dt / (left < t.full ? 0.12 : REFILL * slow)));
      t.long = kpa > 3 ? Math.min(t.long + dt, 60) : t.long * Math.exp(-dt / 8);
      t.free = kpa < 1;
      if (!kpa && t.full > 0.995 && t.long < 1) this.touched.delete(o);
    }
  }

  // water: a Water in which something has changed, or null
  // values: { blood, sweat, wet, cold }, each a list with a number for every zone, or one number for all of them; what is missing stays.
  // -> those of the four that are new, with a number for every point of the file; the first time and with water also `runs`, for every
  //    point, and `drips`, [{ at: number of a point, much: g a second }]; or null if nothing has changed
  step(values, dt, water = null) {
    const { d, last, touched } = this;
    const zones = d.about.zones.length;
    const out = {};
    const pressed = touched.size > 0;
    if (pressed) this.refill(dt);
    if (water) this.water = water;
    for (const k of NAMES) {
      const v = values?.[k] ?? last[k] ?? 0;
      const now = typeof v === 'number' ? new Float32Array(zones).fill(v) : Float32Array.from(v);
      if (now.length !== zones) throw new Error(`${zones} zones, not ${now.length} for ${k}`);
      const skin = k === 'blood' && (pressed || this.pressed); // once more after the last one is gone
      if (!skin && !(water && k !== 'sweat') && last[k] && now.every((v, z) => Math.abs(v - last[k][z]) < SHOWS)) continue;
      last[k] = now;
      out[k] = this.spread(k, now);
    }
    if (water) {
      out.runs = this.each(water.runs);
      out.drips = water.drips.map(({ at, much }) => ({ at: d.one.indexOf(at), much }));
    } else if (!this.dry) {
      // said once at the start, so that sweat looks the same before the first water and after it
      out.runs = new Float32Array(d.one.length);
      out.drips = [];
    }
    this.dry = true;
    this.pressed = pressed;
    return Object.keys(out).length ? out : null;
  }

  spread(name, from) {
    const { zone_many, zone_by, zone_of } = this.d;
    const { skin, patch } = this;
    for (let o = 0, q = 0; o < skin.length; o++) {
      let sum = 0;
      for (const end = q + zone_many[o]; q < end; q++) sum += zone_by[q] * from[zone_of[q]];
      skin[o] = sum / 255;
    }
    if (name === 'sweat') for (let o = 0; o < skin.length; o++) skin[o] = Math.min(skin[o] * patch[o], 1);
    const { water } = this;
    if (water && name === 'wet') for (let o = 0; o < skin.length; o++) skin[o] = Math.max(skin[o], Math.min(water.film[o] / FULL, 1));
    if (water && name === 'blood')
      for (let o = 0; o < skin.length; o++) {
        const t = water.warm[o];
        if (t) skin[o] = Math.max(-1, Math.min(1, skin[o] + (t > 0 ? 0.35 * ramp(t, 2, 8) : -0.3 * ramp(-t, 6, 20))));
      }
    if (water && name === 'cold') for (let o = 0; o < skin.length; o++) skin[o] = Math.max(skin[o], ramp(-water.warm[o], 6, 20));
    if (name === 'cold') for (const [o, t] of this.touched) t.cold = skin[o];
    if (name === 'blood')
      for (const [o, { full, long, free }] of this.touched) {
        const back = free ? 0.25 * ramp(long, 5, 40) * ramp(full, 0.6, 1) : 0; // long pressed skin is redder for a while
        skin[o] = Math.max((skin[o] + back) * full - (1 - full), -1);
      }
    return this.each(skin);
  }

  // from the closed points to those of the file
  each(skin) {
    const { one } = this.d;
    const out = new Float32Array(one.length);
    for (let i = 0; i < out.length; i++) out[i] = skin[one[i]];
    return out;
  }
}
