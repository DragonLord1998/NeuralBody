// Flesh as the slow simulation moves it (train/chest.py, train/lower.py): two small networks that learned from it (train/learn.py), one for the chest,
// one for belly, seat and thighs, on the skin of one character (train/onto.py). They go on by themselves, 60 times a second, from how the bones under the
// flesh move and how hard the muscles pull. Where they know the skin, the springs of tissue.js have nothing to say; everywhere else those go on as before.
//
//   const learned = learnedOf(await load('alex.learned'), d);   // d: what `read` of tissue.js gives; null if it is for another character
//   learned.step(bones, dt, muscles);                           // once a moment; muscles: Muscles of muscles.js, or null
//   learned.lays(softness, carried); learned.on, learned.way    // points of the closed skin, and how far each has gone, in the axes of the file
//   learned.touched(o, x, y, z)                               // before step: so many newtons push the skin round point o of the closed skin, in the axes of the file
//   learned.wears(forces)                                       // the same for all points at once, from now on: what clothes press with; null: nothing
//   learned.posed, learned.bends                                // the skin that has to be seen in its pose to know which way it looks, and how much so
//   learned.near, learned.share                                               // the same for the points of the soft layer, and how much of each they move, 0..1

import { fast, WIDE } from './fast.js';

const STEP = 1 / 60;
const G = 9.81;
const MANY = 8; // steps in one moment at most
const LEAP = 1.2; // metres in one moment: that is a cut, as in tissue.js
const COMES_IN = 1; // seconds, where somebody was moving with springs before
const COMES = 90; // steps after a cut until flesh hangs as it does in this pose
const REST = 0.01; // of the strength of a muscle: less is none, as in train/tense.py
const FOLDS = 0.5; // seconds: what lasts longer is how flesh folds and hangs in a pose, and softer flesh does that the same way
const GRIPS = 1e-6;
const DRESSED = 0.25; // seconds in which two thirds of what clothes press with come to be felt: it is measured now and then only
const PUSH = 2; // newtons at one place that count as 1, as in train/learn.py

/** null if the file is for another character */
export function learnedOf(buffer, d) {
  const bytes = new Uint8Array(buffer);
  const end = bytes.indexOf(10) + 1;
  const head = JSON.parse(new TextDecoder().decode(bytes.subarray(0, end)));
  if (head.learned_flesh !== 1) throw new Error('not a file of train/onto.py');
  if (head.points !== d.lay_at.length - 1) return null;
  return new Learned(head, buffer, end, d);
}

class Learned {
  constructor(head, buffer, at, d) {
    const next = (Kind, n) => ((at += n * Kind.BYTES_PER_ELEMENT), new Kind(buffer, at - n * Kind.BYTES_PER_ELEMENT, n));
    this.pieces = head.pieces.map((p) => {
      const { points, shapes: K, layers, told } = p;
      const [size, most, low, high] = [K, K, told, told].map((n) => next(Float32Array, n));
      const { places = [] } = p; // the middles of what it feels touches at
      const net = Object.fromEntries(layers.map(([k, rows, across]) => [k, { rows, across, w: next(Float32Array, rows * across) }]));
      const on = next(Int32Array, points);
      const share = next(Float32Array, points);
      const homes = next(Float32Array, places.length ? 3 * points : 0);
      const table = next(Int16Array, 3 * points * K);
      at = (at + 3) & ~3;
      return new Piece({ ...p, size, most, low, high, net, on, share, places, homes, ...Object.fromEntries(['force', 'goal', 'worn'].map((k) => [k, new Float32Array(3 * places.length)])), table });
    });
    const [posed, each] = head.posed;
    this.posed = { of: next(Int32Array, posed), bones: next(Int32Array, posed * each), much: next(Float32Array, posed * each), each };
    const many = d.lay_at.length - 1;
    const slot = new Int32Array(many).fill(-1);
    this.on = Int32Array.from(new Set(this.pieces.flatMap((p) => [...p.on])));
    this.on.forEach((o, k) => (slot[o] = k));
    for (const p of this.pieces) p.slot = p.on.map((o) => slot[o]);
    this.whole = new Float32Array(this.on.length); // of both together, for each of `on`
    for (const p of this.pieces) p.slot.forEach((k, i) => (this.whole[k] += p.share[i]));
    this.thick = new Float32Array(this.on.length); // the part of it that knows how thick muscles get
    for (const p of this.pieces) if (p.muscles.length) p.slot.forEach((k, i) => (this.thick[k] += p.share[i]));
    this.way = new Float32Array(3 * this.on.length);
    this.bends = Float32Array.from(this.posed.of, (o) => (slot[o] < 0 ? 0 : Math.min(1, this.thick[slot[o]])));
    for (let k = 0; k < this.whole.length; k++) this.whole[k] = Math.min(1, this.whole[k]);
    // The soft layer goes with the skin above it, each point with all places that hang on it
    const n = d.most.length;
    const of = [];
    this.share = new Float32Array(n);
    const all = new Float32Array(n);
    for (let o = 0; o < many; o++) {
      for (let k = d.lay_at[o]; k < d.lay_at[o + 1]; k++) {
        const [i, v] = [d.lay_of[k], d.lay_by[k]];
        all[i] += v;
        if (slot[o] >= 0) ((this.share[i] += v * this.whole[slot[o]]), of.push([i, slot[o], v]));
      }
    }
    for (let i = 0; i < n; i++) this.share[i] /= all[i] || 1;
    this.free = this.share.reduce((m, v, i) => (v > 0.5 ? Math.max(m, d.most[i]) : m), 0); // metres that flesh can go at all, where it is deepest
    [this.near_of, this.near_on] = [0, 1].map((q) => Uint16Array.from(of, (v) => v[q]));
    this.near_by = Float32Array.from(of, ([i, , v]) => v / all[i]);
    this.near = new Float32Array(3 * n);
    this.feels = this.pieces.find((p) => p.places.length) ?? null; // the one that knows what touches the skin
    if (this.feels) this.shares(slot, d);
    this.here = 1; // 0..1: how far they have come in by now
    this.wanted = true; // false: a device has no time for them, and the springs take over
    this.clear();
  }

  clear() {
    this.last = this.past = null;
    this.wait = 0;
    this.feels?.force.fill(0);
  }

  // which places of train/forces.py a force on a point of the skin belongs to, as there: the nearer, the more, and only those of its own side
  shares(slot, d) {
    const { places, homes, near, on } = this.feels;
    const P = places.length;
    this.place = new Int32Array(d.lay_at.length - 1).fill(-1); // of the closed skin -> which of `on`
    on.forEach((o, i) => (this.place[o] = i));
    this.belongs = new Float32Array(P * on.length);
    for (let i = 0; i < on.length; i++) {
      const [x, y, z] = homes.subarray(3 * i, 3 * i + 3);
      const far = places.map(([a, b, c]) => (a * x > 0 ? ((x - a) ** 2 + (y - b) ** 2 + (z - c) ** 2) / near ** 2 / 2 : Infinity));
      const least = Math.min(...far);
      if (least === Infinity) continue; // in the very middle
      const by = far.map((v) => Math.exp(least - v));
      const all = by.reduce((s, v) => s + v, 0);
      for (let k = 0; k < P; k++) this.belongs[P * i + k] = by[k] / all;
    }
  }

  /** one: which point of the closed skin each point of a mesh is -> how much of each point, 0 to 1, gives way to forces by itself */
  felt(one) {
    return Float32Array.from(one, (o) => (this.feels && this.place[o] >= 0 ? this.feels.share[this.place[o]] : 0));
  }

  /** forces: newtons, three for each point of the closed skin; null: nothing is worn */
  wears(forces) {
    if (!this.feels) return;
    const { goal, on, share, places } = this.feels;
    const P = places.length;
    goal.fill(0);
    if (forces) for (let i = 0; i < on.length; i++) for (let k = 0; k < P; k++) for (let q = 0; q < 3; q++) goal[3 * k + q] += share[i] * this.belongs[P * i + k] * forces[3 * on[i] + q];
  }

  /** so many newtons at a point of the closed skin, until the next `step`; false: the networks do not feel it there */
  touched(o, x, y, z) {
    const i = this.feels ? this.place[o] : -1;
    if (i < 0) return false;
    const { force, places, share } = this.feels;
    const P = places.length;
    for (let k = 0; k < P; k++) {
      const v = share[i] * this.belongs[P * i + k];
      force[3 * k] += v * x;
      force[3 * k + 1] += v * y;
      force[3 * k + 2] += v * z;
    }
    return true;
  }

  // bones: J x 12 in the order of the file
  step(bones, dt, muscles) {
    this.here = Math.min(Math.max(this.here + (this.wanted ? dt : -dt) / COMES_IN, 0), 1);
    if (!this.here) return void ((this.last = null), this.feels?.force.fill(0));
    const now = Float64Array.from(bones);
    const { last } = this;
    const pull = this.pulls(muscles);
    let far = 0;
    if (last) for (const { parts } of this.pieces) for (const p of parts) for (let k = 12 * p + 3; k < 12 * p + 12; k += 4) far = Math.max(far, Math.abs(now[k] - last[k]));
    if (!last || far > LEAP) {
      for (const p of this.pieces) {
        p.begin(now);
        for (let k = 0; k < COMES; k++) p.step(now, pull);
        p.folds.set(p.now);
      }
      ((this.last = this.past = now), (this.wait = 0));
      this.feels?.force.fill(0);
      return;
    }
    this.wait += dt;
    let many = Math.floor(this.wait / STEP + 1e-6);
    let span = dt;
    if (many > MANY) ((many = MANY), (span = this.wait = MANY * STEP));
    const { past } = this;
    const at = (this.at ??= new Float64Array(now.length));
    for (let k = 0; k < many; k++) {
      const t = Math.min(Math.max(1 - (this.wait - (k + 1) * STEP) / span, 0), 1);
      for (const { parts } of this.pieces)
        for (const p of parts)
          for (let q = 12 * p; q < 12 * p + 12; q++) at[q] = last[q] + t * (now[q] - last[q]) + 0.5 * t * (t - 1) * (now[q] - 2 * last[q] + past[q]);
      for (const p of this.pieces) p.step(at, pull);
    }
    this.wait = Math.max(this.wait - many * STEP, 0);
    this.feels?.force.fill(0);
    ((this.past = last), (this.last = now));
  }

  // how hard each muscle pulls beyond what relaxed standing takes, 0..1
  pulls(m) {
    if (!m) return null;
    const pull = (this.pull ??= new Float32Array(m.n));
    for (let k = 0; k < m.n; k++) pull[k] = Math.max(m.pull[k] - m.d.calm[k] - REST, 0);
    return pull;
  }

  // softness: 1 as this body is. carried: how much of a breast is carried by what somebody wears, 0..1: the farther it swings, the more it is held, as in
  // `advance` of tissue.js. Belly, seat and thighs move so little on their own that a suit changes nothing here
  lays(softness, carried) {
    const { way, free } = this;
    way.fill(0);
    this.near.fill(0);
    if (!this.here) return way;
    for (const p of this.pieces) {
      const { K, slot, now, folds, amounts } = p;
      const worn = p.name === 'chest';
      const loose = (0.5 - 0.3 * carried) * free;
      const rest = (1 - 0.55 * carried) * free - loose;
      for (let k = 0; k < K; k++) amounts[k] = worn ? now[k] * softness : folds[k] + (now[k] - folds[k]) * softness;
      const own = p.sum();
      for (let i = 0; i < slot.length; i++) {
        const o = 3 * slot[i];
        let less = 1;
        if (worn && carried) {
          const far = Math.sqrt(own[3 * i] ** 2 + own[3 * i + 1] ** 2 + own[3 * i + 2] ** 2);
          if (far > loose + GRIPS) less = (loose + rest * Math.tanh((far - loose) / rest)) / far;
        }
        way[o] += less * own[3 * i];
        way[o + 1] += less * own[3 * i + 1];
        way[o + 2] += less * own[3 * i + 2];
      }
    }
    const { here, near, near_of, near_on, near_by } = this;
    if (here < 1) for (let k = 0; k < way.length; k++) way[k] *= here;
    for (let k = 0; k < near_by.length; k++) {
      const [i, o, v] = [3 * near_of[k], 3 * near_on[k], near_by[k]];
      near[i] += v * way[o];
      near[i + 1] += v * way[o + 1];
      near[i + 2] += v * way[o + 2];
    }
    return way;
  }
}

const times = ({ rows, across, w }, x, out, add) => {
  for (let i = 0, k = 0; i < rows; i++) {
    let sum = add ? add.w[i] : 0;
    for (let j = 0; j < across; j++, k++) sum += w[k] * x[j];
    out[i] = sum;
  }
  return out;
};
const bend = (x) => {
  for (let i = 0; i < x.length; i++) if (x[i] < 0) x[i] = Math.exp(x[i]) - 1;
  return x;
};

// one network. The same as in chest/net.js, but it is never told more, and never goes further, than in training
class Piece {
  constructor(p) {
    Object.assign(this, p);
    const K = (this.K = p.shapes);
    const { line_weight: line, bent_0_weight: A, bent_2_weight: B } = p.net;
    this.x = new Float32Array(line.across);
    this.l = [new Float32Array(K), new Float32Array(A.rows), new Float32Array(B.rows), new Float32Array(K)];
    for (const k of ['now', 'before', 'folds']) this[k] = new Float32Array(K);
    // WIDE numbers of the first shape, then the same ones of the next
    const n = 3 * p.points;
    const own = new Float32Array(Math.ceil(n / WIDE) * WIDE);
    const table = new Float32Array(K * own.length);
    for (let k = 0, i = 0; k < K; k++) for (let q = 0; q < n; q++, i++) table[Math.floor(q / WIDE) * K * WIDE + k * WIDE + (q % WIDE)] = (p.table[i] * p.size[k]) / 32767;
    this.quick = fast({ own, table, amounts: new Float32Array(K) });
    Object.assign(this, this.quick?.arrays ?? { own, table, amounts: new Float32Array(K) });
    this.ends = Array.from({ length: own.length / WIDE }, (_, c) => this.own.subarray(c * WIDE, c * WIDE + WIDE));
  }

  // all shapes, each so many times as `amounts` says -> the way of every point. WIDE numbers at a time, which a browser does much faster
  sum() {
    const { K, own, table, amounts, quick, ends } = this;
    own.fill(0);
    if (quick) for (let c = 0; c < ends.length; c++) quick.dense(amounts, K, table, c * K, 0, ends[c]);
    else
      for (let c = 0, i = 0; c < own.length; c += WIDE)
        for (let k = 0; k < K; k++) {
          const v = amounts[k];
          for (let q = c; q < c + WIDE; q++) own[q] += v * table[i++];
        }
    return own;
  }

  place(m, k, [x, y, z]) {
    return [0, 4, 8].map((r) => m[k + r] * x + m[k + r + 1] * y + m[k + r + 2] * z + m[k + r + 3]);
  }

  begin(bones) {
    for (const k of ['now', 'before', 'folds']) this[k].fill(0);
    this.was = this.parts.map((b, j) => {
      const p = this.place(bones, 12 * b, this.about[j]);
      return { m: bones.slice(12 * b, 12 * b + 12), p, q: p, w: [0, 0, 0] };
    });
  }

  step(bones, pull) {
    const { K, x, low, high, most, parts, about, was, muscles, force, goal, worn, net } = this;
    const { now: z, before: y, folds } = this;
    for (let k = 0; k < K; k++) ((x[k] = z[k]), (x[K + k] = z[k] - y[k]));
    let n = 2 * K;
    const all = parts.map((b, j) => {
      const m = bones.slice(12 * b, 12 * b + 12);
      const { m: old, p: p1, q: p2, w: w1 } = was[j];
      const p = this.place(m, 0, about[j]);
      const W = (a, c) => (m[a] * (m[c] - old[c]) + m[4 + a] * (m[4 + c] - old[4 + c]) + m[8 + a] * (m[8 + c] - old[8 + c])) / STEP;
      const w = [(W(2, 1) - W(1, 2)) / 2, (W(0, 2) - W(2, 0)) / 2, (W(1, 0) - W(0, 1)) / 2];
      const g = [0, 1, 2].map((k) => (k === 1 ? -G : 0) - (p[k] - 2 * p1[k] + p2[k]) / STEP ** 2);
      for (let k = 0; k < 3; k++) {
        x[n + k] = (m[k] * g[0] + m[4 + k] * g[1] + m[8 + k] * g[2]) / G + (k === 1 ? 1 : 0);
        x[n + 3 + k] = w[k] / 4;
        x[n + 6 + k] = w[k] - w1[k];
      }
      n += 9;
      for (let i = 0; i < 3; i++) for (let l = i; l < 3; l++) x[n++] = (w[i] * w[l]) / 16;
      was[j] = { m, p, q: p1, w };
      return m;
    });
    const [f, ...others] = all;
    for (const m of others) for (let i = 0; i < 3; i++) for (let l = 0; l < 3; l++) x[n++] = f[i] * m[l] + f[4 + i] * m[4 + l] + f[8 + i] * m[8 + l] - (i === l ? 1 : 0);
    for (const of of muscles) x[n++] = pull ? (2 * of.reduce((s, k) => s + pull[k], 0)) / Math.max(of.length, 1) : 0;
    for (let k = 0; k < force.length; k++) {
      worn[k] += (goal[k] - worn[k]) * (STEP / DRESSED);
      x[n++] = (force[k] + worn[k]) / PUSH;
    }
    for (let k = 0; k < low.length; k++) x[2 * K + k] = Math.min(Math.max(x[2 * K + k], low[k]), high[k]);
    const [l0, l1, l2, l3] = this.l;
    times(net.line_weight, x, l0);
    times(net.bent_4_weight, bend(times(net.bent_2_weight, bend(times(net.bent_0_weight, x, l1, net.bent_0_bias)), l2, net.bent_2_bias)), l3, net.bent_4_bias);
    for (let k = 0; k < K; k++) {
      y[k] = Math.min(Math.max(z[k] + l0[k] + l3[k], -most[k]), most[k]);
      folds[k] += (y[k] - folds[k]) * (STEP / FOLDS);
    }
    [this.now, this.before] = [y, z];
  }
}
