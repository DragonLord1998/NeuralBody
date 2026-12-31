// Soft tissue in the browser: the same as neuralbody/tissue.py, without any library. The costly loops are WebAssembly (fast.js).
//
//   const tissue = new Tissue(await load('alex.flesh'));   // made by `python -m neuralbody prepare alex.glb`
//   const offset = tissue.step(matrices, dt);              // matrices: J x 12, rows of 3 x 4, as Character.matrices gives them
//
// offset: metres for every point of the file (n x 3), added to it before the bones move it.
// flesh.js does all this in a worker, with the breath and the normals.

import { fast } from './fast.js';

const STEP = 1 / 60;
const G = 9.81;
const MANY = 8;
const SOFTEST = 1.9; // this one and the next two as in tissue.py
const ROUNDS = 20;
const PART = 0.4;
const KNOWS = 2; // this too
const TENSED = 1.2; // and this
const MOST = 1 + TENSED; // times firmer above a muscle that pulls as hard as it can
const FADES = 1.5; // seconds in which the network comes or goes
const AGAIN = [0.5, 1.5, 4]; // seconds after which a file that did not come is asked for once more

/** the bytes at an address. A server that is busy (429, 5xx) or does not answer is asked again; where there is no such file, that is said at once */
async function fetched(from) {
  for (let k = 0; ; k++) {
    let status = 0; // no answer, one that broke off, or not allowed to look at it from here
    try {
      const answer = await fetch(from);
      if (answer.ok) return await answer.arrayBuffer();
      status = answer.status;
    } catch {}
    if (k === AGAIN.length || (status && status !== 429 && status < 500)) throw new Error(`${from} cannot be loaded${status ? `: ${status}` : ''}`);
    await new Promise((go) => setTimeout(go, 1000 * AGAIN[k]));
  }
}

/** an address, or bytes as they come from a file, packed (gzip) or not -> ArrayBuffer */
export async function load(from) {
  if (typeof from === 'string' || from instanceof URL) from = await fetched(from);
  const all = new Blob([from]);
  const [a, b] = new Uint8Array(await all.slice(0, 2).arrayBuffer());
  if (a !== 0x1f || b !== 0x8b) return all.arrayBuffer(); // some servers unpack it on the way
  return new Response(all.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}

/** what neuralbody/tissue.py packed: a line of JSON that says where each array lies, then the numbers */
export function read(buffer) {
  const bytes = new Uint8Array(buffer);
  const end = bytes.indexOf(10) + 1;
  let head = {};
  try {
    head = JSON.parse(new TextDecoder().decode(bytes.subarray(0, end)));
  } catch {} // no such line at all
  if (head.neural_tissue === 1) return old(buffer, head.arrays, end);
  if (head.neural_flesh !== 2) throw new Error('not a file of `python -m neuralbody prepare`, or one of another version: make it again');
  const { arrays, neural_flesh, ...about } = head;
  const out = { about, shape: {} };
  for (const [k, [kind, at, shape, worth]] of Object.entries(arrays)) {
    const many = shape.reduce((a, b) => a * b, 1);
    out[k] = new { f: Float32Array, i: Int32Array, h: Int16Array, b: Uint8Array }[kind](buffer, end + at, many);
    if (worth) out[k] = Float32Array.from(out[k], (v) => v * worth);
    out.shape[k] = shape;
  }
  return out;
}

/** a file as it was up to 27 December 2026, with its springs worked out: NeuralStudio still has some. To be removed when it has changed over */
function old(buffer, arrays, end) {
  const out = { about: {}, shape: {} };
  for (const [k, [kind, at, size, ...shape]] of Object.entries(arrays)) {
    out[k] = new (kind === 'f' ? Float32Array : Int32Array)(buffer, end + at, size);
    out.shape[k] = shape;
  }
  return out;
}

/** a thin matrix times a table with f columns */
function thin(at, of, by, table, f, out) {
  out.fill(0);
  for (let i = 0, r = 0; i < at.length - 1; i++, r += f)
    for (let k = at[i]; k < at[i + 1]; k++) {
      const v = by[k];
      let c = of[k] * f;
      for (let q = r; q < r + f; q++) out[q] += v * table[c++];
    }
  return out;
}

/** the same for three columns and an empty one, the skin over all of the flesh: the longest sum of all */
function over(at, of, by, table, out) {
  for (let i = 0; i < at.length - 1; i++) {
    let x = 0;
    let y = 0;
    let z = 0;
    for (let k = at[i], end = at[i + 1]; k < end; k++) {
      const v = by[k];
      const c = 4 * of[k];
      x += v * table[c];
      y += v * table[c + 1];
      z += v * table[c + 2];
    }
    out[4 * i] = x;
    out[4 * i + 1] = y;
    out[4 * i + 2] = z;
  }
  return out;
}

/** out += table (n x a) * weights (a x b), for columns of the table that begin at `from` in the weights */
function dense(table, a, weights, from, b, out) {
  const n = table.length / a;
  for (let i = 0; i < n; i++) {
    const o = i * b;
    let p = 0;
    for (; p + 4 <= a; p += 4) {
      // four rows of the weights at once: fewer trips to the memory
      const t = i * a + p;
      const v0 = table[t];
      const v1 = table[t + 1];
      const v2 = table[t + 2];
      const v3 = table[t + 3];
      if (v0 === 0 && v1 === 0 && v2 === 0 && v3 === 0) continue;
      let w0 = (from + p) * b;
      let w1 = w0 + b;
      let w2 = w1 + b;
      let w3 = w2 + b;
      for (let k = o; k < o + b; k++) out[k] += v0 * weights[w0++] + v1 * weights[w1++] + v2 * weights[w2++] + v3 * weights[w3++];
    }
    for (; p < a; p++) {
      const v = table[i * a + p];
      let w = (from + p) * b;
      for (let k = o; k < o + b; k++) out[k] += v * weights[w++];
    }
  }
  return out;
}

/** a table (n x a) times weights (a x 3) */
function dense3(table, a, weights, out) {
  for (let i = 0, t = 0; t < table.length; i += 3) {
    let x = 0;
    let y = 0;
    let z = 0;
    for (let k = 0; k < 3 * a; k += 3) {
      const v = table[t++];
      x += v * weights[k];
      y += v * weights[k + 1];
      z += v * weights[k + 2];
    }
    out[i] = x;
    out[i + 1] = y;
    out[i + 2] = z;
  }
  return out;
}

/** the same row again and again */
const tile = (row, many) => new Float32Array(row.length * many).map((_, i) => row[i % row.length]);
/** out = row (a numbers) * weights (a x b) + start */
const line = (row, weights, start, out) => {
  const b = out.length;
  for (let k = 0; k < b; k++) {
    let sum = start[k];
    for (let i = 0; i < row.length; i++) sum += row[i] * weights[i * b + k];
    out[k] = sum;
  }
  return out;
};
/** three numbers for each point, from tables for x = 0, 0.5 and 1: a curve through the three. The springs are right to a seventh of a millimetre with it */
const between = ([low, half, top], x, some, out) => {
  if (!top) return void out.set(low);
  for (const i of some) {
    const v = x[i];
    const p = (1 - v) * (1 - 2 * v);
    const q = 4 * v * (1 - v);
    const r = v * (2 * v - 1);
    for (let k = 3 * i; k < 3 * i + 3; k++) out[k] = p * low[k] + q * half[k] + r * top[k];
  }
};
const positive = (v) => {
  for (let i = 0; i < v.length; i++) if (v[i] < 0) v[i] = 0;
  return v;
};

export class Tissue {
  /** file: what `load` gives, or what `read` makes of it. quick: false for the plain loops, to compare */
  constructor(file, quick = true) {
    const d = (this.d = file.shape ? file : read(file));
    const n = (this.n = d.most.length);
    const table = (k) => new Float32Array(k);
    this.fix = table(n * 3);
    this.m = new Float64Array(n * 12);
    this.moved = table(n * 4);
    this.skin = table((d.lay_at.length - 1) * 4);
    this.offset = table(d.one.length * 3);
    this.sum = table(n * 3);
    for (const k of ['a', 'b', 'c', 'hold', 'still']) d[k] ??= table(n * 3);
    d.size ??= table(n);
    this.network = this.able = 'w_out' in d; // without the network every point is a spring of its own
    // the springs under the network, those that do without it, and the mixture that is used just now
    this.helped = { a: d.a, b: d.b, c: d.c };
    this.alone = d.like ? { a: table(n * 3), b: table(n * 3), c: table(n * 3) } : this.helped;
    this.drive = table(n * 3);
    this.share = this.much = this.able ? 1 : 0; // how much the network has to say: it fades, or the skin would jerk
    this.do = { dense, thin, over, positive };
    if (this.able) this.connect(quick, table);
    this.bears = 0; // how hard a movement may pull at most, in g; 0: as hard as it does. See tissue.py
    this.learned = null; // the networks that copy the slow simulation, where there are any: learned.js
    this.carried = 1; // how much of it is carried by what somebody wears: 1, a suit; 0, nothing. See tissue.py
    this.softness = this.tensed = 1;
    // what muscles do to the flesh above them; files made before 28 December 2026 do not say it
    this.firms = Boolean(d.like && d.firm_many);
    for (const k of ['pulls', 'taut']) this[k] = table(n);
    this.all = Uint32Array.from({ length: n }, (_, i) => i);
    if (d.like) this.tense();
    else this.blend();
    this.clear();
  }

  /** the tables of the network, for the quick loops */
  connect(quick, table) {
    const { d, n } = this;
    const f = (this.f = d.shape.w_near[1]);
    const m = d.down_at.length - 1;
    d.known ??= table(n * f);
    this.seen = table(n * 21);
    this.h = table(n * f);
    this.h3 = table(n * 3 * f);
    this.g = table(n * f);
    this.up = table(n * f);
    this.c = table(m * f);
    this.c3 = table(m * 3 * f);
    this.e = table(m * f);
    this.first = { w_far1: tile(d.w_far1_start, m), w_far2: tile(d.w_far2_start, m), w_near: tile(d.w_near_start, n) };
    const busy = {};
    for (const k of ['seen', 'h', 'h3', 'g', 'up', 'c', 'c3', 'e', 'moved', 'skin']) busy[k] = this[k];
    const fixed = Object.keys(d).filter((k) => /^(near|far|up|down|lay)_|^w_(seen|far1|far2|near)$/.test(k));
    for (const k of fixed) busy[`d.${k}`] = d[k];
    this.do = (quick && fast(busy, f)) || this.do;
    for (const [k, v] of Object.entries(this.do.arrays ?? {})) k.startsWith('d.') ? (d[k.slice(2)] = v) : (this[k] = v);
  }

  /** all of it so many times softer than for this body, or firmer (below 1); a place that hangs already is not made much softer: a suit would hold it */
  soften(times) {
    this.softness = times;
    this.tense();
  }

  /** times: how many times firmer than at rest each point is, one number or n of them. network: false for springs alone from this moment on,
   *  which takes half the time; `lean` goes there softly. What muscles do comes on top, see `tauten` */
  tense(times = this.tensed, network = this.network) {
    const { d, n } = this;
    if (network !== this.network) this.share = network && this.able ? 1 : 0;
    this.tensed = times;
    this.network = network && this.able;
    for (let i = 0, k = 0; i < n; i++)
      for (const less = d.soft[i] * this.softer(i), e = k + 3; k < e; k++) d.hold[k] = d.frame[9 * i + 3 + (k % 3)] / less;
    this.levels = (this.firms ? [0, 0.5, 1] : [0]).map((x) => ({ more: x * Math.log(MOST) }));
    if (this.able) this.tune('', 'helped');
    this.tune('alone_', 'alone');
    if (this.able) this.knows();
    this.blend();
  }

  /** what the network knows of every place at each level, and what it would say to flesh that hangs still */
  knows() {
    const { d, n, f, levels } = this;
    const row = new Float64Array(d.shape.like[1]);
    this.known = new Float32Array(n * f);
    for (let i = 0; i < n; i++) line(this.place(i, row), d.static, d.start, this.known.subarray(f * i, f * (i + 1)));
    this.knew = Float64Array.from({ length: f }, (_, k) => Math.log(MOST) * (d.static[k] / 2 + d.static[3 * f + k])); // see `place`
    this.seen.fill(0);
    const { known, knew } = this;
    const { known: now } = d;
    levels.forEach((level, l) => {
      for (let k = 0; k < now.length; k += f) for (let q = 0; q < f; q++) now[k + q] = known[k + q] + (l / 2) * knew[q];
      level.still = this.correct().slice();
    });
  }

  /** with the network or without it, but blended over FADES seconds */
  lean(network) {
    this.network = network && this.able;
  }

  /** how many times softer than in the file a point was made */
  softer(i) {
    return Math.min(this.softness, Math.max(1, SOFTEST / this.d.soft[i]));
  }

  /** ... and how many times firmer it is, with the muscles below it */
  firmer(i) {
    return (this.tensed.length ? this.tensed[i] : this.tensed) / this.softer(i);
  }

  /** what a place is like: Net.static */
  place(i, row) {
    for (let k = 0; k < row.length; k++) row[k] = this.d.like[row.length * i + k];
    const more = Math.log(this.firmer(i)); // the two numbers of it that know how firm it is
    row[0] += more / 2;
    row[3] += more;
    return row;
  }

  /** the springs of every point at each level: `springs` in tissue.py */
  tune(which, name) {
    const { d, n, levels } = this;
    const [tune1, start1, tune2, start2] = ['tune1', 'tune1_start', 'tune2', 'tune2_start'].map((k) => d[which + k]);
    const row = new Float64Array(d.shape.like[1]);
    const many = start1.length;
    const h = new Float64Array(many);
    const t = new Float64Array(6);
    const { own } = d;
    for (const level of levels) level[name] = { a: new Float32Array(n * 3), b: new Float32Array(n * 3), c: new Float32Array(n * 3) };
    for (let i = 0; i < n; i++) {
      line(this.place(i, row), tune1, start1, h);
      const alone = own[i] * Math.sqrt(this.firmer(i));
      for (let l = 0; l < levels.length; l++) {
        const { more } = levels[l];
        const { a, b, c } = levels[l][name];
        for (let q = 0; q < 6; q++) t[q] = start2[q];
        for (let k = 0; k < many; k++) {
          const v = Math.tanh(h[k] + more * (tune1[k] / 2 + tune1[3 * many + k])); // see `place`
          for (let q = 0; q < 6; q++) t[q] += v * tune2[6 * k + q];
        }
        const fast = alone * Math.exp(more / 2);
        for (let q = 0; q < 3; q++) {
          const w = fast * Math.exp(1.2 * Math.tanh(t[q]));
          const z = 0.32 * Math.exp(1.1 * Math.tanh(t[3 + q]));
          const e = Math.exp(-z * w * STEP);
          const k = 3 * i + q;
          a[k] = 2 * e * Math.cos(w * STEP * Math.sqrt(1 - z * z));
          b[k] = -e * e;
          c[k] = ((1 - a[k] - b[k]) * G) / (w * w);
        }
      }
    }
  }

  /** how hard each muscle pulls, 0..1 beyond what relaxed standing takes: the flesh above gets firmer, see `firmer` in tissue.py. much: 0..1 of it */
  tauten(pull, much = 1) {
    if (!this.firms) return;
    const { d, n, pulls, taut } = this;
    const { firm_many: many, firm_of: of, firm_by: by, muscle } = d;
    const least = much ? 0.002 : 1e-9; // less than that is no change
    const some = []; // the points that have one
    for (let i = 0, k = 0; i < n; i++) {
      let sum = 0;
      for (const end = k + many[i]; k < end; k++) sum += by[k] * pull[of[k]];
      sum *= much;
      if (Math.abs(sum - pulls[i]) < least) continue;
      pulls[i] = sum;
      taut[i] = -Math.log(1 - muscle[i] + muscle[i] / (1 + TENSED * sum)) / Math.log(MOST);
      some.push(i);
    }
    if (some.length) this.blend(some);
  }

  /** the springs of just now: as firm as the muscles make each point, with as much of the network as there is. some: the points that change */
  blend(some = this.all) {
    const { d, f, share, levels, helped, alone, taut } = this;
    const m = (this.much = share * share * (3 - 2 * share));
    const at = (pick, out) => between(levels.map(pick), taut, some, out);
    if (levels && m < 1) for (const k of ['a', 'b', 'c']) at((level) => level.alone[k], alone[k]);
    if (levels && m > 0) {
      for (const k of ['a', 'b', 'c']) at((level) => level.helped[k], helped[k]);
      at((level) => level.still, d.still);
      const { known, knew } = this;
      const { known: now, size } = d;
      for (const i of some) for (let q = 0, k = f * i; q < f; q++, k++) now[k] = known[k] + taut[i] * knew[q];
      const { a, b, c } = helped;
      for (const i of some) {
        const k = 3 * i;
        size[i] = (c[k] + c[k + 1] + c[k + 2]) / (3 - a[k] - a[k + 1] - a[k + 2] - b[k] - b[k + 1] - b[k + 2]);
      }
    }
    // what lies between two springs that come to rest comes to rest, too
    for (const k of ['a', 'b']) this[k] = m === 1 ? helped[k] : m === 0 ? alone[k] : helped[k].map((v, i) => m * v + (1 - m) * alone[k][i]);
  }

  /** how far a pull moves the springs in one step. Those that do without the network are pulled a little otherwise, to hang where it hangs: see
   *  `follow` in tissue.py */
  drives(pull) {
    const { d, drive, much, helped, alone } = this;
    const { other } = d;
    for (let k = 0, o = 0; k < drive.length; k += 3) {
      let x = pull[k];
      let y = pull[k + 1];
      let z = pull[k + 2];
      const less = Math.min(1, KNOWS / Math.sqrt(x * x + y * y + z * z + 1e-18));
      ((x *= less), (y *= less), (z *= less));
      for (let q = k; q < k + 3; q++, o += 4) {
        let v = much * helped.c[q] * pull[q];
        if (much < 1) v += (1 - much) * alone.c[q] * (pull[q] + (other ? other[o] * x + other[o + 1] * y + other[o + 2] * z + other[o + 3] : 0));
        drive[q] = v;
      }
    }
    return drive;
  }

  /** hang still under this pull, as `settle` in tissue.py */
  settle(pull) {
    const { a, b, d } = this;
    const stiff = a.map((v, k) => 1 - v - b[k]);
    const within = (v, k) => Math.max(-0.98 * d.most[Math.floor(k / 3)], Math.min(0.98 * d.most[Math.floor(k / 3)], v));
    let u = this.drives(pull).map((v, k) => within(v / stiff[k], k));
    this.pull = [pull, pull, pull];
    let part = PART;
    let far = Infinity;
    for (let r = 0; r < ROUNDS; r++) {
      this.u = [u, u, u.slice()];
      this.advance(pull);
      const go = this.u[0].map((v, k) => (part * (v - u[k])) / stiff[k]); // so far the spring would go in the end, if nothing round it changed
      let most = go.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
      if (most > far) ((part /= 2), (most /= 2), go.forEach((v, k) => (go[k] = v / 2)));
      far = most;
      u = u.map((v, k) => within(v + go[k], k));
    }
    this.u = [u, u.slice(), u.slice()];
    this.pull = [pull, pull, pull];
  }

  /** forget the past, after a cut */
  clear() {
    const zero = () => new Float32Array(this.n * 3);
    this.u = [zero(), zero(), zero()];
    this.pull = [zero(), zero(), zero()];
    this.last = null;
    this.wait = 0;
  }

  correct() {
    const { d, f, h, h3, g, up, c, c3, e, fix, first } = this;
    const { dense: times, thin: spread, positive: above } = this.do;
    h.set(d.known);
    above(times(this.seen, 21, d.w_seen, 0, f, h));
    spread(d.down_at, d.down_of, d.down_by, h, f, c);
    for (const k of ['w_far1', 'w_far2']) {
      spread(d.far_at, d.far_of, d.far_by, c, f, c3);
      e.set(first[k]);
      times(c, f, d[k], 0, f, e);
      above(times(c3, 3 * f, d[k], f, f, e));
      for (let i = 0; i < c.length; i++) c[i] += e[i];
    }
    spread(d.near_at, d.near_of, d.near_by, h, f, h3);
    spread(d.up_at, d.up_of, d.up_by, c, f, up);
    g.set(first.w_near);
    times(h, f, d.w_near, 0, f, g);
    times(h3, 3 * f, d.w_near, f, f, g);
    above(times(up, f, d.w_near, 4 * f, f, g));
    return dense3(g, f, d.w_out, fix);
  }

  /** one step of 1/60 s; pull in g, in the axes of the skin */
  advance(pull) {
    const { d, n, seen, a, b, much, carried } = this;
    const { size, still, most } = d;
    const drive = this.drives(pull);
    const [u, u1, u2] = this.u;
    const [f1, f2] = this.pull;
    const next = u2; // the oldest is not needed any more once it has been looked at
    const base = this.fix.slice();
    for (let i = 0, k = 0; i < n; i++) {
      const z = 1 / size[i];
      const s = i * 21;
      for (let q = 0; q < 3; q++, k++) {
        const now = u[k];
        const before = u1[k];
        const then = (base[k] = a[k] * now + b[k] * before + drive[k]);
        if (!much) continue;
        seen[s + q] = now * z;
        seen[s + 3 + q] = (now - before) * z;
        seen[s + 6 + q] = (before - u2[k]) * z;
        seen[s + 9 + q] = (then - now) * z;
        seen[s + 12 + q] = pull[k];
        seen[s + 15 + q] = f1[k];
        seen[s + 18 + q] = f2[k];
      }
    }
    const fix = much && this.correct();
    for (let i = 0, k = 0; i < n; i++) {
      // free up to a part of the way it can go, then more and more slowly, in whatever direction: `ways` and `held` in tissue.py
      const more = Math.min(1.5, this.softer(i));
      const free = Math.min(0.5, (0.5 - 0.3 * carried) * more) * most[i];
      const rest = Math.min(1, (1 - 0.55 * carried) * more) * most[i] - free;
      let far = 0;
      for (let q = k; q < k + 3; q++) far += (next[q] = much ? base[q] + much * (fix[q] - still[q]) * size[i] : base[q]) ** 2;
      far = Math.sqrt(far);
      if (far > free) for (let q = k, less = (free + rest * Math.tanh((far - free) / rest)) / far; q < k + 3; q++) next[q] *= less;
      k += 3;
    }
    this.u = [next, u, u1];
    this.pull = [pull, f1, f2];
  }

  /** where the points would be on stiff flesh, and their axes in the room */
  anchors(matrices) {
    const { d, n } = this;
    const { m } = this;
    const { bones_at, bones_of, bones_by } = d;
    for (let i = 0; i < n; i++) {
      // a row of the bones at a time, so that the sums need not go through the memory
      const from = bones_at[i];
      const to = bones_at[i + 1];
      for (let r = 0; r < 12; r += 4) {
        let x = 0;
        let y = 0;
        let z = 0;
        let w = 0;
        for (let k = from; k < to; k++) {
          const v = bones_by[k];
          const b = 12 * bones_of[k] + r;
          x += v * matrices[b];
          y += v * matrices[b + 1];
          z += v * matrices[b + 2];
          w += v * matrices[b + 3];
        }
        const o = 12 * i + r;
        m[o] = x;
        m[o + 1] = y;
        m[o + 2] = z;
        m[o + 3] = w;
      }
    }
    const x = new Float64Array(n * 3);
    const axes = new Float64Array(n * 9);
    for (let i = 0; i < n; i++) {
      const o = i * 12;
      for (let q = 0; q < 3; q++) {
        const r = o + 4 * q;
        x[i * 3 + q] = m[r] * d.x[i * 3] + m[r + 1] * d.x[i * 3 + 1] + m[r + 2] * d.x[i * 3 + 2] + m[r + 3];
      }
      // the nearest upright axes: the third keeps its way, the first as far as it can
      let cx = m[o + 2];
      let cy = m[o + 6];
      let cz = m[o + 10];
      let l = 1 / Math.sqrt(cx * cx + cy * cy + cz * cz);
      ((cx *= l), (cy *= l), (cz *= l));
      let ax = m[o];
      let ay = m[o + 4];
      let az = m[o + 8];
      const t = ax * cx + ay * cy + az * cz;
      ((ax -= t * cx), (ay -= t * cy), (az -= t * cz));
      l = 1 / Math.sqrt(ax * ax + ay * ay + az * az);
      ((ax *= l), (ay *= l), (az *= l));
      const bx = cy * az - cz * ay;
      const by = cz * ax - cx * az;
      const bz = cx * ay - cy * ax;
      for (let q = i * 9; q < i * 9 + 3; q++) {
        const r0 = d.frame[q];
        const r1 = d.frame[q + 3];
        const r2 = d.frame[q + 6];
        axes[q] = ax * r0 + bx * r1 + cx * r2;
        axes[q + 3] = ay * r0 + by * r1 + cy * r2;
        axes[q + 6] = az * r0 + bz * r1 + cz * r2;
      }
    }
    return [x, axes];
  }

  load(axes, axes0, t, speeding) {
    const out = new Float32Array(this.n * 3);
    for (let i = 0; i < this.n; i++) {
      const px = -speeding[i * 3] / G;
      const py = -speeding[i * 3 + 1] / G - 1;
      const pz = -speeding[i * 3 + 2] / G;
      for (let q = 0; q < 3; q++) {
        const k = i * 9 + q;
        const now = px * axes[k] + py * axes[k + 3] + pz * axes[k + 6];
        const then = px * axes0[k] + py * axes0[k + 3] + pz * axes0[k + 6];
        out[i * 3 + q] = then + t * (now - then) + this.d.hold[i * 3 + q];
      }
    }
    return out;
  }

  /** dents: what says how far every point is pushed on top of its own way, once the step is made; see contact.js */
  step(matrices, dt, dents = null) {
    if (this.share !== (this.network ? 1 : 0)) {
      this.share = Math.min(Math.max(this.share + ((this.network ? 1 : -1) * Math.min(dt, 0.1)) / FADES, 0), 1);
      this.blend();
    }
    const [x, axes] = this.anchors(matrices);
    let far = 0;
    if (this.last) for (let k = 0; k < x.length; k++) far = Math.max(far, Math.abs(x[k] - this.last[0][k]));
    if (!this.last || far > 1.2) {
      // the first picture, or a cut: hang still
      this.clear();
      const pull = this.load(axes, axes, 1, new Float64Array(x.length));
      this.settle(pull);
      this.was = [x, x];
      this.last = [x, axes];
      this.past = x;
      return this.out(dents?.());
    }
    const [x0, axes0] = this.last;
    const before = this.past;
    this.wait += dt;
    let many = Math.floor(this.wait / STEP + 1e-6);
    let slow = 1;
    let span = dt;
    if (many > MANY) {
      many = MANY;
      span = MANY * STEP;
      slow = (span / dt) ** 2;
      this.wait = span;
    }
    for (let k = 0; k < many; k++) {
      const t = Math.min(Math.max(1 - (this.wait - (k + 1) * STEP) / span, 0), 1);
      const at = new Float64Array(x.length);
      const a = new Float64Array(x.length);
      for (let q = 0; q < x.length; q++) {
        at[q] = x0[q] + t * (x[q] - x0[q]) + 0.5 * t * (t - 1) * (x[q] - 2 * x0[q] + before[q]);
        a[q] = ((at[q] - 2 * this.was[0][q] + this.was[1][q]) * slow) / STEP ** 2;
      }
      this.was = [at, this.was[0]];
      if (this.bears) this.held(a);
      this.advance(this.load(axes, axes0, t, a));
    }
    this.wait = Math.max(this.wait - many * STEP, 0);
    this.last = [x, axes];
    this.past = x0;
    return this.out(dents?.());
  }

  /** for bones that jump from one picture to the next: up to half of what is allowed nothing changes, more is held back */
  held(a) {
    const half = (this.bears / 2) * G;
    for (let q = 0; q < a.length; q += 3) {
      const much = Math.hypot(a[q], a[q + 1], a[q + 2]);
      if (much > half) for (let p = q, less = (half * (1 + Math.tanh((much - half) / half))) / much; p < q + 3; p++) a[p] *= less;
    }
  }

  /** how far each point of the soft layer has gone, in its own axes, without what presses: by the springs, or as learned.js says */
  hung() {
    const { learned, n, d } = this;
    const [u] = this.u;
    if (!learned) return u;
    const hung = (this.hangs ??= new Float32Array(3 * n));
    const { near, share, here } = learned;
    for (let i = 0; i < n; i++) {
      const mine = 1 - share[i] * here;
      for (let q = 0; q < 3; q++) {
        const k = 9 * i + q;
        hung[3 * i + q] = mine * u[3 * i + q] + d.frame[k] * near[3 * i] + d.frame[k + 3] * near[3 * i + 1] + d.frame[k + 6] * near[3 * i + 2];
      }
    }
    return hung;
  }

  // the way of every point of the soft layer -> of the closed skin, in the axes of the file
  spread(u) {
    const { d, n, moved, skin } = this;
    for (let i = 0; i < n; i++)
      for (let p = 0; p < 3; p++)
        moved[i * 4 + p] = d.frame[i * 9 + 3 * p] * u[i * 3] + d.frame[i * 9 + 3 * p + 1] * u[i * 3 + 1] + d.frame[i * 9 + 3 * p + 2] * u[i * 3 + 2];
    this.do.over(d.lay_at, d.lay_of, d.lay_by, moved, skin);
  }

  out(dents = null) {
    const { d, skin, offset, learned } = this;
    if (learned) {
      // the springs, where the networks leave them something to say; the networks; and what presses
      const { on, whole, way, here } = learned;
      this.spread(this.u[0]);
      for (let k = 0; k < on.length; k++) {
        const o = 4 * on[k];
        const mine = 1 - whole[k] * here;
        for (let p = 0; p < 3; p++) skin[o + p] = mine * skin[o + p] + way[3 * k + p];
      }
      if (dents) {
        const hangs = (this.hangs_ ??= new Float32Array(skin.length));
        hangs.set(skin);
        this.spread(dents);
        for (let k = 0; k < hangs.length; k++) skin[k] += hangs[k];
      }
    } else if (dents) {
      const u = this.sum;
      for (let k = 0; k < u.length; k++) u[k] = this.u[0][k] + dents[k];
      this.spread(u);
    } else this.spread(this.u[0]);
    const { one } = d;
    for (let i = 0; i < one.length; i++) {
      const o = 4 * one[i];
      offset[3 * i] = skin[o];
      offset[3 * i + 1] = skin[o + 1];
      offset[3 * i + 2] = skin[o + 2];
    }
    return offset;
  }
}
