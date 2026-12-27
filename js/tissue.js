// Soft tissue in the browser: the same as neuralbody/tissue.py, without any library. The costly loops are WebAssembly (fast.js).
//
//   const tissue = new Tissue(await (await fetch('alex.tissue')).arrayBuffer());   // made by Tissue(character).save('alex.tissue')
//   const offset = tissue.step(matrices, dt);   // matrices: J x 12, rows of 3 x 4, as Character.matrices gives them
//
// offset: metres for every point of the file (n x 3), added to it before the bones move it. Tensed muscles are not looked at here.

import { fast } from './fast.js';

const STEP = 1 / 60;
const G = 9.81;
const MANY = 8;

/** what was saved: a line of JSON that says where each array lies, then the numbers */
export function read(buffer) {
  const bytes = new Uint8Array(buffer);
  const end = bytes.indexOf(10) + 1;
  const { neural_tissue, arrays } = JSON.parse(new TextDecoder().decode(bytes.subarray(0, end)));
  if (neural_tissue !== 1) throw new Error('not a file of Tissue.save, or of another version');
  const out = { shape: {} };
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

/** the same row again and again */
const tile = (row, many) => new Float32Array(row.length * many).map((_, i) => row[i % row.length]);
const positive = (v) => {
  for (let i = 0; i < v.length; i++) if (v[i] < 0) v[i] = 0;
  return v;
};

export class Tissue {
  /** quick: false for the plain loops, to compare */
  constructor(buffer, quick = true) {
    const d = (this.d = read(buffer));
    const n = (this.n = d.shape.a[0]);
    const table = (k) => new Float32Array(k);
    this.fix = table(n * 3);
    this.m = new Float64Array(n * 12);
    this.moved = table(n * 3);
    this.skin = table((d.lay_at.length - 1) * 3);
    this.offset = table(d.one.length * 3);
    this.network = 'w_out' in d; // without it every point is a spring of its own
    if (this.network) this.connect(quick, table);
    this.clear();
  }

  /** the tables of the network, for the quick loops */
  connect(quick, table) {
    const { d, n } = this;
    const f = (this.f = d.shape.w_near[1]);
    const m = d.down_at.length - 1;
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
    for (const k of ['seen', 'h', 'h3', 'g', 'up', 'c', 'c3', 'e']) busy[k] = this[k];
    const fixed = Object.keys(d).filter((k) => /^(near|far|up|down)_|^w_(seen|far1|far2|near)$/.test(k));
    for (const k of fixed) busy[`d.${k}`] = d[k];
    this.do = (quick && fast(busy, f)) || { dense, thin, positive };
    for (const [k, v] of Object.entries(this.do.arrays ?? {})) k.startsWith('d.') ? (d[k.slice(2)] = v) : (this[k] = v);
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
    fix.fill(0);
    return dense(g, f, d.w_out, 0, 3, fix);
  }

  /** one step of 1/60 s; pull in g, in the axes of the skin */
  advance(pull) {
    const { d, n, seen, network } = this;
    const [u, u1, u2] = this.u;
    const [f1, f2] = this.pull;
    const next = u2; // the oldest is not needed any more once it has been looked at
    const base = this.fix.slice();
    for (let i = 0, k = 0; i < n; i++) {
      const z = d.size[i];
      const s = i * 21;
      for (let q = 0; q < 3; q++, k++) {
        base[k] = d.a[k] * u[k] + d.b[k] * u1[k] + d.c[k] * pull[k];
        if (!network) continue;
        seen[s + q] = u[k] / z;
        seen[s + 3 + q] = (u[k] - u1[k]) / z;
        seen[s + 6 + q] = (u1[k] - u2[k]) / z;
        seen[s + 9 + q] = (base[k] - u[k]) / z;
        seen[s + 12 + q] = pull[k];
        seen[s + 15 + q] = f1[k];
        seen[s + 18 + q] = f2[k];
      }
    }
    const fix = network && this.correct();
    for (let i = 0, k = 0; i < n; i++) {
      const half = 0.5 * d.most[i]; // free up to half of the way it can go, then more and more slowly
      for (let q = 0; q < 3; q++, k++) {
        const v = network ? base[k] + (fix[k] - d.still[k]) * d.size[i] : base[k];
        const over = Math.abs(v) - half;
        next[k] = over > 0 ? Math.sign(v) * half * (1 + Math.tanh(over / half)) : v;
      }
    }
    this.u = [next, u, u1];
    this.pull = [pull, f1, f2];
  }

  /** where the points would be on stiff flesh, and their axes in the room */
  anchors(matrices) {
    const { d, n } = this;
    const m = this.m.fill(0);
    for (let i = 0; i < n; i++)
      for (let k = d.bones_at[i]; k < d.bones_at[i + 1]; k++) {
        const v = d.bones_by[k];
        if (v) for (let q = i * 12, b = d.bones_of[k] * 12; q < i * 12 + 12; q++, b++) m[q] += v * matrices[b];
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
        const r0 = d.rest[q];
        const r1 = d.rest[q + 3];
        const r2 = d.rest[q + 6];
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

  step(matrices, dt) {
    const { d } = this;
    const [x, axes] = this.anchors(matrices);
    let far = 0;
    if (this.last) for (let k = 0; k < x.length; k++) far = Math.max(far, Math.abs(x[k] - this.last[0][k]));
    if (!this.last || far > 1.2) {
      // the first picture, or a cut: hang still
      this.clear();
      const pull = this.load(axes, axes, 1, new Float64Array(x.length));
      const u = pull.map((v, k) => (v * d.c[k]) / (1 - d.a[k] - d.b[k]));
      this.u = [u, u.slice(), u.slice()];
      this.pull = [pull, pull, pull];
      for (let k = 0; k < 40; k++) {
        this.advance(pull);
        this.u = [this.u[0], this.u[0].slice(), this.u[0].slice()];
      }
      this.was = [x, x];
      this.last = [x, axes];
      this.past = x;
      return this.out();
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
      this.advance(this.load(axes, axes0, t, a));
    }
    this.wait = Math.max(this.wait - many * STEP, 0);
    this.last = [x, axes];
    this.past = x0;
    return this.out();
  }

  out() {
    const { d, n, moved, skin, offset } = this;
    const u = this.u[0];
    for (let i = 0; i < n; i++)
      for (let p = 0; p < 3; p++)
        moved[i * 3 + p] = d.frame[i * 9 + 3 * p] * u[i * 3] + d.frame[i * 9 + 3 * p + 1] * u[i * 3 + 1] + d.frame[i * 9 + 3 * p + 2] * u[i * 3 + 2];
    thin(d.lay_at, d.lay_of, d.lay_by, moved, 3, skin);
    for (let i = 0; i < d.one.length; i++) for (let p = 0; p < 3; p++) offset[i * 3 + p] = skin[d.one[i] * 3 + p];
    return offset;
  }
}
