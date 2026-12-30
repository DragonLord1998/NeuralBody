// What the nerves know of the own body: where each part is and how fast, how heavy it is to move, which force at which place turns which joint.
// The numbers of a state are those of MuJoCo: q = hips (x y z, w x y z), then four numbers for each ball joint and one for each hinge; v = hips in the room,
// their turning in their own axes, then three and one. The order of the joints is the one in which worldOf (body.js) writes the parts.
export const G = 9.81;
export const NOW = 6; // the first six ways of moving belong to nobody's muscles

/** the order of parts in the file for MuJoCo, and where the numbers of each lie */
export function orderOf({ parts }) {
  const out = [],
    go = (k) => (out.push(k), parts.forEach((p, i) => p.up === k && go(i)));
  go(0);
  let q = 7,
    v = 6;
  return out.map((k) => {
    const p = parts[k],
      many = p.up < 0 ? 0 : p.ball ? 3 : (p.hinges || []).length,
      row = { part: k, q, v, many, ball: Boolean(p.ball) };
    ((q += p.ball && many ? 4 : many), (v += many));
    return row;
  });
}

export class Model {
  constructor(body) {
    this.body = body;
    const { parts } = body,
      n = (this.n = parts.length);
    this.order = orderOf(body);
    const last = this.order.at(-1);
    this.nv = last.v + last.many;
    this.nq = last.q + (last.ball ? 4 : last.many);
    this.row = [];
    for (const r of this.order) this.row[r.part] = r;
    this.off = parts.map((p) => (p.up < 0 ? [0, 0, 0] : p.at.map((x, i) => x - parts[p.up].at[i])));
    const zero = (k) => new Float64Array(k);
    Object.assign(this, { R: zero(9 * n), at: zero(3 * n), c: zero(3 * n), w: zero(3 * n), v: zero(3 * n), vj: zero(3 * n), aw: zero(3 * n), aj: zero(3 * n), ac: zero(3 * n), I: zero(9 * n) });
    this.axis = zero(3 * this.nv);
    this.of = new Int8Array(this.nv).fill(-1); // the part that each way of moving turns
    for (const r of this.order) for (let i = 0; i < r.many; i++) this.of[r.v + i] = r.part;
    // which ways of moving carry each part, the hips' six left out
    this.under = parts.map((_, k) => {
      const all = [];
      for (let p = k; parts[p].up >= 0; p = parts[p].up) for (let i = 0; i < this.row[p].many; i++) all.push(this.row[p].v + i);
      return all.sort((a, b) => a - b);
    });
    this.M = zero(this.nv * this.nv);
    this.h = zero(this.nv);
    this.mass = body.weight;
    this.com = [0, 0, 0];
    this.vel = [0, 0, 0];
    this.spin = [0, 0, 0]; // angular momentum about the middle of the weight
  }

  /** where everything is, and how it moves */
  set(q, v) {
    const { R, at, c, w, v: vc, vj, aw, aj, ac, axis, off, order, body } = this,
      { parts } = body;
    this.q = Float64Array.from(q);
    quat(q, 3, R, 0);
    for (let i = 0; i < 3; i++) {
      at[i] = q[i];
      vj[i] = v[i];
      w[i] = R[3 * i] * v[3] + R[3 * i + 1] * v[4] + R[3 * i + 2] * v[5];
      aw[i] = aj[i] = 0;
    }
    for (const { part: k, q: a, v: b, many, ball } of order) {
      const p = parts[k].up;
      if (p >= 0) {
        const o = off[k],
          r = [0, 1, 2].map((i) => R[9 * p + 3 * i] * o[0] + R[9 * p + 3 * i + 1] * o[1] + R[9 * p + 3 * i + 2] * o[2]),
          W = [w[3 * p], w[3 * p + 1], w[3 * p + 2]],
          A = [aw[3 * p], aw[3 * p + 1], aw[3 * p + 2]],
          wr = cross(W, r),
          wwr = cross(W, wr),
          ar = cross(A, r);
        for (let i = 0; i < 3; i++) {
          at[3 * k + i] = at[3 * p + i] + r[i];
          vj[3 * k + i] = vj[3 * p + i] + wr[i];
          aj[3 * k + i] = aj[3 * p + i] + ar[i] + wwr[i];
        }
        if (ball) {
          quat(q, a, TURN, 0);
          chain(R, 9 * p, TURN, 0, R, 9 * k);
          const rel = [0, 0, 0];
          for (let j = 0; j < 3; j++)
            for (let i = 0; i < 3; i++) {
              axis[3 * (b + j) + i] = R[9 * k + 3 * i + j];
              rel[i] += R[9 * k + 3 * i + j] * v[b + j];
            }
          const x = cross(W, rel);
          for (let i = 0; i < 3; i++) ((w[3 * k + i] = W[i] + rel[i]), (aw[3 * k + i] = A[i] + x[i]));
        } else {
          for (let i = 0; i < 9; i++) R[9 * k + i] = R[9 * p + i];
          for (let j = 0; j < many; j++) {
            const e = parts[k].axes[j],
              u = [0, 1, 2].map((i) => R[9 * k + 3 * i] * e[0] + R[9 * k + 3 * i + 1] * e[1] + R[9 * k + 3 * i + 2] * e[2]),
              x = cross(W, u);
            for (let i = 0; i < 3; i++) {
              axis[3 * (b + j) + i] = u[i];
              A[i] += x[i] * v[b + j];
              W[i] += u[i] * v[b + j];
            }
            about(e, q[a + j], TURN);
            chain(R, 9 * k, TURN, 0, R, 9 * k);
          }
          for (let i = 0; i < 3; i++) ((w[3 * k + i] = W[i]), (aw[3 * k + i] = A[i]));
        }
      } else for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) axis[3 * (3 + j) + i] = R[3 * i + j];
      const m = parts[k].middle,
        r = [0, 1, 2].map((i) => R[9 * k + 3 * i] * m[0] + R[9 * k + 3 * i + 1] * m[1] + R[9 * k + 3 * i + 2] * m[2]),
        W = [w[3 * k], w[3 * k + 1], w[3 * k + 2]],
        wr = cross(W, r),
        wwr = cross(W, wr),
        ar = cross([aw[3 * k], aw[3 * k + 1], aw[3 * k + 2]], r);
      for (let i = 0; i < 3; i++) {
        c[3 * k + i] = at[3 * k + i] + r[i];
        vc[3 * k + i] = vj[3 * k + i] + wr[i];
        ac[3 * k + i] = aj[3 * k + i] + ar[i] + wwr[i];
      }
    }
    this.whole();
  }

  whole() {
    const { com, vel, spin, c, v, w, I, R, body, n } = this;
    (com.fill(0), vel.fill(0), spin.fill(0));
    for (let k = 0; k < n; k++) {
      const { mass, inertia: J } = body.parts[k];
      for (let i = 0; i < 3; i++) ((com[i] += (mass * c[3 * k + i]) / this.mass), (vel[i] += (mass * v[3 * k + i]) / this.mass));
      for (let i = 0; i < 3; i++)
        for (let j = 0; j < 3; j++) {
          const [a, b] = [9 * k + 3 * i, 9 * k + 3 * j];
          I[9 * k + 3 * i + j] = R[a] * J[0] * R[b] + R[a + 1] * J[1] * R[b + 1] + R[a + 2] * J[2] * R[b + 2];
        }
    }
    for (let k = 0; k < n; k++) {
      const { mass } = body.parts[k],
        r = [0, 1, 2].map((i) => c[3 * k + i] - com[i]),
        l = cross(r, [0, 1, 2].map((i) => mass * (v[3 * k + i] - vel[i])));
      for (let i = 0; i < 3; i++) spin[i] += l[i] + I[9 * k + 3 * i] * w[3 * k] + I[9 * k + 3 * i + 1] * w[3 * k + 1] + I[9 * k + 3 * i + 2] * w[3 * k + 2];
    }
  }

  /** how a place x (in the room) that goes along with part k moves with each way of moving: line: 3 x nv, turn: 3 x nv or null */
  jac(k, x, line, turn = null) {
    const { nv, axis, at, of, under } = this;
    (line.fill(0), turn?.fill(0));
    for (let i = 0; i < 3; i++) line[i * nv + i] = 1;
    const put = (j, o) => {
      const [a, b, e] = [axis[3 * j], axis[3 * j + 1], axis[3 * j + 2]],
        [x0, x1, x2] = [x[0] - at[o], x[1] - at[o + 1], x[2] - at[o + 2]];
      line[j] = b * x2 - e * x1;
      line[nv + j] = e * x0 - a * x2;
      line[2 * nv + j] = a * x1 - b * x0;
      if (turn) ((turn[j] = a), (turn[nv + j] = b), (turn[2 * nv + j] = e));
    };
    for (let j = 3; j < 6; j++) put(j, 0);
    for (const j of under[k]) put(j, 3 * of[j]);
  }

  /** the acceleration that a place has already without any change of speed */
  drift(k, x) {
    const { at, w, aw, aj } = this,
      r = [0, 1, 2].map((i) => x[i] - at[3 * k + i]),
      W = [w[3 * k], w[3 * k + 1], w[3 * k + 2]],
      a = cross([aw[3 * k], aw[3 * k + 1], aw[3 * k + 2]], r),
      b = cross(W, cross(W, r));
    return a.map((q, i) => q + b[i] + aj[3 * k + i]);
  }

  speed(k, x) {
    const { at, w, vj } = this,
      r = [0, 1, 2].map((i) => x[i] - at[3 * k + i]);
    return cross([w[3 * k], w[3 * k + 1], w[3 * k + 2]], r).map((q, i) => q + vj[3 * k + i]);
  }

  point(k, p) {
    const { R, at } = this;
    return [0, 1, 2].map((i) => at[3 * k + i] + R[9 * k + 3 * i] * p[0] + R[9 * k + 3 * i + 1] * p[1] + R[9 * k + 3 * i + 2] * p[2]);
  }

  /** M: how heavy it is to move each way; h: what weight and speed alone ask for. M a + h = what muscles and touch give.
   *  Along the way: middle, 3 x nv, the way of the middle of the weight; whirl, 3 x nv, that of the angular momentum, and what both have already */
  dynamics() {
    const { nv, n, M, h, body, c, ac, aw, w, I, com, under } = this,
      J = (this.J ??= new Float64Array(3 * nv)),
      T = (this.T ??= new Float64Array(3 * nv)),
      middle = (this.middle ??= new Float64Array(3 * nv)),
      whirl = (this.whirl ??= new Float64Array(3 * nv)),
      line = (this.line ??= [0, 0, 0]),
      curl = (this.curl ??= [0, 0, 0]),
      TI = (this.TI ??= new Float64Array(3 * nv));
    (M.fill(0), h.fill(0), middle.fill(0), whirl.fill(0), line.fill(0), curl.fill(0));
    for (let k = 0; k < n; k++) {
      const { mass } = body.parts[k],
        o = 9 * k,
        ways = (this.ways ??= under.map((u) => [0, 1, 2, 3, 4, 5, ...u]))[k];
      this.jac(k, [c[3 * k], c[3 * k + 1], c[3 * k + 2]], J, T);
      for (const j of ways) for (let i = 0; i < 3; i++) TI[i * nv + j] = I[o + 3 * i] * T[j] + I[o + 3 * i + 1] * T[nv + j] + I[o + 3 * i + 2] * T[2 * nv + j];
      const Iw = [0, 1, 2].map((i) => I[o + 3 * i] * w[3 * k] + I[o + 3 * i + 1] * w[3 * k + 1] + I[o + 3 * i + 2] * w[3 * k + 2]),
        gyro = cross([w[3 * k], w[3 * k + 1], w[3 * k + 2]], Iw),
        t = [0, 1, 2].map((i) => gyro[i] + I[o + 3 * i] * aw[3 * k] + I[o + 3 * i + 1] * aw[3 * k + 1] + I[o + 3 * i + 2] * aw[3 * k + 2]),
        f = [mass * ac[3 * k], mass * (ac[3 * k + 1] + G), mass * ac[3 * k + 2]],
        r = [0, 1, 2].map((i) => c[3 * k + i] - com[i]),
        x = cross(r, [f[0], f[1] - mass * G, f[2]]);
      for (let i = 0; i < 3; i++) ((line[i] += (f[i] - (i === 1 ? mass * G : 0)) / this.mass), (curl[i] += x[i] + t[i]));
      for (const j of ways) {
        const [a, b, e] = [J[j], J[nv + j], J[2 * nv + j]],
          [p, q, s] = [TI[j], TI[nv + j], TI[2 * nv + j]];
        h[j] += a * f[0] + b * f[1] + e * f[2] + T[j] * t[0] + T[nv + j] * t[1] + T[2 * nv + j] * t[2];
        middle[j] += (a * mass) / this.mass;
        middle[nv + j] += (b * mass) / this.mass;
        middle[2 * nv + j] += (e * mass) / this.mass;
        whirl[j] += mass * (r[1] * e - r[2] * b) + p;
        whirl[nv + j] += mass * (r[2] * a - r[0] * e) + q;
        whirl[2 * nv + j] += mass * (r[0] * b - r[1] * a) + s;
        for (const l of ways) {
          if (l > j) break;
          M[nv * j + l] += mass * (a * J[l] + b * J[nv + l] + e * J[2 * nv + l]) + p * T[l] + q * T[nv + l] + s * T[2 * nv + l];
        }
      }
    }
    // what a joint holds by itself (`holds` in body.js), as MuJoCo has it
    for (const r of this.order) {
      const { holds } = body.parts[r.part];
      if (!holds || !r.ball) continue;
      const [w, x, y, z] = this.q.subarray(r.q, r.q + 4),
        s = Math.hypot(x, y, z),
        a = s < 1e-9 ? 2 : (2 * Math.atan2(s * Math.sign(w || 1), Math.abs(w))) / s;
      [x, y, z].forEach((v, i) => (h[r.v + i] += holds * a * v));
    }
    for (let j = 0; j < nv; j++) for (let l = 0; l < j; l++) M[nv * l + j] = M[nv * j + l];
  }
}

const TURN = new Float64Array(9);
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export function quat(q, i, out, o) {
  const [w, x, y, z] = [q[i], q[i + 1], q[i + 2], q[i + 3]];
  out[o] = 1 - 2 * (y * y + z * z);
  out[o + 1] = 2 * (x * y - z * w);
  out[o + 2] = 2 * (x * z + y * w);
  out[o + 3] = 2 * (x * y + z * w);
  out[o + 4] = 1 - 2 * (x * x + z * z);
  out[o + 5] = 2 * (y * z - x * w);
  out[o + 6] = 2 * (x * z - y * w);
  out[o + 7] = 2 * (y * z + x * w);
  out[o + 8] = 1 - 2 * (x * x + y * y);
}
/** a turn by an angle about an axis of length 1 */
export function about([x, y, z], a, out) {
  const [c, s] = [Math.cos(a), Math.sin(a)],
    k = 1 - c;
  out.set([c + k * x * x, k * x * y - s * z, k * x * z + s * y, k * x * y + s * z, c + k * y * y, k * y * z - s * x, k * x * z - s * y, k * y * z + s * x, c + k * z * z]);
}
export function chain(a, i, b, j, out, o) {
  const r = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let p = 0; p < 3; p++) for (let q = 0; q < 3; q++) r[3 * p + q] = a[i + 3 * p] * b[j + q] + a[i + 3 * p + 1] * b[j + 3 + q] + a[i + 3 * p + 2] * b[j + 6 + q];
  for (let p = 0; p < 9; p++) out[o + p] = r[p];
}
/** a turn as four numbers, w first */
export function quatOf(m, o = 0) {
  const [a, b, c, d, e, f, g, h, i] = [0, 1, 2, 3, 4, 5, 6, 7, 8].map((k) => m[o + k]),
    t = a + e + i;
  let q;
  if (t > 0) q = [t + 1, h - f, c - g, d - b];
  else if (a > e && a > i) q = [h - f, 1 + a - e - i, b + d, c + g];
  else if (e > i) q = [c - g, b + d, 1 + e - a - i, f + h];
  else q = [d - b, c + g, f + h, 1 + i - a - e];
  const l = Math.hypot(...q);
  return q.map((v) => v / l);
}
/** the turn that leads from b to a, as an axis times an angle: a = turn(out) b */
export function between(a, i, b, j) {
  const r = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let p = 0; p < 3; p++) for (let q = 0; q < 3; q++) r[3 * p + q] = a[i + 3 * p] * b[j + 3 * q] + a[i + 3 * p + 1] * b[j + 3 * q + 1] + a[i + 3 * p + 2] * b[j + 3 * q + 2];
  const u = quatOf(r),
    s = u[0] < 0 ? -1 : 1,
    l = Math.hypot(u[1], u[2], u[3]),
    k = l < 1e-9 ? 2 : (2 * Math.atan2(l, s * u[0])) / l;
  return [s * u[1] * k, s * u[2] * k, s * u[3] * k];
}
/** K x = b for a symmetric K of n rows, by Cholesky; K is overwritten, b becomes x */
export function solve(K, b, n) {
  for (let i = 0; i < n; i++) {
    const r = n * i;
    for (let j = 0; j <= i; j++) {
      const t = n * j;
      let s = K[r + j];
      for (let k = 0; k < j; k++) s -= K[r + k] * K[t + k];
      K[r + j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / K[t + j];
    }
  }
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= K[n * i + k] * b[k];
    b[i] = s / K[n * i + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let s = b[i];
    for (let k = i + 1; k < n; k++) s -= K[n * k + i] * b[k];
    b[i] = s / K[n * i + i];
  }
}
