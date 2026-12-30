// Which way to move, and which push of the floor goes with it: the acceleration of every joint and the pushes at the places that touch, so that all wishes
// are met as well as they can be together, each with its weight. The floor only pushes and never pulls, and a foot slides when it is pushed too far aside.
import { NOW, solve } from './model.js';

const EDGES = 4,
  EXACT = 3e3, // weight of a N that comes from nowhere
  STOP = 2e4, // weight of a joint that has come to its end
  FIRM = 8; // weight of a Nm that muscles do not have

export class Wishes {
  constructor(nv, touches = 24) {
    this.nv = nv;
    Object.assign(this, { exact: EXACT, firm: FIRM, stop: STOP });
    this.most = nv + EDGES * touches;
    this.H = new Float64Array(this.most * this.most);
    this.g = new Float64Array(this.most);
    this.K = new Float64Array(this.most * this.most);
    this.y = new Float64Array(this.most);
    this.line = new Float64Array(3 * nv);
    this.x = new Float64Array(this.most);
  }

  begin() {
    this.touches = [];
    const { H, g } = this;
    (H.fill(0), g.fill(0));
  }

  /** a wish: J a = want, rows x nv numbers in J. ways: the columns that are not empty, or null */
  wish(J, want, weight, rows = 3, ways = null) {
    const { H, g, nv, most } = this;
    for (let r = 0; r < rows; r++) {
      const w = Array.isArray(weight) ? weight[r] : weight;
      if (!w) continue;
      const o = r * nv;
      const all = ways || (this.every ??= Array.from({ length: nv }, (_, i) => i));
      for (const i of all) {
        const a = w * J[o + i];
        if (!a) continue;
        g[i] += a * want[r];
        for (const j of all) {
          if (j > i) break;
          H[most * i + j] += a * J[o + j];
        }
      }
    }
  }

  /** one joint: a[i] = want */
  own(i, want, weight) {
    this.H[this.most * i + i] += weight;
    this.g[i] += weight * want;
  }

  /** a place that touches: J as above, up: which way it is pushed, rub: how much it grips, most: N, cost: how unwilling one is to lean there */
  touch(J, rub = 0.6, cost = 1e-4) {
    this.touches.push({ J: Float64Array.from(J), rub, cost });
  }

  // the least of all that is asked, with pushes that are 0 or more: those that would pull are left out, and come back when they would push after all
  settle(n, first = false) {
    const { H, g, K, y, nv, most, x } = this,
      on = (this.on ??= new Uint8Array(most));
    if (first) on.fill(1, 0, n); // later ones begin with the pushes that were there at last
    const back = new Uint8Array(n);
    let good = false;
    for (let round = 0; round < 16; round++) {
      const free = [];
      for (let i = 0; i < n; i++) if (on[i]) free.push(i);
      const f = free.length;
      for (let i = 0; i < f; i++) {
        const row = most * free[i];
        for (let j = 0; j <= i; j++) K[f * i + j] = H[row + free[j]];
        K[f * i + i] += 1e-9;
        y[i] = g[free[i]];
      }
      solve(K, y, f);
      let worse = false;
      for (let i = 0; i < f; i++) if (free[i] >= nv && y[i] < -1e-6) ((on[free[i]] = 0), (worse = true));
      x.fill(0);
      free.forEach((q, i) => (x[q] = q >= nv ? Math.max(0, y[i]) : y[i]));
      if (worse) continue;
      // would any of those left out push now
      for (let i = nv; i < n; i++) {
        if (on[i] || back[i] > 1) continue;
        let s = g[i];
        for (let j = 0; j < n; j++) if (x[j]) s -= H[i > j ? most * i + j : most * j + i] * x[j];
        if (s > 1e-3) ((on[i] = 1), back[i]++, (worse = true));
      }
      if (!worse) {
        good = true;
        break;
      }
    }
    this.good = good;
  }

  /** stops: [{ of, by, least }] or most: joints at their end, and how they may still move. limits: [{ of: ways of moving, by: how much each counts, low, high }], what muscles can do there. M, h: as in Model. -> { a, torque, push }: torque for all ways (0 for the hips), push: 3 numbers for each touch */
  answer(M, h, limits = null, stops = []) {
    const { H, g, nv, most, touches, x } = this,
      m = EDGES * touches.length,
      n = nv + m,
      // what each edge of each cone does to every way of moving
      B = new Float64Array(m * nv);
    touches.forEach(({ J, rub }, t) => {
      for (let e = 0; e < EDGES; e++) {
        const [u, w] = [[rub, 0], [-rub, 0], [0, rub], [0, -rub]][e],
          o = (EDGES * t + e) * nv;
        for (let i = 0; i < nv; i++) B[o + i] = u * J[i] + J[nv + i] + w * J[2 * nv + i];
      }
    });
    // the six ways of the hips have no muscles: weight, movement and the pushes have to agree there
    for (let r = 0; r < NOW; r++) {
      const w = this.exact * (r < 3 ? 1 : 12);
      for (let i = 0; i < n; i++) {
        const a = i < nv ? M[nv * r + i] : -B[(i - nv) * nv + r];
        if (!a) continue;
        g[i] -= w * a * h[r];
        for (let j = 0; j <= i; j++) H[most * i + j] += w * a * (j < nv ? M[nv * r + j] : -B[(j - nv) * nv + r]);
      }
    }
    for (let e = 0; e < m; e++) H[(nv + e) * most + nv + e] += touches[(e / EDGES) | 0].cost;
    this.settle(n, true);
    const torque = new Float64Array(nv),
      push = new Float64Array(3 * touches.length),
      ask = () => {
        for (let i = NOW; i < nv; i++) {
          let s = h[i];
          for (let j = 0; j < nv; j++) s += M[nv * i + j] * x[j];
          for (let e = 0; e < m; e++) if (x[nv + e]) s -= B[e * nv + i] * x[nv + e];
          torque[i] = s;
        }
      };
    ask();
    // a joint that is at its end goes no further, and pushes back: without that a plan with a straight knee comes out quite differently
    for (let round = 0; round < 2; round++) {
      const more = stops.filter((s) => {
        if (s.on) return false;
        const goes = s.of.reduce((a, i, k) => a + s.by[k] * x[i], 0);
        return s.least !== undefined ? goes < s.least - 1 : goes > s.most + 1;
      });
      if (!more.length) break;
      for (const s of more) {
        s.on = true;
        s.of.forEach((i, k) => {
          g[i] += this.stop * s.by[k] * (s.least ?? s.most);
          s.of.forEach((j, l) => j <= i && (H[most * i + j] += this.stop * s.by[k] * s.by[l]));
        });
      }
      this.settle(n);
      ask();
    }
    // these joints together give so much and no more
    const hold = (of, by, to) => {
      const row = (this.row ??= new Float64Array(this.most));
      row.fill(0);
      let rest = to;
      of.forEach((j, k) => {
        rest -= by[k] * h[j];
        for (let i = 0; i < nv; i++) row[i] += by[k] * M[nv * j + i];
        for (let e = 0; e < m; e++) row[nv + e] -= by[k] * B[e * nv + j];
      });
      for (let i = 0; i < n; i++) {
        if (!row[i]) continue;
        g[i] += this.firm * row[i] * rest;
        for (let j = 0; j <= i; j++) H[most * i + j] += this.firm * row[i] * row[j];
      }
    };
    // more than the muscles have cannot be asked: then the other wishes have to make do with what there is
    const held = new Set();
    for (let round = 0; round < 3 && limits; round++) {
      let more = false;
      limits.forEach(({ of, by, low, high }, l) => {
        if (held.has(l)) return;
        let t = 0;
        of.forEach((j, k) => (t += by[k] * torque[j]));
        const to = t > high + 1 ? high : t < low - 1 ? low : null;
        if (to === null) return;
        (held.add(l), (more = true));
        hold(of, by, to);
      });
      if (!more) break;
      this.settle(n);
      ask();
    }
    // nor all of it at once, as one muscle does several things
    for (let round = 0; round < (globalThis.X?.cuts ?? 2) && limits?.bounds; round++) {
      const found = limits.bounds(torque);
      if (!found.length) break;
      found.forEach(({ of, by, high }) => hold(of, by, high));
      this.settle(n);
      ask();
    }
    // too many ends and limits at once can leave no answer at all: then what comes out is wild, and what was asked a moment ago is better
    const wild = Math.max(...torque.map(Math.abs)) > (globalThis.X?.wild ?? 250);
    if (wild) this.wilds = (this.wilds || 0) + 1;
    if (wild && this.last && (this.again = (this.again || 0) + 1) < 4) torque.set(this.last);
    else ((this.again = 0), (this.last = torque.slice()));
    touches.forEach(({ rub }, t) => {
      const [a, b, c, d] = [0, 1, 2, 3].map((e) => x[nv + EDGES * t + e]);
      push.set([rub * (a - b), a + b + c + d, rub * (c - d)], 3 * t);
    });
    return { a: x.slice(0, nv), torque, push };
  }
}
