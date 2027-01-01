// Muscles for a web page: from how the bones move to how far the skin above every muscle rises. The same as dynamics.py and muscles.py, step by step,
// for one character from its prepared file; there the reasons and the sources are.
//
//   const muscles = new Muscles(d);                 // d: the file as `read` of tissue.js gives it
//   muscles.step(bones, dt, { effort, rests, helps, active }); muscles.lift    // metres for every closed point, along its normal
//   muscles.names; muscles.active                   // how tense each is, 0..1
const G = 9.81;
const TONE = 0.015;
const AGAINST = 0.09;
const GIVE = 0.049;
const RISE = 0.015; // seconds
const FALL = 0.05;
const SOFTLY = 0.02;
const EASES = 0.1; // as in muscles.py
const SOON = 0.22;
const SLACK = 0.03;
const SETTLES = 0.4;
const RISES = 0.15;
const LASTS = 0.35;
const LEAP = 1.2; // metres in one moment: that is a cut, as in tissue.js
const SMOOTH = 0.02; // seconds over which jitter of the movement is smoothed
const FLAT = 0.0005; // metres; below that a tanh is a straight line, to a thousandth
const LOOSE = 4e-4; // what ligaments take
// behind a bent hip the big muscles keep so much of a lever, in metres, and so much of their strength: BEHIND and LONG in muscles.py
const BEHIND = {
  'gluteus maximus upper': 0.03,
  'gluteus maximus lower': 0.04,
  'biceps femoris long': 0.055,
  semitendinosus: 0.055,
  semimembranosus: 0.055,
  'adductor magnus': 0.05,
};
const LONG = 0.6;
const SOLES = 12; // the first of the places that carry on the floor; knees and hands come after them

const ramp = (x, a, b) => {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
};
const NOTHING = {};

export class Muscles {
  constructor(d) {
    this.d = d;
    const { about } = d;
    this.names = about.muscles;
    this.parts = about.parts;
    const n = (this.n = this.names.length);
    const p = (this.p = this.parts.length);
    const w = (this.w = d.way_joint.length);
    const h = (this.h = d.hold_of.length);
    this.index = Object.fromEntries(this.parts.map((k, i) => [k, i]));
    const zeros = (sizes) => Object.entries(sizes).forEach(([k, size]) => (this[k] = new Float64Array(size)));
    zeros({ R: 9 * p, at: 3 * p, x: 3 * p, R1: 9 * p, at1: 3 * p, x1: 3 * p, v: 3 * p, L: 3 * p, a: 3 * p, dL: 3 * p, on: p, low: p });
    zeros({ F: 3 * p, M: 3 * p, torque: 3 * p, push: d.sole_of.length, feet: 3 * d.sole_of.length, side: 2 });
    zeros({ P: 3 * h, f: 3 * h, line: n, rounder: n, axis: 3 * w, need: w, size: w, good: n, least: n, wants: n, amount: n, q: n, fits: w, load: w });
    zeros({ K: w * w, guess: w, along: n, left: w, move: w, s: n });
    this.active = new Float64Array(n).fill(TONE);
    this.length = Float64Array.from(d.usual);
    this.pull = new Float64Array(n);
    this.taut = new Float64Array(n); // how hard each pulls beyond relaxed standing, a little later: for the flesh above it
    this.lift = new Float32Array(d.thick_many.length);
    this.shown = d.tense_at ? new Float32Array(d.tense_at.length) : null; // for the points of `tense_at`, 0 to 1: how much of the relief shows
    // the holds of every muscle, and which ways of turning each hold has a part in
    this.start = new Uint32Array(n + 1);
    for (const m of d.hold_of) this.start[m + 1]++;
    for (let m = 0; m < n; m++) this.start[m + 1] += this.start[m];
    const under = (joint, part) => {
      for (let k = part; k !== 255; k = d.part_up[k]) if (k === joint) return true;
      return false;
    };
    const [rows, from, holds, ends] = [[], [0], [], [0]]; // muscle -> its ways -> the holds that count there
    for (let m = 0; m < n; m++) {
      for (let i = 0; i < w; i++) {
        const joint = d.way_joint[i] + 1;
        const all = [];
        for (let k = this.start[m]; k < this.start[m + 1]; k++) if (under(joint, d.hold_a[k])) all.push(k);
        if (!all.length || all.length === this.start[m + 1] - this.start[m]) continue; // what a whole muscle has in common does not turn the joint
        rows.push(i);
        holds.push(...all);
        ends.push(holds.length);
      }
      from.push(rows.length);
    }
    this.rows = Uint8Array.from(rows);
    this.from = Uint32Array.from(from);
    this.holds = Uint16Array.from(holds);
    this.ends = Uint32Array.from(ends);
    this.lever = new Float64Array(rows.length);
    this.A = new Float64Array(rows.length);
    this.behind = new Float64Array(rows.length).fill(-Infinity);
    this.keeps = new Float64Array(n);
    this.names.forEach((name, m) => {
      const least = BEHIND[name.slice(0, -2)];
      if (!least) return;
      this.keeps[m] = LONG;
      for (let k = from[m]; k < from[m + 1]; k++)
        if (this.parts[d.way_joint[rows[k]] + 1] === `thigh${name.slice(-2)}` && d.way_axis[3 * rows[k]] > 0.9) this.behind[k] = least;
    });
    this.rests = 0;
    this.clear();
  }

  // after a cut: forget how it moved before
  clear() {
    this.past = false;
    this.begins = true;
    this.rests = this.lasts = 0;
    this.guess.fill(0);
  }

  // One moment. bones: 12 numbers for each bone of the file. effort: { role: 0..1 }, how hard an engine says the joints work; rests: names of the parts
  // that lie on something, [] for none, or nothing if it is to be found out; helps: { muscle: 0..1 }, as those that help in heavy breathing
  step(bones, dt, { effort = null, rests = null, helps = null, active = null } = NOTHING) {
    this.pose(bones);
    if (active) {
      // somebody knows already how tense each muscle is, as push/force.js, where the muscles do the work: nothing has to be guessed from the movement
      this.ways();
      this.levers();
      (this.wants.set(active), this.active.set(active));
      this.past = false;
      this.tense(dt);
      this.skin();
      return this.lift;
    }
    this.dynamics(dt, rests);
    this.ways();
    this.levers();
    this.share(effort, helps);
    this.tense(dt);
    this.skin();
    return this.lift;
  }

  pose(bones) {
    const { d, p, R, at } = this;
    const { part_bone, part_made: made, part_joint: joint } = d;
    for (let k = 0; k < p; k++) {
      const b = 12 * part_bone[k];
      for (let i = 0; i < 3; i++) {
        const [u, v, w] = [bones[b + 4 * i], bones[b + 4 * i + 1], bones[b + 4 * i + 2]];
        for (let j = 0; j < 3; j++) R[9 * k + 3 * i + j] = u * made[9 * k + 3 * j] + v * made[9 * k + 3 * j + 1] + w * made[9 * k + 3 * j + 2];
        at[3 * k + i] = u * joint[3 * k] + v * joint[3 * k + 1] + w * joint[3 * k + 2] + bones[b + 4 * i + 3];
      }
    }
  }

  // ---- how hard every joint has to turn ----
  dynamics(dt, rests) {
    const { d, p, R, at, x, R1, at1, x1, v, L, a, dL } = this;
    const { part_middle: middle, part_inertia: inertia } = d;
    turned(R, middle, p, x);
    let far = 0;
    for (let i = 0; i < 3 * p; i++) {
      x[i] += at[i];
      far = Math.max(far, Math.abs(at[i] - at1[i]));
    }
    if (this.past && far > LEAP) this.clear();
    if (!this.past) {
      (R1.set(R), at1.set(at), x1.set(x));
      for (const k of [v, L, a, dL]) k.fill(0);
      this.past = true;
    }
    const s = 1 - Math.exp(-dt / SMOOTH);
    const [w, l] = [new Float64Array(3), new Float64Array(3)];
    for (let k = 0; k < p; k++) {
      spin(R, R1, 9 * k, w);
      // the turning goes with the axes of the part, where its inertia is known
      for (let i = 0; i < 3; i++) l[i] = (R1[9 * k + i] * w[0] + R1[9 * k + 3 + i] * w[1] + R1[9 * k + 6 + i] * w[2]) / dt;
      for (let i = 0; i < 3; i++) w[i] = inertia[9 * k + 3 * i] * l[0] + inertia[9 * k + 3 * i + 1] * l[1] + inertia[9 * k + 3 * i + 2] * l[2];
      for (let i = 0; i < 3; i++) {
        const o = 3 * k + i;
        const now = R1[9 * k + 3 * i] * w[0] + R1[9 * k + 3 * i + 1] * w[1] + R1[9 * k + 3 * i + 2] * w[2];
        const fast = (x[o] - x1[o]) / dt;
        a[o] += s * ((fast - v[o]) / dt - a[o]);
        dL[o] += s * ((now - L[o]) / dt - dL[o]);
        v[o] = fast;
        L[o] = now;
      }
    }
    this.torques(dt, rests); // of the moment before: speed needs a before and an after
    (R1.set(R), at1.set(at), x1.set(x));
  }

  torques(dt, rests) {
    const { d, p, R1: R, at1: at, x1: x, a, dL, F, M, torque, push, feet, side, on } = this;
    const { part_mass: mass, part_up: up, part_aside: aside, sole_of } = d;
    let weight = 0;
    const need = [0, 0, 0];
    for (let k = 0; k < p; k++) {
      const [i, j, l] = [3 * k, 3 * k + 1, 3 * k + 2];
      F[i] = mass[k] * a[i];
      F[j] = mass[k] * (a[j] + G);
      F[l] = mass[k] * a[l];
      M[i] = x[j] * F[l] - x[l] * F[j] + dL[i];
      M[j] = x[l] * F[i] - x[i] * F[l] + dL[j];
      M[l] = x[i] * F[j] - x[j] * F[i] + dL[l];
      for (let q = 0; q < 3; q++) need[q] += F[i + q];
      weight += mass[k] * G;
    }
    const all = this.ground(need);
    // how far the weight lies beside all that the feet can carry
    const spare = need.map((v, q) => v - [side[0], all, side[1]][q]);
    let [tx, tz] = [x[2] * spare[1] - x[1] * spare[2], x[1] * spare[0] - x[0] * spare[1]];
    for (let k = 0; k < p; k++) ((tx += M[3 * k]), (tz += M[3 * k + 2]));
    for (let k = 0; k < sole_of.length; k++) {
      if (!push[k]) continue;
      tx -= feet[3 * k + 1] * ((push[k] * side[1]) / all) - feet[3 * k + 2] * push[k];
      tz -= feet[3 * k] * push[k] - feet[3 * k + 1] * ((push[k] * side[0]) / all);
    }
    let near = Infinity; // how high the lowest sole is
    for (let k = 0; k < sole_of.length; k++) near = Math.min(near, feet[3 * k + 1]);
    // a foot on its toes hovers a little, because it is stiff here: then only weight that lies beside the feet tells of a chair
    this.settle((spare[1] / weight) * ramp(near, 0.06, 0.12), Math.hypot(tx, tz) / weight, dt, rests);
    const stands = 1 - this.rests; // whoever sits has the feet on the floor, but does not stand on them
    for (let k = 0; k < sole_of.length; k++) {
      if (!push[k]) continue;
      const [px, py, pz] = [feet[3 * k], feet[3 * k + 1], feet[3 * k + 2]];
      const [fx, fy, fz] = [(stands * push[k] * side[0]) / all, stands * push[k], (stands * push[k] * side[1]) / all];
      const i = 3 * sole_of[k];
      F[i] -= fx;
      F[i + 1] -= fy;
      F[i + 2] -= fz;
      M[i] -= py * fz - pz * fy;
      M[i + 1] -= pz * fx - px * fz;
      M[i + 2] -= px * fy - py * fx;
    }
    // from the ends of the body to the hips; what lies on something hands over its own load and what hangs on it
    turned(R, aside, p, torque);
    for (let k = p - 1; k >= 0; k--) {
      const keeps = 1 - this.rests * on[k];
      const i = 3 * k;
      for (let q = i; q < i + 3; q++) ((F[q] *= keeps), (M[q] *= keeps));
      const [cx, cy, cz] = [at[i] + torque[i], at[i + 1] + torque[i + 1], at[i + 2] + torque[i + 2]];
      torque[i] = M[i] - (cy * F[i + 2] - cz * F[i + 1]);
      torque[i + 1] = M[i + 1] - (cz * F[i] - cx * F[i + 2]);
      torque[i + 2] = M[i + 2] - (cx * F[i + 1] - cy * F[i]);
      if (up[k] !== 255) for (let q = 0; q < 3; q++) ((F[3 * up[k] + q] += F[i + q]), (M[3 * up[k] + q] += M[i + q]));
    }
    this.braced(aside);
  }

  // who stands on two feet presses them apart, or together, just as much as spares hips and knees
  braced(aside) {
    const { d, R1: R, at1: at, torque, push, feet, index } = this;
    const on = ['foot_l', 'foot_r'].map((k) => index[k]);
    const load = [0, 0];
    const p = [new Float64Array(3), new Float64Array(3)];
    for (let k = 0; k < push.length; k++) {
      const s = on.indexOf(d.sole_of[k]);
      if (s < 0) continue;
      load[s] += push[k];
      for (let q = 0; q < 3; q++) p[s][q] += push[k] * feet[3 * k + q];
    }
    const least = Math.min(...load);
    if (least < 1) return;
    for (const s of [0, 1]) for (let q = 0; q < 3; q++) p[s][q] /= load[s];
    let [ex, ez] = [p[1][0] - p[0][0], p[1][2] - p[0][2]];
    const wide = Math.hypot(ex, ez);
    if (wide < 0.03) return;
    ((ex /= wide), (ez /= wide));
    const more = [];
    let [with_, all] = [0, 0];
    for (const s of [0, 1])
      for (const j of ['thigh', 'shin', 'foot']) {
        const k = index[`${j}_${'lr'[s]}`];
        const [x, y, z] = [0, 1, 2].map((q) => p[s][q] - at[3 * k + q] - R[9 * k + 3 * q] * aside[3 * k] - R[9 * k + 3 * q + 1] * aside[3 * k + 1] - R[9 * k + 3 * q + 2] * aside[3 * k + 2]);
        const [wx, wz] = s ? [-ex, -ez] : [ex, ez];
        const t = [-y * wz, -(z * wx - x * wz), y * wx];
        t.forEach((v, q) => ((with_ += v * torque[3 * k + q]), (all += v * v)));
        more.push([k, t]);
      }
    const much = Math.min(Math.max(-with_ / all, -0.5 * least), 0.5 * least);
    for (const [k, t] of more) t.forEach((v, q) => (torque[3 * k + q] += much * v));
  }

  // which push of the floor under the soles explains the movement best; -> all of it, upwards
  ground(need) {
    const { d, R1: R, at1: at, x1: x, F, M, push, feet, side } = this;
    const { soles, sole_of } = d;
    const many = sole_of.length;
    const on = new Float64Array(many);
    let most = 0;
    push.fill(0);
    side.fill(0);
    for (let k = 0; k < many; k++) {
      const b = sole_of[k];
      for (let i = 0; i < 3; i++) {
        feet[3 * k + i] =
          at[3 * b + i] + R[9 * b + 3 * i] * soles[3 * k] + R[9 * b + 3 * i + 1] * soles[3 * k + 1] + R[9 * b + 3 * i + 2] * soles[3 * k + 2];
      }
      on[k] = 1 - ramp(feet[3 * k + 1], 0.008, 0.035);
      most = Math.max(most, on[k]);
    }
    if (most < 0.02 || need[1] <= 0) return 0;
    let [ox, oz] = [0, 0]; // the middle of the soles
    for (let k = 0; k < SOLES; k++) ((ox += feet[3 * k] / SOLES), (oz += feet[3 * k + 2] / SOLES));
    // moments about that place, from those about the middle of the room
    let [mx, mz] = [0, 0];
    for (let k = 0; k < M.length; k += 3) {
      mx += M[k] + oz * F[k + 1];
      mz += M[k + 2] - ox * F[k + 1];
    }
    const b = [1, (6 * mz) / need[1], (-6 * mx) / need[1]];
    const row = (k) => [1 / need[1], (6 * (feet[3 * k] - ox)) / need[1], (6 * (feet[3 * k + 2] - oz)) / need[1]];
    let free = [];
    for (let k = 0; k < many; k++) if (on[k] > 0.02) free.push(k);
    for (let round = 0; round < 8; round++) {
      push.fill(0);
      const n = free.length;
      if (!n) return 0;
      const rows = free.map(row);
      const K = new Float64Array(n * n);
      const y = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        for (let j = 0; j <= i; j++) K[n * i + j] = rows[i][0] * rows[j][0] + rows[i][1] * rows[j][1] + rows[i][2] * rows[j][2];
        K[n * i + i] += 0.02 / Math.max(on[free[i]], 1e-3) ** 2 / need[1] ** 2;
        y[i] = rows[i][0] * b[0] + rows[i][1] * b[1] + rows[i][2] * b[2];
      }
      solve(K, y, n);
      free.forEach((k, i) => (push[k] = y[i]));
      if (y.every((q) => q >= -1e-6)) break;
      free = free.filter((_, i) => y[i] > 0);
    }
    let all = 0;
    for (let k = 0; k < many; k++) all += push[k] = Math.max(push[k], 0);
    const part = Math.min(1, all / need[1]);
    const [sx, sz] = [need[0] * part, need[2] * part];
    const rub = Math.min(1, (0.9 * all) / Math.max(Math.hypot(sx, sz), 1e-9));
    ((side[0] = sx * rub), (side[1] = sz * rub));
    return all;
  }

  // does it sit or lie, and on which of its parts
  settle(left, beside, dt, given) {
    const { d, p, R1: R, at1: at, low, on, v, parts } = this;
    if (given) {
      this.rests = given.length ? 1 : 0;
      parts.forEach((k, i) => (on[i] = given.includes(k) ? 1 : 0));
      return;
    }
    const { part_round: round } = d;
    const many = round.length / 3 / p;
    for (let k = 0; k < p; k++) {
      low[k] = Infinity;
      for (let i = 3 * many * k; i < 3 * many * (k + 1); i += 3)
        low[k] = Math.min(low[k], R[9 * k + 3] * round[i] + R[9 * k + 4] * round[i + 1] + R[9 * k + 5] * round[i + 2]);
      low[k] += at[3 * k + 1];
    }
    const floor = 1 - ramp(low[0], 0.03, 0.06);
    const goal = Math.max(floor, ramp(left, 0.15, 0.4), ramp(beside, 0.15, 0.3)) * (1 - ramp(Math.hypot(v[0], v[1], v[2]), 0.3, 0.8));
    this.lasts = goal > 0.5 ? this.lasts + dt : 0;
    if (goal < this.rests) {
      this.rests += (goal - this.rests) * (1 - Math.exp(-dt / RISES));
      if (this.rests <= 0.01) this.rests = 0;
    } else if (this.lasts > LASTS) this.rests += (goal - this.rests) * (1 - Math.exp(-dt / SETTLES));
    if (!this.rests) return;
    const goes = 1 - Math.exp(-dt / RISES);
    this.lying(floor > 0.5 ? 0 : low[0]).forEach((o, k) => (on[k] += (o - on[k]) * goes));
  }

  lying(level) {
    const { R1: R, low, index: at, p } = this;
    const flat = ramp(1 - R[4], 0.4, 0.7);
    const close = (k, a, b) => 1 - ramp(Math.abs(low[k] - level), a, b);
    const on = new Float64Array(p);
    on[0] = 1;
    for (const k of ['spine', 'chest', 'neck', 'head'].map((q) => at[q]))
      on[k] = Math.max(close(k, 0.06 + 0.09 * flat, 0.18 + 0.12 * flat), ramp(R[9 * k + 5], 0.12, 0.3));
    for (const q of 'lr') {
      for (const k of ['upper_arm', 'forearm', 'hand'].map((r) => at[`${r}_${q}`])) on[k] = close(k, 0.03 + 0.07 * flat, 0.08 + 0.14 * flat);
      const [thigh, shin, foot] = ['thigh', 'shin', 'foot'].map((r) => at[`${r}_${q}`]);
      const wide = [0.08 + 0.07 * flat, 0.16 + 0.09 * flat];
      const leg = Math.max(1 - ramp(low[foot], 0.02, 0.06), close(foot, ...wide), close(shin, ...wide));
      on[shin] = on[foot] = leg;
      on[thigh] = Math.max(leg, close(thigh, 0.1, 0.22));
    }
    return on;
  }

  // ---- where the muscles are ----
  ways() {
    const { d, n, h, R, at, P, f, line, start } = this;
    const { hold_a, hold_b, hold_o: o, hold_over: over } = d; // over: 0 no joint lies between, 1 a joint like a wheel, 2 one with a sheath
    const own = (this.own ??= new Float64Array(3 * h));
    for (let i = 0; i < h; i++) {
      const [a, b] = [9 * hold_a[i], 9 * hold_b[i]];
      for (let k = 0; k < 3; k++) {
        let sum = 0;
        for (let q = 0; q < 3; q++) sum += 0.5 * (R[a + 3 * k + q] + R[b + 3 * k + q]) * o[3 * i + q];
        own[3 * i + k] = sum;
        P[3 * i + k] = at[3 * hold_b[i] + k] + sum;
      }
    }
    line.fill(0);
    // all from where the holds were before any was moved, as in Python
    const was = (this.was ??= new Float64Array(3 * h));
    was.set(P);
    for (let i = 0; i < h; i++) {
      if (!over[i]) continue;
      const [e, j] = [3 * i, 3 * hold_b[i]];
      const r = Math.hypot(o[e], o[e + 1], o[e + 2]);
      const now = Math.max(Math.hypot(own[e], own[e + 1], own[e + 2]), 1e-9);
      const bent = Math.min(now / r, 1);
      const half = Math.max(bent, 0.42);
      const [wx, wy, wz] = [own[e] / now, own[e + 1] / now, own[e + 2] / now];
      const [ax, ay, az] = [was[e - 3] - at[j], was[e - 2] - at[j + 1], was[e - 1] - at[j + 2]];
      const [dx, dy, dz] = [was[e + 3] - was[e - 3], was[e + 4] - was[e - 2], was[e + 5] - was[e - 1]];
      const aw = ax * wx + ay * wy + az * wz;
      const dw = dx * wx + dy * wy + dz * wz;
      const [a1, a2, a3] = [ax - wx * aw, ay - wy * aw, az - wz * aw];
      const [d1, d2, d3] = [dx - wx * dw, dy - wy * dw, dz - wz * dw];
      const where = -(a1 * d1 + a2 * d2 + a3 * d3) / Math.max(d1 * d1 + d2 * d2 + d3 * d3, 1e-9);
      const t = Math.min(Math.max(where, 0), 1);
      const short = aw + t * dw;
      const inside = short > r;
      const sheath = over[i] === 2;
      const wheel = inside ? (sheath ? Math.min(short, 1.3 * r) : r) : r / half;
      let free = 0;
      if (!sheath) {
        const low = Math.min(aw, aw + dw);
        const aside = Math.max(ramp(where, 0.8, 1), 1 - ramp(where, 0, 0.2)) * ramp(low, 0.2 * r, 0.8 * r) * ramp(-bent, -0.85, -0.6);
        free = Math.max(ramp(short, r, 1.3 * r), aside);
      }
      const u = Math.min(Math.max(t, 0.03), 0.97);
      const put = (k, w, a, q) => (P[e + k] = at[j + k] + wheel * w + free * (a + u * q - wheel * w));
      (put(0, wx, ax, dx), put(1, wy, ay, dy), put(2, wz, az, dz));
      if (!inside) line[d.hold_of[i]] -= 2 * r * (Math.sqrt(1 - half * half) / half - Math.acos(half));
    }
    f.fill(0);
    for (let m = 0; m < n; m++)
      for (let e = 3 * start[m]; e < 3 * (start[m + 1] - 1); e += 3) {
        const [x, y, z] = [P[e + 3] - P[e], P[e + 4] - P[e + 1], P[e + 5] - P[e + 2]];
        const long = Math.sqrt(x * x + y * y + z * z);
        const l = 1 / Math.max(long, 1e-9);
        line[m] += long;
        ((f[e] += x * l), (f[e + 1] += y * l), (f[e + 2] += z * l));
        ((f[e + 3] -= x * l), (f[e + 4] -= y * l), (f[e + 5] -= z * l));
      }
  }

  // how much every way of turning gets from a newton in every muscle, and how much it needs
  levers() {
    const { d, n, w, R, at, P, f, torque, axis, need, lever, rows, from, holds, ends } = this;
    const { part_aside: aside, way_joint, way_bone, way_axis } = d;
    const c = new Float64Array(3 * w); // axis x centre of the joint
    for (let i = 0; i < w; i++) {
      const [b, j] = [9 * way_bone[i], way_joint[i] + 1];
      for (let k = 0; k < 3; k++)
        axis[3 * i + k] = R[b + 3 * k] * way_axis[3 * i] + R[b + 3 * k + 1] * way_axis[3 * i + 1] + R[b + 3 * k + 2] * way_axis[3 * i + 2];
      const at_ = [0, 1, 2].map((k) => at[3 * j + k] + R[9 * j + 3 * k] * aside[3 * j] + R[9 * j + 3 * k + 1] * aside[3 * j + 1] + R[9 * j + 3 * k + 2] * aside[3 * j + 2]); // prettier-ignore
      const [x, y, z] = axis.subarray(3 * i, 3 * i + 3);
      ((c[3 * i] = y * at_[2] - z * at_[1]), (c[3 * i + 1] = z * at_[0] - x * at_[2]), (c[3 * i + 2] = x * at_[1] - y * at_[0]));
      need[i] = x * torque[3 * j] + y * torque[3 * j + 1] + z * torque[3 * j + 2];
    }
    for (let m = 0; m < n; m++)
      for (let k = from[m]; k < from[m + 1]; k++) {
        const i = 3 * rows[k];
        const [x, y, z, cx, cy, cz] = [axis[i], axis[i + 1], axis[i + 2], c[i], c[i + 1], c[i + 2]];
        let sum = 0;
        for (let q = ends[k]; q < ends[k + 1]; q++) {
          const e = 3 * holds[q];
          const [px, py, pz, fx, fy, fz] = [P[e], P[e + 1], P[e + 2], f[e], f[e + 1], f[e + 2]];
          sum += x * (py * fz - pz * fy) + y * (pz * fx - px * fz) + z * (px * fy - py * fx) - cx * fx - cy * fy - cz * fz;
        }
        lever[k] = Math.max(sum, this.behind[k]);
      }
  }

  // how much of its strength a muscle has left at the length it has now
  atLength(m) {
    const { d, line } = this,
      long = (line[m] - d.line[m]) / Math.max(d.meat_stand[m], d.fibre[m]);
    return Math.max(Math.exp(-((long / 0.55) ** 2)) * Math.cos(d.slant[m]), this.keeps[m]);
  }

  // ---- which muscles do it with the least effort ----
  share(effort, helps) {
    const { d, n, w, need, size, lever, A, good, rows, from, least, load, fits, q } = this;
    size.fill(0);
    for (let m = 0; m < n; m++) {
      good[m] = this.atLength(m);
      for (let k = from[m]; k < from[m + 1]; k++) size[rows[k]] += 0.3 * Math.abs((A[k] = lever[k] * d.strong[m] * good[m]));
    }
    let hard = 0;
    for (let i = 0; i < w; i++) {
      size[i] = Math.max(size[i], 1);
      load[i] = Math.min(Math.max(need[i] / size[i], -1), 1);
      hard = Math.max(hard, Math.abs(load[i]));
    }
    // those across hold a little against it
    let most = 1e-9;
    for (let m = 0; m < n; m++) {
      let sum = 0;
      for (let k = from[m]; k < from[m + 1]; k++) sum -= (A[k] / size[rows[k]]) * load[rows[k]];
      most = Math.max(most, (q[m] = Math.max(sum, 0)));
    }
    fits.fill(0);
    for (let m = 0; m < n; m++) {
      q[m] = Math.min(((AGAINST * q[m]) / most) * Math.min(1, 2 * hard), 0.2);
      for (let k = from[m]; k < from[m + 1]; k++) fits[rows[k]] += Math.abs(A[k]) * q[m];
    }
    for (let i = 0; i < w; i++) fits[i] = Math.min(1, (0.15 * Math.abs(need[i]) + 0.2) / Math.max(fits[i], 1e-9));
    for (let m = 0; m < n; m++) {
      let part = 1;
      for (let k = from[m]; k < from[m + 1]; k++) if (Math.abs(A[k]) > 0.02 * size[rows[k]]) part = Math.min(part, fits[rows[k]]);
      least[m] = TONE + q[m] * part;
    }
    if (helps) for (const [k, v] of Object.entries(helps)) for (const s of 'lr') this.firmer(`${k}_${s}`, v);
    if (effort) this.asked(effort);
    for (let m = 0; m < n; m++) least[m] = Math.min(least[m], 0.9);
    // as parts of what the joints can do; in somebody who rests, ligaments hold against the tone
    const goal = load;
    for (let i = 0; i < w; i++) goal[i] = need[i] / size[i];
    for (let m = 0; m < n; m++)
      for (let k = from[m]; k < from[m + 1]; k++) {
        A[k] /= size[rows[k]];
        goal[rows[k]] += this.rests * TONE * A[k];
      }
    this.newton(goal);
  }

  firmer(name, v) {
    const m = this.names.indexOf(name);
    if (m < 0) throw new Error(`no muscle ${name}`);
    this.least[m] = Math.max(this.least[m], v);
  }

  asked(effort) {
    const { d, n, parts, on, A, size, rows, from, least } = this;
    for (const [part, v] of Object.entries(effort)) {
      const j = parts.indexOf(part);
      if (j < 1) continue;
      const much = Math.min(v * (1 - this.rests * (/^(thigh|shin|foot)/.test(part) ? 1 : on[j])), 1); // an engine does not know the chair
      if (!(much > 0.02)) continue;
      for (let m = 0; m < n; m++) {
        let share = 0;
        for (let k = from[m]; k < from[m + 1]; k++) if (d.way_joint[rows[k]] === j - 1) share = Math.max(share, Math.abs(A[k]) / size[rows[k]]);
        if (share > 0.02) least[m] = Math.max(least[m], 0.45 * much * ramp(share, 0.02, 0.15));
      }
    }
  }

  // the smallest sum of squares that turns the joints as needed: Newton's method on the pulls of the joints, as `share` in muscles.py
  newton(goal) {
    const { n, w, A, rows, from, least, wants, K, guess, along, left, move, s, loose = LOOSE } = this;
    const look = (x) => {
      for (let i = 0; i < w; i++) left[i] = loose * x[i] - goal[i];
      for (let m = 0; m < n; m++) {
        let sum = 0;
        for (let k = from[m]; k < from[m + 1]; k++) sum += A[k] * x[rows[k]];
        const a = Math.min(Math.max(sum, least[m]), 1);
        ((s[m] = sum), (wants[m] = a));
        for (let k = from[m]; k < from[m + 1]; k++) left[rows[k]] += A[k] * a;
      }
    };
    look(guess);
    for (let round = 0; round < (this.rounds ?? 30); round++) {
      let off = 0;
      for (let i = 0; i < w; i++) off += left[i] * left[i];
      if (off < 1e-9) break;
      K.fill(0);
      for (let i = 0; i < w; i++) K[w * i + i] = loose;
      for (let m = 0; m < n; m++) {
        const slope = wants[m] > least[m] && wants[m] < 1 ? 1 : 1e-4;
        for (let k = from[m]; k < from[m + 1]; k++) for (let l = from[m]; l <= k; l++) K[w * rows[k] + rows[l]] += slope * A[k] * A[l]; // rows rise
      }
      move.set(left);
      solve(K, move, w);
      // as far along as it gets better: on this way the slope only ever rises
      const slope = (t) => {
        let sum = 0;
        for (let i = 0; i < w; i++) sum -= (loose * (guess[i] - t * move[i]) - goal[i]) * move[i];
        for (let m = 0; m < n; m++) sum -= along[m] * Math.min(Math.max(s[m] - t * along[m], least[m]), 1);
        return sum;
      };
      for (let m = 0; m < n; m++) {
        let sum = 0;
        for (let k = from[m]; k < from[m + 1]; k++) sum += A[k] * move[rows[k]];
        along[m] = sum;
      }
      const first = slope(0);
      if (!(first < 0)) break;
      let [a, b] = [0, 1];
      while (b < 1e3 && slope(b) < 0) ((a = b), (b *= 4));
      for (let t = 0; t < 14 && b - a > 1e-3 * b; t++) {
        const c = (a + b) / 2;
        if (slope(c) < 0) a = c;
        else b = c;
      }
      const far = b === 1 && Math.abs(slope(1)) < 1e-3 * -first ? 1 : (a + b) / 2;
      for (let i = 0; i < w; i++) guess[i] -= far * move[i];
      look(guess);
    }
  }

  // ---- thickness and skin ----
  tense(dt) {
    const { d, n, wants, active, pull, good, line, length, taut } = this;
    const [up, down, along] = this.begins ? [1, 1, 1] : [RISE, FALL, EASES].map((t) => 1 - Math.exp(-dt / t)); // at a cut they are as tense already as they have to be
    this.begins = false;
    for (let m = 0; m < n; m++) {
      active[m] += (wants[m] > active[m] ? up : down) * (wants[m] - active[m]);
      pull[m] = active[m] * good[m]; // against the most this muscle can pull
      taut[m] += along * (Math.max(pull[m] - d.calm[m] - SLACK, 0) - taut[m]);
      const cord = Math.max(d.line[m] - d.meat_long[m], 0);
      const long = (line[m] - d.line[m] - GIVE * cord * Math.sqrt(Math.min(Math.max(pull[m], 0), 1))) / d.meat_stand[m];
      length[m] = d.meat_stand[m] * (1 + 0.5 * Math.tanh(long / 0.5));
    }
  }

  skin() {
    const { d, n, amount, rounder, length, pull, taut, lift } = this;
    const { thick_many: many, thick_of: of, thick_by: by, cord_at, cord_of, cord_by, cord_muscle: whose } = d;
    const { round_many: rounds, round_of, round_by } = d; // older files have none
    this.quiet = true; // nothing to be seen anywhere
    for (let m = 0; m < n; m++) {
      const more = d.usual[m] / length[m] - 1;
      const beyond = more > d.high[m] ? more - d.high[m] : more < d.low[m] ? more - d.low[m] : 0; // all that relaxed standing does cannot be seen
      const far = Math.abs(beyond);
      amount[m] = (d.volume[m] / d.usual[m]) * (far < 2 * SOFTLY ? (beyond * far) / (4 * SOFTLY) : beyond - Math.sign(beyond) * SOFTLY);
      rounder[m] = rounds && taut[m] ? 1 - Math.exp(-taut[m] / SOON) : 0;
      if (beyond || rounder[m]) this.quiet = false;
    }
    const cords = Array.from(whose, (m) => {
      const f = Math.max(pull[m] - d.calm[m] - SLACK, 0);
      if (f) this.quiet = false;
      return (1.25 * f) / (f + 0.25);
    });
    this.shown?.fill(0);
    if (this.quiet) return void lift.fill(0);
    for (let o = 0, k = 0, q = 0; o < many.length; o++) {
      let sum = 0;
      for (const end = k + many[o]; k < end; k++) sum += by[k] * amount[of[k]];
      if (rounds) for (const end = q + rounds[o]; q < end; q++) sum += round_by[q] * rounder[round_of[q]];
      const most = sum > 0 ? 0.015 : 0.008;
      lift[o] = sum < FLAT && sum > -FLAT ? (most / 0.015) * sum : most * Math.tanh(sum / 0.015); // most points hardly move
    }
    for (let k = 0; k < cord_at.length; k++) lift[cord_at[k]] += cord_by[k] * cords[cord_of[k]];
    // the insides of elbows and knees: nothing rises there while they are bent. Files made before 28 December 2026 do not know them
    if (d.fold_at) {
      const { R } = this;
      const folded = Array.from(d.fold_part, (part, k) => {
        const [i, j, q] = [9 * part, 9 * d.part_up[part], k % 2]; // elbow, knee: along the x and the y axis of the common pose
        return ramp(-(R[i + q] * R[j + q] + R[i + 3 + q] * R[j + 3 + q] + R[i + 6 + q] * R[j + 6 + q]), -0.75, 0.1);
      });
      for (let k = 0; k < d.fold_at.length; k++) lift[d.fold_at[k]] *= 1 - d.fold_by[k] * folded[d.fold_of[k]];
    }
    if (this.shown) {
      const { tense_many, tense_of, tense_by } = d;
      for (let o = 0, k = 0; o < tense_many.length; o++) {
        let sum = 0;
        for (const end = k + tense_many[o]; k < end; k++) sum += tense_by[k] * rounder[tense_of[k]];
        this.shown[o] = sum / 255;
      }
    }
  }
}

// every vector v (three numbers for each part) turned as its part is
function turned(R, v, p, out) {
  for (let k = 0; k < p; k++)
    for (let i = 0; i < 3; i++)
      out[3 * k + i] = R[9 * k + 3 * i] * v[3 * k] + R[9 * k + 3 * i + 1] * v[3 * k + 1] + R[9 * k + 3 * i + 2] * v[3 * k + 2];
}

// the turn from R0 to R1 as an axis times an angle, for small turns, in the room
function spin(R1, R0, b, out) {
  const D = (i, j) => R1[b + 3 * i] * R0[b + 3 * j] + R1[b + 3 * i + 1] * R0[b + 3 * j + 1] + R1[b + 3 * i + 2] * R0[b + 3 * j + 2];
  out[0] = 0.5 * (D(2, 1) - D(1, 2));
  out[1] = 0.5 * (D(0, 2) - D(2, 0));
  out[2] = 0.5 * (D(1, 0) - D(0, 1));
  const s = Math.hypot(out[0], out[1], out[2]);
  const by = Math.asin(Math.min(s, 1)) / Math.max(s, 1e-9);
  for (let i = 0; i < 3; i++) out[i] *= by;
}

// K y = b by Cholesky; K: its lower half is enough and is overwritten, b becomes y
function solve(K, b, n) {
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = K[n * i + j];
      for (let k = 0; k < j; k++) s -= K[n * i + k] * K[n * j + k];
      K[n * i + j] = i === j ? Math.sqrt(Math.max(s, 1e-300)) : s / K[n * j + j];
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
