// The part that wants to stand. It feels where the body is and how it moves, a tenth of a second late as nerves are, and asks the muscles for torques.
// Nothing pushes or holds the body from outside: all it can do is lean on the floor with what touches it.
import { hull, inside, margin } from './floor.js';
import { about, between, G, Model, quat, quatOf, chain, solve } from './model.js';
import { mixed, Rise } from './rise.js';
import { Wishes } from './solver.js';

const LATE = 0.09; // seconds from skin, ears and joints to the muscles, by way of the brain
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

// How it goes about it. Found by trying: see tools/learn.mjs, which shoves many times and keeps what falls least
export const HABITS = {
  gain: 1.35, edge: 0.01058, whirl: 0.05453, still: 6.037, trunk: 2.837, firm: 400, ease: 6.621, limbs: 0.9829, weight: 2698, height: 22.91, soon: -0.004946, long: 0.3312, load: 0.0417, heavy: 0.2566, lift: 0.07752, quick: 44.11, foot: 63.21, bend: 39.8, out: 0.06791, on: 1.328, again: 0.0239, stiff: 0.01433, twice: 0.201, apart: 0.1561, around: 1.08, gently: 1.16, knee: 1.114, fold: 0.06004, hips: 10.5, over: 1.5, astray: -0.01, learns: 0.1, most: 1.5, waits: 0.35, doubt: 0.0112, settled: 0.6421,
}; // prettier-ignore

// Out of a lunge, before the usual habits hold again. gate: how far within the front foot the fall has to end before the one behind leaves, wait: seconds until
// it leaves then, unfold: seconds until the legs are straight, tall: how firmly the height is kept meanwhile. Any other habit may be there too
export const FIRST = { gate: 0, wait: 0, unfold: 1, tall: 120, back: 0 };

export class Brain {
  constructor(body, soles, habits = {}, up = null, settle = null) {
    this.usual = { ...HABITS, ...habits };
    this.habits = this.usual;
    this.first = { ...FIRST, ...up?.first }; // for the first steps out of a lunge
    this.body = body;
    this.soles = soles; // left, right
    this.me = new Model(body); // what it believes
    this.ref = new Model(body);
    this.wishes = new Wishes(this.me.nv);
    this.late = LATE;
    this.index = Object.fromEntries(body.parts.map((p, i) => [p.name, i]));
    this.J = new Float64Array(3 * this.me.nv);
    this.T = new Float64Array(3 * this.me.nv);
    this.foot = soles.map(({ corners }) => corners.reduce((a, c) => a.map((v, i) => v + c[i] / 4), [0, 0, 0])); // the middle of each sole, from the ankle
    this.stand = this.pose({});
    const q = this.standing();
    this.ref.set(q, new Float64Array(this.me.nv));
    this.high = this.ref.com[1];
    {
      const [a, b, c] = ['thigh_l', 'shin_l', 'foot_l'].map((k) => body.parts[this.index[k]].at);
      this.ankle = c[1];
      this.leg = 0.988 * (Math.hypot(...a.map((v, i) => v - b[i])) + Math.hypot(...b.map((v, i) => v - c[i]))); // hip to ankle, nearly straight
    }
    this.wide = this.ref.point(soles[0].part, this.foot[0])[0]; // metres from the middle to each foot
    this.ways = up && new Rise(this, up, settle);
    this.reset();
  }

  /** a pose: for each part its turn against the one it hangs on. Angles in radians; what is not said is upright and relaxed. Limbs: one number, or [left, right] */
  pose({ lean = 0, twirl = 0, neck = 0, ...limbs }) {
    const q = new Float64Array(this.me.nq);
    q[3] = 1;
    const put = (name, ...turns) => {
      const r = this.me.row[this.index[name]];
      let m = Float64Array.from([1, 0, 0, 0, 1, 0, 0, 0, 1]);
      for (const [axis, a] of turns) {
        const t = new Float64Array(9);
        (about(axis, a, t), chain(m, 0, t, 0, m, 0));
      }
      q.set(quatOf(m), r.q);
    };
    const [X, Y, Z] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    (put('spine', [X, lean / 2], [Y, twirl / 2]), put('chest', [X, lean / 2], [Y, twirl / 2]), put('neck', [X, neck]));
    for (const [s, m] of [['l', 1], ['r', -1]]) {
      const { hip = 0.06, knee = 0.12, foot = hip - knee, arm = 0.14, ahead = 0.05, twist = 0, elbow = 0.3, hand = 0, out = 0 } = Object.fromEntries(Object.entries(limbs).map(([k, v]) => [k, v[m > 0 ? 0 : 1] ?? v]));
      put(`upper_arm_${s}`, [X, -ahead], [Z, -m * (Math.PI / 2 - arm)], [X, twist]);
      q[this.me.row[this.index[`hand_${s}`]].q] = hand;
      q[this.me.row[this.index[`forearm_${s}`]].q] = elbow;
      put(`thigh_${s}`, [Z, m * out], [X, -hip]);
      q[this.me.row[this.index[`shin_${s}`]].q] = knee;
      const f = this.me.row[this.index[`foot_${s}`]].q;
      q[f] = foot;
      q[f + 1] = -m * out;
    }
    return q;
  }

  /** somebody who stands on the floor at the middle of the room */
  standing(q = this.stand.slice()) {
    q[1] = 0;
    this.ref.set(q, new Float64Array(this.me.nv));
    let low = Infinity;
    for (const { part, corners } of this.soles) for (const c of corners) low = Math.min(low, this.ref.point(part, c)[1]);
    q[1] = -low;
    return q;
  }

  reset() {
    this.past = []; // shoves it has not felt yet
    this.time = 0;
    this.mode = 'stand'; // or fall, or up
    this.ways?.reset();
    this.swing = null; // { side, t, long, from, to }
    this.calm = 0;
    this.steps = 0;
    this.habits = this.usual;
    this.stiff = this.habits.stiff;
    this.want = this.stand.slice();
    this.rise = this.high - 0.004;
    this.heading = 0;
    this.landed = 9;
    this.new = 0;
    this.last = undefined;
    this.shift = null;
    this.holds = null;
    this.safe = 0.1;
    this.lacks = [0, 0];
    this.was = this.hopes = null;
  }

  /** What it believes about now. Its own movement it knows, as it has ordered it itself; what somebody else does to it, it learns only after `late` seconds.
   *  So all that the shoves of the last tenth of a second have changed is left out. shove: what they were since the last time, Ns for each way of moving */
  feel(dt, q, v, shove) {
    const { nv, nq, M } = this.me,
      now = { q: Float64Array.from(q.slice(0, nq)), v: Float64Array.from(v.slice(0, nv)) };
    if (shove?.some((s) => s)) {
      // how much faster that made every joint, with the feet where they stand
      const K = Float64Array.from(M),
        dv = Float64Array.from(shove);
      for (const J of this.holds || [])
        for (let i = 0; i < nv; i++) for (let j = 0; j <= i; j++) K[nv * i + j] += 400 * (J[i] * J[j] + J[nv + i] * J[nv + j] + J[2 * nv + i] * J[2 * nv + j]);
      solve(K, dv, nv);
      this.past.push({ t: this.time, dv });
    }
    while (this.past.length && this.time - this.past[0].t >= this.late) this.past.shift();
    if (!this.past.length) return now;
    const way = new Float64Array(nv);
    for (const { t, dv } of this.past)
      for (let i = 0; i < nv; i++) {
        now.v[i] -= dv[i];
        way[i] -= dv[i] * (this.time - t);
      }
    this.along(now.q, way, 1);
    return now;
  }

  // q goes on with speed v for dt
  along(q, v, dt) {
    for (let i = 0; i < 3; i++) q[i] += v[i] * dt;
    spun(q, 3, v, 3, dt);
    for (const r of this.me.order) {
      if (r.ball) spun(q, r.q, v, r.v, dt);
      else for (let j = 0; j < r.many; j++) q[r.q + j] += v[r.v + j] * dt;
    }
  }

  think(dt, q, v, shove = null, limits = null, touching = []) {
    this.limits = limits;
    this.time += dt;
    const { me, wishes } = this,
      now = this.feel(dt, q, v, shove);
    (this.at = now.q), (this.vel = now.v);
    me.set(now.q, now.v);
    me.dynamics();
    this.state();
    if (this.mode === 'stand' && this.gone(touching)) {
      this.mode = 'fall';
      this.ways.falls();
    }
    const answer = (this.mode === 'fall' ? this.ways.fall(dt, touching) : this.mode === 'up' ? this.ways.up(dt, touching) : null) || this.upright(dt);
    this.holds = wishes.touches.map((t) => t.J);
    this.answer = answer;
    return answer.torque;
  }

  /** in a word, for whoever looks on */
  get tells() {
    if (this.mode === 'up') return 'gets up';
    if (this.mode === 'fall') return Math.hypot(...this.me.vel) > 0.5 ? 'falls' : 'lies';
    return this.time < this.new ? 'stands up' : this.swing || this.shift ? 'steps' : this.safe < 0.02 ? 'sways' : 'stands';
  }

  // the numbers that balance is about
  state() {
    const { me, soles } = this;
    this.pace = Math.sqrt(G / Math.max(0.4, me.com[1])); // of falling over, 1/s
    this.goes = [0, 2].map((i) => me.com[i] + me.vel[i] / this.pace); // where one would have to put a foot to come to rest: the capture point
    this.feet = soles.map(({ part, corners }, s) => {
      const at = corners.map((c) => me.point(part, c));
      return { part, at, middle: me.point(part, this.foot[s]), yaw: Math.atan2(me.R[9 * part + 2], me.R[9 * part + 8]), low: Math.min(...at.map((p) => p[1])) };
    });
    this.yaw = Math.atan2(me.R[2], me.R[8]);
  }

  // no step helps any more
  gone(touching) {
    if (!this.ways) return false;
    const { me, index, feet, high } = this,
      own = feet.map((f) => f.part);
    return me.com[1] < (this.time < this.new ? 0.42 : 0.7) * high || me.R[9 * index.chest + 4] < 0.35 || (this.time > this.new && touching.some((c) => !own.includes(c.part)));
  }

  /** how far within the feet the fall would end */
  room() {
    return margin(hull(this.feet.flatMap((f) => f.at.map((p) => [p[0], p[2]]))), this.goes);
  }

  /** how far within the foot in front, or whichever is nearer, the fall would end */
  over() {
    return Math.max(...this.feet.map((f) => margin(hull(f.at.map((p) => [p[0], p[2]])), this.goes)));
  }

  /** stands on both feet again, or nearly. steps: seconds until the foot far behind leaves for a step */
  takes(steps = null) {
    this.mode = 'stand';
    this.split = null;
    this.new = this.time + (steps !== null && this.first.back ? 3 : 1.5);
    this.habits = this.me.com[1] < 0.95 * this.high ? { ...this.usual, ...this.first } : this.usual;
    Object.assign(this, { swing: null, shift: null, calm: 0, landed: 9, last: undefined, heading: this.yaw, rise: Math.min(this.me.com[1] + 0.03, this.high - 0.004), stiff: this.habits.stiff });
    // one foot far behind: the weight goes over the one in front, and the other one follows
    const [l, r] = this.feet.map((f) => f.middle[0] * Math.sin(this.yaw) + f.middle[2] * Math.cos(this.yaw));
    // unless it still moves on too fast for that: then the foot behind has to go at once
    const { me, pace } = this,
      front = this.feet[l < r ? 1 : 0].middle,
      goes = [0, 2].map((i) => me.com[i] + me.vel[i] / pace);
    this.unfolds = me.com[1] < 0.95 * this.high ? { t: 0, s: 0, from: this.at.slice(), low: me.com[1] } : null;
    if (steps !== null) {
      const s = l < r ? 0 : 1;
      if (this.habits.back) return void (this.split = { s });
      this.begin(s, this.habits.long, this.habits.lift, !this.habits.calmly);
      this.swing.t = -steps;
      this.swing.home = { x: 2 * this.wide, z: 0 };
      return;
    }
    if (Math.hypot(goes[0] - front[0], goes[1] - front[2]) > 0.08) return;
    if (Math.abs(l - r) > 0.15) Object.assign(this, { shift: { s: l < r ? 0 : 1, t: 0 }, landed: -0.25 });
  }

  upright(dt) {
    const { me, wishes, feet, pace, goes, J, index, habits } = this,
      { nv } = me;
    this.steer(dt);
    const { swing } = this,
      lifts = swing && swing.t > 0,
      carry = [0, 1].filter((s) => !(lifts && s === swing.side));
    wishes.begin();
    // ---- feet that carry stay where they are
    const ground = [];
    for (const s of carry) {
      const { part, at } = feet[s],
        // the foot that is about to leave pushes off with the ball or the edge that is nearest to where the weight goes; the rest of it comes up
        rolls = this.shift?.s === s && this.shift.t > 0.05 && !swing ? [...at].sort((a, b) => this.off(a) - this.off(b)).slice(0, 2) : null;
      for (const p of rolls || at) {
        me.jac(part, p, J);
        const u = me.speed(part, p),
          d = me.drift(part, p),
          near = p[1] < 0.022;
        wishes.wish(J, [-20 * u[0] - d[0], -35 * u[1] - Math.min(6, 500 * (p[1] + 0.001)) - d[1], -20 * u[2] - d[2]], near ? habits.firm : 12);
        const goes = swing?.side === s; // it gives its load away before it lifts
        if (near) wishes.touch(J, 0.6, goes ? 5e-3 : 2e-4);
        if (!goes) ground.push([p[0], p[2]]); // also a corner that has just come off: it has to come down again
      }
    }
    // ---- the middle of the weight: the floor pushes where the capture point is, and a little beyond, as far as the feet reach
    const area = hull(ground),
      gain = habits.gain,
      wish = [0, 1].map((i) => goes[i] + (gain / pace) * (goes[i] - this.goal[i])),
      push = area.length ? inside(area, wish, habits.edge) : wish,
      c = [me.com[0], me.com[2]],
      a = [0, 1].map((i) => clamp(pace * pace * (c[i] - push[i]), -6, 6)),
      off = this.learns(dt),
      up = clamp(60 * (this.rise - me.com[1]) - 13 * me.vel[1], -5, 6),
      { line, curl, middle, whirl } = me;
    this.push = push;
    wishes.wish(middle, [a[0] - off[0] - line[0], up - line[1], a[1] - off[1] - line[2]], [habits.weight, habits.height * (this.unfolds ? habits.tall : 1), habits.weight]);
    // ---- turning as a whole is damped; when the feet cannot do it alone, arms and trunk swing
    const lost = Math.hypot(wish[0] - push[0], wish[1] - push[1]);
    this.lost = lost;
    wishes.wish(whirl, [0, 1, 2].map((i) => -habits.still * me.spin[i] - curl[i]), habits.whirl);
    // ---- trunk and head upright
    const face = turnY(this.heading),
      lean = habits.trunk / (1 + habits.ease * lost);
    this.turnTo(index.hips, face, 90, 17, habits.hips * lean);
    this.turnTo(index.chest, face, 80, 16, 0.8 * lean);
    this.turnTo(index.head, face, 120, 20, 0.6);
    // ---- a foot on its way
    if (lifts) this.move(swing, feet[swing.side]);
    // coming out of a lunge the legs straighten bit by bit: at once would be a hop
    this.posture(this.unfolds ? mixed(me, this.unfolds.from, this.want, this.unfolds.s) : this.want, habits.bend, 1.7 * Math.sqrt(habits.bend), habits.limbs);
    const answer = wishes.answer(me.M, me.h, this.limits, this.stops());
    this.hopes = [0, 2].map((r) => line[r] + answer.a.reduce((sum, v, i) => sum + middle[r * nv + i] * v, 0));
    return answer;
  }

  /** joints that are at their end, or will be in a moment: they can only come back */
  stops(balls = false) {
    const found = [];
    for (const { part, q, v, ball, many } of this.me.order) {
      if (!many) continue;
      const { hinges, ball: far } = this.body.parts[part];
      if (ball) {
        const s = this.at[q] < 0 ? -1 : 1,
          sin = Math.hypot(this.at[q + 1], this.at[q + 2], this.at[q + 3]),
          is = 2 * Math.atan2(sin, s * this.at[q]);
        if (!balls || is < 0.5 * far) continue;
        const by = [1, 2, 3].map((j) => (s * this.at[q + j]) / sin),
          goes = by.reduce((x, u, j) => x + u * this.vel[v + j], 0);
        if (is + 0.05 * goes > far - 0.02) found.push({ of: [v, v + 1, v + 2], by, most: 200 * (far - 0.02 - is) - 25 * goes });
        continue;
      }
      for (let j = 0; j < many; j++) {
        const [low, high] = hinges[j],
          [is, goes] = [this.at[q + j], this.vel[v + j]];
        if (is + 0.05 * goes < low + 0.02) found.push({ of: [v + j], by: [1], least: 200 * (low + 0.02 - is) - 25 * goes });
        else if (is + 0.05 * goes > high - 0.02) found.push({ of: [v + j], by: [1], most: 200 * (high - 0.02 - is) - 25 * goes });
      }
    }
    return found;
  }

  /** It never goes quite as planned: muscles are late, soles roll, somebody leans on one. What is missing for a while is asked for on top */
  learns(dt) {
    const { vel } = this.me,
      { was, hopes, lacks: off } = this,
      k = 1 - Math.exp(-dt / this.habits.learns);
    if (was && hopes)
      for (const i of [0, 1]) {
        const more = clamp((vel[2 * i] - was[i]) / dt - hopes[i], -4, 4);
        off[i] = clamp(off[i] + k * (more - off[i]), -this.habits.most, this.habits.most);
      }
    this.was = [vel[0], vel[2]];
    return off;
  }

  /** joints as in a pose. The six ways of the hips are left out */
  posture(q, kp, kd, weight, go = null) {
    const { me, wishes } = this;
    const want = new Float64Array(9),
      is = new Float64Array(9);
    for (const { part, q: a, v: b, ball, many } of me.order) {
      if (!many) continue;
      const arm = /arm|hand/.test(this.body.parts[part].name),
        w = weight * (arm ? 1.6 : 1);
      if (ball) {
        quat(q, a, want, 0);
        // the present turn against the part above
        const p = this.body.parts[part].up;
        for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) is[3 * i + j] = me.R[9 * p + i] * me.R[9 * part + j] + me.R[9 * p + 3 + i] * me.R[9 * part + 3 + j] + me.R[9 * p + 6 + i] * me.R[9 * part + 6 + j];
        const e = between(want, 0, is, 0); // in the axes of the part above
        for (let j = 0; j < 3; j++) {
          const err = is[j] * e[0] + is[3 + j] * e[1] + is[6 + j] * e[2];
          wishes.own(b + j, kp * err + kd * ((go?.[b + j] || 0) - this.vel[b + j]), w);
        }
      } else for (let j = 0; j < many; j++) wishes.own(b + j, kp * (q[a + j] - this.at[a + j]) + kd * ((go?.[b + j] || 0) - this.vel[b + j]), w);
    }
  }

  // a part shall look this way
  turnTo(part, R, kp, kd, weight) {
    const { me, wishes, J, T } = this;
    me.jac(part, [0, 1, 2].map((i) => me.at[3 * part + i]), J, T);
    const e = between(R, 0, me.R, 9 * part);
    wishes.wish(T, e.map((v, i) => kp * v - kd * me.w[3 * part + i] - me.aw[3 * part + i]), weight);
  }

  move(swing, foot) {
    const { me, wishes, J, habits, index } = this,
      { part, middle: p, low } = foot,
      left = Math.max(swing.long - swing.t, 0.05),
      round = swing.round ? Math.max(0.55 * swing.long - swing.t, 0.05) : left, // legs that cross: first past the other foot, then over
      [sin, cos] = [Math.sin(this.heading), Math.cos(this.heading)],
      u = clamp(swing.t / swing.long, 0, 1),
      vel = me.speed(part, p),
      d = me.drift(part, p),
      gap = [swing.to[0] - p[0], swing.to[1] - p[2]],
      [aside, along] = [
        [gap[0] * cos - gap[1] * sin, vel[0] * cos - vel[2] * sin, left],
        [gap[0] * sin + gap[1] * cos, vel[0] * sin + vel[2] * cos, round],
      ].map(([to, v, t]) => clamp((6 * to) / t ** 2 - (4 * v) / t, -habits.quick, habits.quick)),
      a = [aside * cos + along * sin, 0, along * cos - aside * sin],
      // up quickly, and down onto the floor
      s = Math.PI * Math.min(1, u),
      h = swing.high * Math.sin(s) ** 1 + 0.002,
      dh = (swing.high * Math.cos(s) * Math.PI) / swing.long,
      ddh = (-swing.high * Math.sin(s) * Math.PI ** 2) / swing.long ** 2;
    a[1] = clamp(ddh + 500 * (h - (this.habits.clear ? low : p[1])) + 40 * (dh - vel[1]), -60, 60);
    me.jac(part, p, J);
    wishes.wish(J, a.map((v, i) => v - d[i]), habits.foot * (swing.crosses ? habits.gently : 1)); // a leg that is thrown across takes the body with it
    this.turnTo(part, turnY(swing.yaw), 350, 35, this.habits.flat ?? 3);
    // a straight leg cannot get shorter, however hard it is asked to: the knee bends first, and is nearly straight again when the foot comes down
    const shin = me.row[index['shin_' + 'lr'[swing.side]]],
      knee = 0.2 + habits.knee * Math.sin(Math.PI * Math.min(1, 1.25 * u));
    wishes.own(shin.v, 400 * (knee - this.at[shin.q]) - 40 * this.vel[shin.v], habits.fold);
  }

  // ---- when to step, and where to ----
  steer(dt) {
    const { feet, goes, me } = this;
    this.heading ??= 0;
    if (this.time > this.new) this.habits = this.usual;
    this.rise += (this.high - 0.004 - this.reach() - this.rise) * (1 - Math.exp(-dt / (this.time < this.new ? 0.5 : 0.08)));
    if (this.unfolds) {
      const { low } = this.unfolds,
        T = this.habits.unfold,
        s = Math.min(1, (this.unfolds.t += dt) / T);
      this.unfolds.s = s * s * (3 - 2 * s);
      this.rise = low + (this.high - 0.004 - (this.split ? this.reach() : 0) - low) * this.unfolds.s;
      if (s >= 1) this.unfolds = null;
    }
    const mid = [0, 2].map((i) => (feet[0].middle[i] + feet[1].middle[i]) / 2),
      side = [Math.cos(this.heading), -Math.sin(this.heading)], // to the left
      ahead = [Math.sin(this.heading), Math.cos(this.heading)];
    this.middle = mid;
    const { swing } = this;
    if (swing) {
      swing.t += dt;
      const other = feet[1 - swing.side],
        o = [other.middle[0], other.middle[2]];
      swing.long = this.habits.long * (swing.crosses && swing.catch ? this.habits.around : swing.catch ? 1 : 0) || swing.long;
      // on the way home the weight has left the foot that stands: this has become a step to catch it
      if (!swing.catch && swing.t > 0.08 && margin(hull(other.at.map((p) => [p[0], p[2]])), goes) < this.habits.astray) {
        const f = feet[swing.side].middle;
        Object.assign(swing, { catch: true, crosses: ((f[0] - o[0]) * side[0] + (f[2] - o[1]) * side[1]) * (swing.side ? -1 : 1) < 0 });
      }
      if (swing.catch) ((swing.to = this.place(swing, o, side, ahead)), (swing.crosses = this.crosses));
      else {
        const { x, z } = swing.home,
          far = this.round(swing, o, side, ahead, x, z),
          k = swing.side === 0 ? 1 : -1;
        swing.to = [o[0] + side[0] * x * k + ahead[0] * far, o[1] + side[1] * x * k + ahead[1] * far];
      }
      if ((swing.t > 0.5 * swing.long && feet[swing.side].low < 0.004 && swing.t > swing.long - 0.06) || swing.t > swing.long + 0.25) {
        this.swing = null;
        this.landed = 0;
        this.last = swing.side;
      }
      this.goal = o;
      return;
    }
    this.landed = (this.landed ?? 9) + dt;
    this.goal = mid;
    // up out of a lunge with both feet where they are, the weight between them: the longest base there is
    if (this.split) {
      if (this.unfolds) {
        const [a, b] = [feet[1 - this.split.s].middle, feet[this.split.s].middle];
        this.goal = [0, 2].map((i) => a[i] + this.habits.back * (b[i] - a[i]));
      } else this.split = null;
    }
    const area = hull(feet.flatMap((f) => f.at.map((p) => [p[0], p[2]]))),
      safe = margin(area, goes);
    this.safe = safe;
    // ---- falling out of the feet: catch it
    if (safe < (this.split ? -0.06 : this.habits.soon) && this.landed > this.habits.again) {
      // either foot can go; the better one gets to where the fall ends, and the other one carries already
      const ways = [0, 1].map((s) => {
          const o = feet[1 - s].middle,
            f = feet[s].middle,
            to = this.place({ side: s, t: -this.habits.load, long: this.habits.long }, [o[0], o[2]], side, ahead),
            line = [f[0] - o[0], f[2] - o[2]],
            carries = 1 - clamp(((me.com[0] - o[0]) * line[0] + (me.com[2] - o[2]) * line[1]) / (line[0] ** 2 + line[1] ** 2), 0, 1),
            moves = Math.hypot(to[0] - f[0], to[1] - f[2]);
          return { s, to, crosses: this.crosses, cost: this.missed + this.habits.heavy * (1 - carries) + (moves < 0.04 ? 0.5 : 0) + (this.last === s ? this.habits.twice : 0) };
        }),
        best = ways[0].cost <= ways[1].cost ? ways[0] : ways[1];
      this.steps++;
      this.begin(best.s, this.habits.long, this.habits.lift, true);
      Object.assign(this.swing, { to: best.to, crosses: best.crosses });
      return;
    }
    // ---- calm again: put the feet where they belong
    const speed = Math.hypot(...me.vel);
    this.calm = safe > 0.03 && speed < 0.25 ? this.calm + dt : 0;
    const off = [(feet[0].middle[0] - feet[1].middle[0]) * side[0] + (feet[0].middle[2] - feet[1].middle[2]) * side[1] - 2 * this.wide, (feet[0].middle[0] - feet[1].middle[0]) * ahead[0] + (feet[0].middle[2] - feet[1].middle[2]) * ahead[1]],
      twist = Math.max(...feet.map((f) => Math.abs(wrap(f.yaw - this.heading))));
    if (this.shift) {
      const { s } = this.shift,
        o = feet[1 - s].middle;
      this.goal = [0, 1].map((i) => o[2 * i] + (this.habits.over + 4 * Math.max(0, this.shift.t - 0.2)) * (o[2 * i] - goes[i])); // beyond it, to get going, and more so the longer it takes
      this.shift.t += dt;
      const m = margin(hull(feet[1 - s].at.map((p) => [p[0], p[2]])), goes);
      if (m > 0.012 && this.shift.t > 0.15) {
        this.shift = null;
        this.begin(s, 0.42, this.unfolds ? 0.1 : 0.045, false);
        this.swing.home = { x: 2 * this.wide, z: 0 };
        this.round(this.swing, [o[0], o[2]], side, ahead, 2 * this.wide, 0);
        if (this.swing.round) this.swing.long = 0.6;
      } else if (this.shift.t > 1.5) this.shift = { s: 1 - s, t: 0 }; // the feet are too far apart to get over this one: then over the other
    } else if (this.calm > this.habits.waits && (Math.hypot(...off) > 0.045 || twist > 0.12)) {
      // over the foot that is nearer, and the other one follows
      const [l, r] = feet.map((f) => Math.hypot(f.middle[0] - goes[0], f.middle[2] - goes[1]));
      this.shift = { s: l < r ? 1 : 0, t: 0 };
    }
  }

  // from a corner to where the weight shall go
  off(p) {
    return Math.hypot(p[0] - this.goal[0], p[2] - this.goal[1]);
  }

  // How much lower than in easy standing the middle of the weight has to be, so that both feet can stay flat where they are
  reach() {
    const { me, feet, index, swing } = this;
    let less = 0;
    feet.forEach((f, s) => {
      const [t, a] = [3 * index[`thigh_${'lr'[s]}`], 3 * f.part],
        flies = swing?.side === s,
        left = flies ? Math.max(0, swing.long - swing.t) : 0,
        // the foot in the air has to reach the place where it comes down, from where the hip will be then
        [x, y, z] = flies ? [swing.to[0], this.ankle, swing.to[1]] : [me.at[a], me.at[a + 1] + (this.shift?.s === s ? 0.09 * Math.min(1, this.shift.t / 0.3) : 0), me.at[a + 2]],
        back = flies ? [this.foot[s][0], this.foot[s][2]] : [0, 0],
        d = Math.hypot(me.at[t] + me.vel[0] * left - x + back[0], me.at[t + 2] + me.vel[2] * left - z + back[1]),
        top = y + Math.sqrt(Math.max(0.09, this.leg ** 2 - d * d)),
        off = me.at[t + 1] - me.com[1]; // from the middle of the weight to this hip
      less = Math.max(less, Math.min(0.3, this.high - 0.004 - (top - off)));
    });
    return less;
  }

  begin(side, long, high, catches) {
    const f = this.feet[side];
    this.shift = null;
    this.swing = { side, t: -(catches ? this.habits.load : 0.02), long, high, catch: catches, from: [...f.middle], yaw: this.heading, to: [f.middle[0], f.middle[2]] };
  }

  // Legs do not go through each other: on its way to the other side a foot goes round the one that stands, in front or behind. x, z: where to, from there
  round(swing, o, side, ahead, x, z) {
    const k = swing.side === 0 ? 1 : -1,
      f = this.feet[swing.side].middle,
      is = [f[0] - o[0], f[2] - o[1]],
      over = (is[0] * side[0] + is[1] * side[1]) * k,
      fore = is[0] * ahead[0] + is[1] * ahead[1];
    swing.round = x < 0 ? over > -0.12 : over < 0.05;
    if (!swing.round) return z;
    if (!swing.way || Math.abs(over) > 0.18) swing.way = (over < -0.05 ? fore : z + 0.08) < 0 ? -1 : 1; // legs that are crossed already stay the way round they are, and nobody turns back half way
    return swing.way * clamp(swing.way * z, 0.28, 0.6);
  }

  // where the foot has to come down so that the fall ends there
  place(swing, o, side, ahead) {
    const { goes, pace } = this,
      left = Math.max(0.02, swing.long - swing.t),
      stands = this.feet[1 - swing.side],
      from = inside(hull(stands.at.map((p) => [p[0], p[2]])), goes, this.habits.doubt),
      then = [0, 1].map((i) => from[i] + (goes[i] - from[i]) * Math.exp(pace * left)),
      rel = [then[0] - o[0], then[1] - o[1]],
      k = swing.side === 0 ? 1 : -1;
    let x = (rel[0] * side[0] + rel[1] * side[1]) * k,
      z = rel[0] * ahead[0] + rel[1] * ahead[1];
    // a little further than just enough, and not onto the other foot. Whoever is shoved over the foot that stands crosses the legs: past it, in front or behind
    this.crosses = swing.t > this.habits.settled * swing.long ? !!swing.crosses : x < (swing.crosses ? 0.02 : -0.03); // half way there it is too late for another way
    const far = [x + (this.crosses ? -1 : 1) * this.habits.out, z * this.habits.on];
    if (this.crosses) {
      x = clamp(far[0], -0.5, -this.habits.apart);
      z = clamp(far[1], -0.6, 0.6);
    } else {
      x = clamp(far[0], this.habits.apart, 0.6);
      z = clamp(far[1], -0.6, 0.75);
    }
    this.missed = Math.hypot(far[0] - x, far[1] - z);
    z = this.round(swing, o, side, ahead, x, z);
    return [o[0] + side[0] * x * k + ahead[0] * z, o[1] + side[1] * x * k + ahead[1] * z];
  }
}

const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const turnY = (a) => {
  const m = new Float64Array(9);
  about([0, 1, 0], a, m);
  return m;
};
function spun(q, a, v, b, dt) {
  const [x, y, z] = [v[b] * dt, v[b + 1] * dt, v[b + 2] * dt],
    l = Math.hypot(x, y, z),
    s = l < 1e-9 ? 0.5 : Math.sin(l / 2) / l,
    [p, i, j, k] = [Math.cos(l / 2), x * s, y * s, z * s],
    [w, e, f, g] = [q[a], q[a + 1], q[a + 2], q[a + 3]],
    n = [w * p - e * i - f * j - g * k, w * i + e * p + f * k - g * j, w * j - e * k + f * p + g * i, w * k + e * j - f * i + g * p],
    m = Math.hypot(...n);
  for (let r = 0; r < 4; r++) q[a + r] = n[r] / m;
}
