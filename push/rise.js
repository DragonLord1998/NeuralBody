// Falling, lying and getting up again. The brain hands over to this when standing is lost, and takes over again when both feet carry.
// The way up goes over hands and knees, kneeling upright and one knee; somebody who lies on the back or a side rolls over first. up.json holds it as poses, 15 for
// a second, drawn by tools/way.mjs so that hands, knees and feet which lean on the floor stay where they are. The poses are only what is wanted: the body gets
// there by what its muscles have and by what the floor pushes back. It waits where it lags behind, and hurries where it falls ahead.
import { hull, inside } from './floor.js';
import { about, between, chain, G, quat, quatOf } from './model.js';

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const ENDS = ['foot_l', 'foot_r', 'hand_l', 'hand_r', 'shin_l', 'shin_r']; // a shin begins at the knee

const FPS = 15;

// How it goes about it: found by trying, as HABITS in brain.js
export const RISE = { com: 300, hips: 32, ends: 10, limbs: 0.4, bend: 87, lead: 1, patient: 0.15, soft: 0.5, firm: 10000, gives: 0.02, hurry: 30 };

/** a pose of the brain, with the body leaning: roll about its own long axis, then pitch forward */
export function laid(brain, p) {
  const q = brain.pose(p),
    R = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  for (const [axis, a] of [[[0, 1, 0], p.roll || 0], [[1, 0, 0], p.pitch || 0]]) {
    const t = new Float64Array(9);
    (about(axis, a, t), chain(t, 0, R, 0, R, 0));
  }
  q.set(quatOf(R), 3);
  return q;
}

/** a few poses with their times -> all that lies between, FPS of them for a second. settle(q): lifts q so that it just touches the floor */
function fill(brain, keys, settle) {
  const me = brain.ref,
    list = [],
    poses = keys.map((k) => k.q || laid(brain, k)),
    { part, corners: c } = brain.soles[0],
    ball = c[2].map((v, i) => (v + c[3][i]) / 2);
  let spot = null;
  for (let n = 0; n < Math.round(keys.at(-1).t * FPS); n++) {
    const t = n / FPS,
      i = keys.findIndex((k) => t < k.t) - 1,
      s = (t - keys[i].t) / (keys[i + 1].t - keys[i].t),
      q = settle(mixed(me, poses[i], poses[i + 1], s * s * (3 - 2 * s)));
    // the ball of the left foot stays where it is
    me.set(q, new Float64Array(me.nv));
    const [x, , z] = me.point(part, ball);
    spot ??= [x, z];
    ((q[0] += spot[0] - x), (q[2] += spot[1] - z));
    list.push(q);
  }
  return list;
}

/** poses one after the other, FPS for a second -> with all that is asked of them while the body follows */
export function film(brain, poses) {
  const me = brain.ref,
    list = poses.map((q) => ({ q }));
  list.forEach((f, i) => {
    const [x, y] = [Math.max(0, i - 1), Math.min(list.length - 1, i + 1)];
    f.v = apart(me, list[x].q, list[y].q, (y - x) / FPS);
  });
  for (const f of list) {
    me.set(f.q, f.v);
    Object.assign(f, { at: me.at.slice(), R: me.R.slice(), vj: me.vj.slice(), w: me.w.slice(), com: [...me.com], vel: [...me.vel] });
  }
  return { list, fps: FPS };
}

// how fast one gets from pose a to pose b in t seconds, as numbers of v
function apart(me, a, b, t) {
  const v = new Float64Array(me.nv),
    [A, B] = [new Float64Array(9), new Float64Array(9)],
    ball = (q, i) => {
      (quat(a, q, A, 0), quat(b, q, B, 0));
      const e = between(B, 0, A, 0); // in the axes of the part above
      for (let j = 0; j < 3; j++) v[i + j] = (A[j] * e[0] + A[3 + j] * e[1] + A[6 + j] * e[2]) / t;
    };
  for (let i = 0; i < 3; i++) v[i] = (b[i] - a[i]) / t;
  ball(3, 3);
  for (const r of me.order)
    if (r.ball) ball(r.q, r.v);
    else for (let j = 0; j < r.many; j++) v[r.v + j] = (b[r.q + j] - a[r.q + j]) / t;
  return v;
}

const turned = (a, p) => [Math.cos(a) * p[0] + Math.sin(a) * p[2], p[1], -Math.sin(a) * p[0] + Math.cos(a) * p[2]];
const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));

export class Rise {
  constructor(brain, up, settle) {
    this.brain = brain;
    this.settle = settle;
    this.hands = new Set(['hand_l', 'hand_r', 'forearm_l', 'forearm_r'].map((k) => brain.index[k]));
    this.habits = { ...RISE, ...up.habits };
    this.stays = !!up.stays; // on the floor, until somebody begins again
    this.learn(up);
    this.reset();
  }

  /** ways up. belly: poses, FPS for a second. roll: a few poses with their times, from the back over the left side until it lies as `belly` begins */
  learn({ belly, roll }) {
    const { brain } = this,
      swap = (v) => (Array.isArray(v) ? [v[1], v[0]] : v),
      poses = belly.map((q) => Float64Array.from(q)),
      over = (keys) => {
        const first = fill(brain, [...keys, { t: keys.at(-1).t + 0.4, q: poses[0] }], this.settle),
          [x, z] = [0, 2].map((i) => first.at(-1)[i] - poses[0][i]);
        return [...first, ...poses.map((q) => q.map((v, i) => (i === 0 ? v + x : i === 2 ? v + z : v)))];
      },
      mirrored = roll.map((k) => Object.fromEntries(Object.entries(k).map(([n, v]) => [n, n === 'roll' || n === 'twirl' ? -v : swap(v)])));
    this.ways = Object.fromEntries(Object.entries({ belly: poses, left: over(roll), right: over(mirrored) }).map(([k, all]) => [k, film(brain, all)]));
  }

  reset() {
    this.t = 0;
    this.slow = 0;
    this.way = null;
    this.tries = 0;
  }

  /** standing is lost */
  falls() {
    const { me, index } = this.brain;
    this.t = 0;
    this.slow = 0;
    this.way = null;
    // which way: along the look of the hips
    const h = 9 * index.hips,
      [x, z] = [me.R[h + 2], me.R[h + 8]],
      l = Math.hypot(x, z) || 1;
    this.ahead = (me.vel[0] * x + me.vel[2] * z) / l;
  }

  fall(dt, touching) {
    const { brain } = this,
      { me, wishes } = brain;
    this.t += dt;
    const front = this.ahead > 0,
      lies = clamp(this.t / 0.9 - 0.6, 0, 1), // tense while falling, loose when it lies
      pose = brain.pose(front ? { hip: 0.45, knee: 0.75, ahead: 1.25, arm: 0.35, elbow: 0.8, neck: -0.25, lean: 0.05 } : { hip: 0.75, knee: 0.95, ahead: 0.35, arm: 0.5, elbow: 0.7, neck: 0.55, lean: 0.45 });
    wishes.begin();
    this.touches(touching, null);
    wishes.wish(me.whirl, me.curl.map((v) => -v), 1e-4);
    brain.posture(pose, 60 - 58 * lies, 9 - 6 * lies, 1);
    brain.stiff = 0.12 * (1 - lies) + 0.01;
    this.slow = Math.hypot(...me.vel) < 0.12 && touching.length > 3 ? this.slow + dt : 0;
    if (this.slow > 0.5 && this.t > 1 && !this.stays) this.starts();
    const answer = wishes.answer(me.M, me.h, brain.limits);
    // whoever stays down lets go bit by bit
    if (this.stays) answer.torque.forEach((v, i) => (answer.torque[i] = v * clamp(2 - this.t, 0, 1)));
    return answer;
  }

  starts() {
    const { brain, ways } = this,
      { me, index } = brain,
      up = me.R[9 * index.hips + 5]; // how far the front of the hips looks up
    // over the side that lies lower already; on its side somebody has only half the way to go
    const side = me.R[9 * index.hips + 3]; // how far the left of the hips looks up
    this.name = up < 0 ? 'belly' : side < 0 ? 'left' : 'right';
    this.way = ways[this.name];
    // where in the recording somebody lies as much on the side as now
    this.u = 0;
    if (this.name !== 'belly' && up < 0.6) this.u = Math.max(0, this.way.list.findIndex((f) => f.R[9 * index.hips + 5] < up)) / this.way.fps;
    this.t = 0;
    this.stuck = 0;
    this.tries++;
    this.first = this.way.list[Math.round(this.u * this.way.fps)];
    // the recording is turned and moved to where the body lies
    const a = this.along(me.R),
      b = this.along(this.first.R);
    this.yaw = wrap(a - b);
    const c = turned(this.yaw, this.first.com);
    this.off = [me.com[0] - c[0], 0, me.com[2] - c[2]];
    brain.mode = 'up';
    brain.stiff = 0.02;
  }

  // which way somebody lies: from the hips to the chest
  along(R) {
    const o = 9 * this.brain.index.hips;
    return Math.atan2(R[o + 1], R[o + 7]);
  }

  // places on the floor. Those that the recording leaves where they are, stay
  touches(touching, frame) {
    const { me, wishes, J } = this.brain;
    for (const { part, at } of touching.slice(0, 20)) {
      const v = me.speed(part, at),
        d = me.drift(part, at),
        go = frame ? [0, 1, 2].map((i) => frame.vj[3 * part + i]) : null,
        astray = frame && this.astray?.has(part), // a foot that came down in a wrong place goes on
        rests = go && !astray && (Math.hypot(...go) < 0.12 || (this.needs && this.hands.has(part)));
      const leaves = go && !rests && (astray || go[1] > 0.1 || frame.at[3 * part + 1] > me.at[3 * part + 1] + 0.015); // it is about to leave the floor: it gives its load away
      me.jac(part, at, J);
      wishes.touch(J, rests || !go ? 0.6 : 0.1, leaves ? this.habits.gives : 1e-4);
      if (leaves) {
        wishes.wish(J, v.map((s, i) => -6 * s - d[i]), [1, 0, 1]);
        continue;
      }
      // what is leant on does not rise: a floor that pushes something away pushes no longer
      wishes.wish(J, v.map((s, i) => -(rests || i === 1 ? 15 : 6) * s - d[i]), rests || !go ? this.habits.firm : [1, this.habits.firm, 1]);
    }
  }

  up(dt, touching) {
    const { brain, way, habits } = this,
      { me, wishes, index, J } = brain,
      { list, fps } = way;
    this.t += dt;
    const i = Math.min(list.length - 1, Math.floor(this.u * fps)),
      j = Math.min(list.length - 1, i + 1),
      s = clamp(this.u * fps - i, 0, 1),
      [a, b] = [list[i], list[j]],
      mix = (k) => a[k].map((v, n) => v + s * (b[k][n] - v)),
      f = { q: mixed(me, a.q, b.q, s), v: mix('v'), at: mix('at'), vj: mix('vj'), w: mix('w'), com: mix('com'), vel: mix('vel'), R: s < 0.5 ? a.R : b.R },
      Y = new Float64Array(9);
    Y.set([Math.cos(this.yaw), 0, Math.sin(this.yaw), 0, 1, 0, -Math.sin(this.yaw), 0, Math.cos(this.yaw)]);
    const rolls = Math.hypot(...f.w.slice(0, 3)) > 0.7 && f.com[1] < 0.3, // then nothing stays where it is
      whole = rolls ? 0.02 : 1;
    // what lies where it should lie tells where the recording is
    const down = new Set(touching.map((c) => c.part));
    const legs = f.com[1] > 0.25 && [...down].some((k) => !this.hands.has(k)); // a hand that was put down elsewhere does not count then
    let [n, x, z] = [0, 0, 0];
    for (const k of down) {
      if (legs && this.hands.has(k)) continue;
      if (f.at[3 * k + 1] > 0.16 || Math.hypot(...f.vj.slice(3 * k, 3 * k + 3)) > 0.1) continue;
      const p = turned(this.yaw, f.at.slice(3 * k, 3 * k + 3));
      (n++, (x += me.at[3 * k] - p[0]), (z += me.at[3 * k + 2] - p[2]));
    }
    if (rolls) {
      const p = turned(this.yaw, f.com);
      this.off = [me.com[0] - p[0], 0, me.com[2] - p[2]];
    } else if (n) {
      const g = 1 - Math.exp(-dt / habits.soft);
      ((this.off[0] += g * (x / n - this.off[0])), (this.off[2] += g * (z / n - this.off[2])));
    }
    const place = (p) => turned(this.yaw, p).map((v, q) => v + this.off[q]),
      rate = this.rate ?? 0,
      ease = clamp(this.t / 1.2, 0, 1); // from how it lies to where the recording begins
    // which way it goes on, and how far the body is behind on it
    const on = list[Math.min(list.length - 1, i + 12)],
      way2 = turned(this.yaw, on.com.map((v, q) => (q === 1 ? 0 : v - f.com[q]))),
      far = Math.hypot(...way2),
      to0 = place(f.com),
      behind = far > 0.02 ? ((to0[0] - me.com[0]) * way2[0] + (to0[2] - me.com[2]) * way2[2]) / far : 0;
    const free = list[Math.min(list.length - 1, i + 8)]; // half a second on
    this.needs = behind > 0.03 && [...this.hands].every((k) => free.at[3 * k + 1] > 0.15); // then hands press on, though they should have gone already
    this.astray = new Map();
    for (const name of rolls ? [] : ENDS) {
      const k = index[name],
        hand = name[0] === 'h';
      if (!down.has(k) || name[0] === 's' || f.com[1] < (hand ? 0.33 : 0.45)) continue;
      // one hand at a time, and only if it shall lean there
      if (hand && (f.at[3 * k + 1] > 0.06 || this.needs || !down.has(index[name === 'hand_l' ? 'hand_r' : 'hand_l']) || this.astray.size)) continue;
      const p = place(f.at.slice(3 * k, 3 * k + 3)),
        miss = Math.hypot(p[0] - me.at[3 * k], p[2] - me.at[3 * k + 2]);
      if (miss > 0.07) this.astray.set(k, Math.min(0.07, 0.8 * miss));
    }
    wishes.begin();
    this.touches(touching, rolls ? null : f);
    const com = place(f.com),
      area = hull(touching.map((c) => [c.at[0], c.at[2]]));
    if (area.length > 2) [com[0], com[2]] = inside(area, [com[0], com[2]], 0.03); // it can only stay above what carries
    const
      vel = turned(this.yaw, f.vel).map((v) => v * rate),
      e = com.map((v, q) => v - me.com[q]),
      { middle, line, whirl, curl } = me;
    const pace = Math.sqrt(G / Math.max(0.25, me.com[1])),
      goes = [0, 2].map((q) => me.com[q] + me.vel[q] / pace),
      push = [0, 1].map((q) => goes[q] + habits.lead * (goes[q] - com[2 * q] - vel[2 * q] / pace)),
      from = area.length > 2 ? inside(area, push, 0.01) : push,
      go = [pace * pace * (me.com[0] - from[0]), clamp(45 * e[1], -5, 5) + 11 * (vel[1] - me.vel[1]), pace * pace * (me.com[2] - from[1])];
    wishes.wish(middle, go.map((v, q) => clamp(v, -6, 6) - line[q]), habits.com * ease * whole);
    wishes.wish(whirl, [0, 1, 2].map((q) => -3 * me.spin[q] - curl[q]), 0.02 * whole);
    const T = new Float64Array(9);
    let tilt = 0;
    for (const [name, w] of [['hips', habits.hips], ['chest', habits.hips], ['head', 1]]) {
      const k = index[name],
        R = f.R.subarray ? f.R.subarray(9 * k, 9 * k + 9) : f.R.slice(9 * k, 9 * k + 9);
      for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) T[3 * r + c] = Y[3 * r] * R[c] + Y[3 * r + 1] * R[3 + c] + Y[3 * r + 2] * R[6 + c];
      brain.turnTo(k, T, 60 * ease, 14, w * ease);
      if (name === 'hips') tilt = Math.hypot(...between(T, 0, me.R, 9 * k));
    }
    let late = 0; // metres that a foot or a hand on its way is behind
    for (const name of ENDS) {
      if (this.needs && name[0] === 'h' && down.has(index[name])) continue;
      const k = index[name];
      if (name[0] === 's' && f.at[3 * k + 1] > 0.08) continue; // only a knee that is leant on has its place
      const p = [0, 1, 2].map((q) => me.at[3 * k + q]),
        to = place(f.at.slice(3 * k, 3 * k + 3)),
        go = turned(this.yaw, f.vj.slice(3 * k, 3 * k + 3)),
        v = me.speed(k, p),
        d = me.drift(k, p);
      const air = name[0] === 'f' && !down.has(k),
        most = air ? 30 : 12;
      if (name[0] === 'f' || (name[0] === 'h' && f.at[3 * k + 1] < 0.12 && f.com[1] > 0.3)) late = Math.max(late, Math.hypot(...to.map((g, q) => g - p[q])));
      to[1] += this.astray.get(k) || 0;
      me.jac(k, p, J);
      wishes.wish(J, to.map((g, q) => clamp((air ? 250 : 80) * (g - p[q]), -most, most) + (air ? 30 : 16) * (go[q] * rate - v[q]) - d[q]), habits.ends * (air ? 5 : 1) * ease * whole);
      if (name[0] === 'f') {
        const R = f.R.slice(9 * k, 9 * k + 9);
        for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) T[3 * r + c] = Y[3 * r] * R[c] + Y[3 * r + 1] * R[3 + c] + Y[3 * r + 2] * R[6 + c];
        brain.turnTo(k, T, air ? 350 : 150, air ? 35 : 22, 10 * ease);
      }
    }
    brain.posture(f.q, habits.bend, 1.8 * Math.sqrt(habits.bend), habits.limbs, f.v.map((v) => v * rate));
    // on with it, as fast as the body follows
    // being ahead is no reason to wait
    const lag = (behind < 0 ? Math.hypot(...e.map((v, q) => v - (behind * way2[q]) / far)) : Math.hypot(...e)) + (this.needs && [...down].some((k) => this.hands.has(k)) ? 3 * behind : 0) + 0.12 * tilt + 0.4 * Math.max(0, late - 0.05),
      goal = this.t < 1 ? 0 : clamp(1.5 - lag / habits.patient, 0.12, 1) + (f.com[1] > 0.45 ? clamp(habits.hurry * (-behind - 0.01), 0, 0.8) : 0);
    this.rate = rate + (goal - rate) * (1 - Math.exp(-dt / 0.1));
    this.lag = lag;
    this.u += dt * this.rate;
    this.stuck = lag > 0.4 && this.t > 1.5 ? this.stuck + dt : 0;
    const over = this.u * fps >= list.length - 1;
    if (this.stands(touching, f) || over) return (brain.takes(), null);
    if (this.stuck > 0.5) {
      brain.mode = 'fall';
      this.falls();
    }
    return wishes.answer(me.M, me.h, brain.limits);
  }

  // nothing but feet on the floor, one of them flat and the weight nearly above it: from here balance can do it
  stands(touching) {
    const { brain } = this,
      { feet, me, pace } = brain,
      own = new Set(feet.map((f) => f.part));
    if (!touching.length || touching.some((c) => !own.has(c.part)) || me.com[1] < 0.88 * brain.high || me.R[9 * brain.index.chest + 4] < 0.85) return false;
    const near = Math.min(...feet.filter((f) => Math.max(...f.at.map((p) => p[1])) < 0.05).map((f) => Math.hypot(me.com[0] + me.vel[0] / pace - f.middle[0], me.com[2] + me.vel[2] / pace - f.middle[2])));
    return near < 0.1;
  }
}

export function mixed(me, a, b, s) {
  const q = Float64Array.from(a, (v, i) => v + s * (b[i] - v)),
    turn = (o) => {
      const same = a[o] * b[o] + a[o + 1] * b[o + 1] + a[o + 2] * b[o + 2] + a[o + 3] * b[o + 3] < 0 ? -1 : 1;
      for (let i = 0; i < 4; i++) q[o + i] = a[o + i] + s * (same * b[o + i] - a[o + i]);
      const l = Math.hypot(q[o], q[o + 1], q[o + 2], q[o + 3]);
      for (let i = 0; i < 4; i++) q[o + i] /= l;
    };
  turn(3);
  for (const r of me.order) if (r.ball) turn(r.q);
  return q;
}
