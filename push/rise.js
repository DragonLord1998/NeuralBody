// Falling, lying and getting up again. The brain hands over to this when standing is lost, and takes over again when both feet carry.
// The way up goes over hands and knees, kneeling upright and one knee; somebody who lies on the back or a side rolls over first. up.json holds it as poses, 15 for
// a second, drawn by tools/way.mjs so that hands, knees and feet which lean on the floor stay where they are. The poses are only what is wanted: the body gets
// there by what its muscles have and by what the floor pushes back. It waits where it lags behind, and hurries where it falls ahead.
import { hull, inside, margin } from './floor.js';
import { about, between, chain, G, quat, quatOf } from './model.js';

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const ENDS = ['foot_l', 'foot_r', 'hand_l', 'hand_r', 'shin_l', 'shin_r']; // a shin begins at the knee

const FPS = 15,
  LOW = 0.38, // metres: with its weight below that it is on hands and knees, and may be further off
  FIRM = { spine: 160, chest: 160, neck: 22, head: 5, upper: 45, forearm: 22, hand: 5, thigh: 130, shin: 70, foot: 22 };

// How it goes about it: found by trying, as HABITS in brain.js
export const RISE = { com: 300, hips: 32, ends: 4, limbs: 0.4, bend: 87, lead: 1, patient: 0.15, soft: 0.5, firm: 10000, gives: 0.02, low: 2.2, draws: 5, hurry: 30, near: 0.03, swing: 0.06, trunk: 1 };

// How it gets onto its belly: poses one after the other, [the side below, the side above]. The last one is where the way up begins
export const OVER = [
  { t: 0.377, firm: 0.893, hold: 0.284, hip: [0.328, 0.756], knee: [0.114, 1.596], ahead: [1.412, 0.984], arm: [0.862, 0], elbow: [0.371, 0.541], twirl: 0.415, lean: -0.041, neck: -0.063, out: [0.211, 0.064] },
  { t: 0.393, firm: 1.364, hold: 0.683, hip: [0.186, 1.664], knee: [0.605, 1.218], ahead: [2.513, 1.205], arm: [0.184, 0], elbow: [0.317, 0.328], twirl: -0.739, lean: 0.035, neck: -0.167, out: [0.303, -0.271] },
  { t: 0.58, firm: 1.519, hold: 0.385, hip: [-0.2, 1.182], knee: [0.05, 0.97], ahead: [1.686, 1.378], arm: [0.292, 0.481], elbow: [0.71, 0.788], twirl: -0.099, lean: 0.045, neck: -0.146, out: [0.04, 0.143] },
  { t: 0.6, firm: 1.2, hold: 0.6, hip: [0.1, 0.2], knee: [0.2, 0.3], ahead: [0.3, 0.3], arm: [1.2, 1.2], elbow: [1.6, 1.6], twirl: 0, lean: -0.2, neck: -0.3, out: [0.05, 0.05] },
  { t: 0.6, firm: 1, hold: 0.8 },
];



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
    this.stages = (up.stages || [{ from: 0 }]).map((s) => ({ ...RISE, ...s })); // habits, each from its second of the way on
    this.stays = !!up.stays; // on the floor, until somebody begins again
    this.learn(up);
    this.over = up.over || OVER;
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
    this.gathers = false;
    this.tries = 0;
  }

  /** standing is lost */
  falls() {
    const { me, index } = this.brain;
    this.gathers = false;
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
    if (this.gathers) return this.gather(dt) || wishes.answer(me.M, me.h, brain.limits);
    if (this.slow > 0.3 && this.t > 1 && !this.stays) ((this.gathers = true), (this.goal = null));
    const answer = wishes.answer(me.M, me.h, brain.limits);
    // whoever stays down lets go bit by bit
    if (this.stays) answer.torque.forEach((v, i) => (answer.torque[i] = v * clamp(2 - this.t, 0, 1)));
    return answer;
  }

  /** Joints go where a pose has them, each by itself, whatever the floor does: how somebody who lies there sorts arms and legs. firm: how hard, hold: how much of their weight limbs carry themselves */
  sorts(q, firm = 1, hold = 0) {
    const { brain } = this,
      { me } = brain,
      torque = new Float64Array(me.nv),
      [want, is] = [new Float64Array(9), new Float64Array(9)];
    for (const { part, q: a, v: b, ball, many } of me.order) {
      if (!many) continue;
      const k = firm * FIRM[brain.body.parts[part].name.split('_')[0]];
      let off;
      if (ball) {
        (quat(q, a, want, 0), quat(brain.at, a, is, 0));
        const e = between(want, 0, is, 0);
        off = [0, 1, 2].map((j) => is[j] * e[0] + is[3 + j] * e[1] + is[6 + j] * e[2]);
      } else off = Array.from({ length: many }, (_, j) => q[a + j] - brain.at[a + j]);
      off.forEach((e, j) => (torque[b + j] = k * clamp(e, -0.7, 0.7) - 0.12 * k * brain.vel[b + j] + hold * me.h[b + j]));
    }
    // nobody asks a joint for more than its muscles have
    for (const { of, by, low, high } of brain.limits || []) {
      let [t, l] = [0, 0];
      of.forEach((j, n) => ((t += by[n] * torque[j]), (l += by[n] * by[n])));
      const over = t - clamp(t, 0.8 * low, 0.8 * high);
      if (over) of.forEach((j, n) => (torque[j] -= (over * by[n]) / Math.max(l, 0.1)));
    }
    return { torque, a: new Float64Array(me.nv) };
  }

  /** on the floor, before the way up: whoever does not lie on the belly rolls onto it, and arms and legs come to where the way begins */
  gather(dt) {
    const { brain, ways } = this,
      { over } = this,
      { me, index } = brain,
      first = ways.belly.list[0].q,
      face = me.R[9 * index.hips + 5]; // how far the front of the hips looks up
    brain.wishes.begin();
    brain.stiff = 0.03;
    if (!this.goal) {
      // over the side that lies lower already
      this.low = me.R[9 * index.hips + 3] < 0 ? 0 : 1;
      this.goal = this.from = brain.at.slice();
      this.key = face < -0.8 ? this.over.length - 1 : 0;
      this.t = 0;
    }
    const { key } = this,
      k = over[key],
      s = clamp(this.t / k.t, 0, 1),
      last = key === over.length - 1,
      to = last ? first : this.sided(k);
    this.goal = mixed(me, this.from, to, clamp(s / 0.8, 0, 1));
    if (s >= 1 && !last) ((this.t = 0), this.key++, (this.from = this.goal));
    if (last && s >= 1) {
      const far = (this.far = this.apart(first));
      if (face < -0.85 && far < 0.45) return (this.starts(), null);
      if (this.t > k.t + 1) this.goal = null; // once more
      return this.sorts(this.goal || first, k.firm, k.hold);
    }
    return this.sorts(this.goal, k.firm, k.hold);
  }

  // how far the joint of an arm or a leg that is worst is away from a pose
  apart(pose) {
    const { me, at, body } = this.brain,
      [a, b] = [new Float64Array(9), new Float64Array(9)];
    let far = 0;
    for (const { part, q, ball, many } of me.order)
      if (!/_/.test(body.parts[part].name)) continue;
      else if (ball) (quat(pose, q, a, 0), quat(at, q, b, 0), (far = Math.max(far, Math.hypot(...between(a, 0, b, 0)))));
      else for (let j = 0; j < many; j++) far = Math.max(far, Math.abs(pose[q + j] - at[q + j]));
    return far;
  }

  // a pose said for the limbs [below, above], for somebody who lies on the left or on the right
  sided(k) {
    const m = this.low ? -1 : 1;
    return this.brain.pose(Object.fromEntries(Object.entries(k).map(([n, v]) => [n, Array.isArray(v) ? (this.low ? [v[1], v[0]] : v) : n === 'twirl' ? m * v : v])));
  }

  /** its habits now */
  get habits() {
    return this.stages.findLast((s) => s.from <= this.u) || this.stages[0];
  }

  /** the way up as recorded, from second `u` of the one from the belly, or from where it lies */
  starts(u = null) {
    const { brain, ways } = this,
      { me, index } = brain,
      up = me.R[9 * index.hips + 5]; // how far the front of the hips looks up
    // over the side that lies lower already; on its side somebody has only half the way to go
    const side = me.R[9 * index.hips + 3]; // how far the left of the hips looks up
    this.name = up < 0 || u !== null ? 'belly' : side < 0 ? 'left' : 'right';
    this.way = ways[this.name];
    // where in the recording somebody lies as much on the side as now
    this.u = u || 0;
    if (this.name !== 'belly' && up < 0.6) this.u = Math.max(0, this.way.list.findIndex((f) => f.R[9 * index.hips + 5] < up)) / this.way.fps;
    this.t = 0;
    this.stuck = 0;
    this.tries++;
    this.first = this.way.list[Math.round(this.u * this.way.fps)];
    // the recording is turned and moved to where the body lies
    const looks = (R) => Math.atan2(R[9 * index.hips + 2], R[9 * index.hips + 8]),
      a = u === null ? this.along(me.R) : looks(me.R),
      b = u === null ? this.along(this.first.R) : looks(this.first.R);
    this.yaw = wrap(a - b);
    const c = turned(this.yaw, this.first.com);
    this.off = [me.com[0] - c[0], 0, me.com[2] - c[2]];
    this.gathers = false;
    brain.mode = 'up';
    brain.stiff = 0.02;
  }

  // which way somebody lies: from the hips to the chest
  along(R) {
    const o = 9 * this.brain.index.hips;
    return Math.atan2(R[o + 1], R[o + 7]);
  }

  // two places of a part say as much as five: the first one, and the one farthest from it
  few(touching) {
    const parts = new Map();
    for (const c of touching) {
      const p = parts.get(c.part) || parts.set(c.part, [c, null, 0]).get(c.part),
        far = Math.hypot(c.at[0] - p[0].at[0], c.at[2] - p[0].at[2]);
      if (far > Math.max(p[2], 0.02)) ((p[1] = c), (p[2] = far));
    }
    return [...parts.values()].flatMap(([a, b]) => (b ? [a, b] : [a])).slice(0, 20);
  }

  // where a place of a part is on the way as recorded, and how fast it goes there
  spot(frame, part, at) {
    const { me } = this.brain,
      d = [0, 1, 2].map((i) => at[i] - me.at[3 * part + i]),
      o = 9 * part,
      own = [0, 1, 2].map((j) => me.R[o + j] * d[0] + me.R[o + 3 + j] * d[1] + me.R[o + 6 + j] * d[2]),
      [x, y, z] = [0, 3, 6].map((i) => frame.R[o + i] * own[0] + frame.R[o + i + 1] * own[1] + frame.R[o + i + 2] * own[2]),
      [a, b, c] = frame.w.slice(3 * part, 3 * part + 3),
      v = frame.vj.slice(3 * part, 3 * part + 3);
    return { high: frame.at[3 * part + 1] + y, go: [v[0] + b * z - c * y, v[1] + c * x - a * z, v[2] + a * y - b * x] };
  }

  // places on the floor. Those that the recording leaves where they are, stay
  touches(touching, frame) {
    const { me, wishes, J } = this.brain;
    for (const { part, at } of this.few(touching)) {
      const v = me.speed(part, at),
        d = me.drift(part, at),
        // what the very same place of the body does on the way as recorded: toes stay where they are while the heel rises
        spot = frame && this.u > (this.stages[1]?.from ?? Infinity) ? this.spot(frame, part, at) : null,
        go = spot ? spot.go : frame ? [0, 1, 2].map((i) => frame.vj[3 * part + i]) : null,
        astray = frame && this.astray?.has(part), // a foot that came down in a wrong place goes on
        high = frame && /arm/.test(this.brain.body.parts[part].name) && frame.at[3 * part + 1] > me.at[3 * part + 1] + 0.03, // an arm that should not lie there
        rests = go && !astray && !high && (Math.hypot(...go) < 0.12 || (this.needs && this.hands.has(part)));
      const leaves = go && !rests && (astray || (spot && this.hands.has(part) && Math.hypot(go[0], go[2]) > 0.12) || go[1] > 0.1 || (spot ? spot.high > at[1] + 0.03 : frame.at[3 * part + 1] > me.at[3 * part + 1] + 0.015)); // it is about to leave the floor: it gives its load away
      me.jac(part, at, J);
      if (leaves && spot && this.hands.has(part)) continue; // a hand on its way to the next place carries nothing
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
    const { brain, way } = this,
      habits = this.habits,
      { me, wishes, index, J } = brain,
      { list, fps } = way;
    this.t += dt;
    // once on hands and knees she tenses as in standing, no longer as on the floor
    if (this.u > (this.stages[1]?.from ?? 0)) brain.stiff += (brain.habits.stiff - brain.stiff) * (1 - Math.exp(-dt / 0.2));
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
      // upright, the hold that carries the most counts the most: the weight has to come above where that knee or foot really is
      const near = f.com[1] > 0.45 ? 1 / (habits.near ** 2 + (f.at[3 * k] - f.com[0]) ** 2 + (f.at[3 * k + 2] - f.com[2]) ** 2) : 1;
      ((n += near), (x += near * (me.at[3 * k] - p[0])), (z += near * (me.at[3 * k + 2] - p[2])));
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
    // low down, with the weight back over the shins, the hands are free, and there is time to put them where they shall lean
    const sits = !rolls && f.com[1] < 0.34 && f.com[2] < Math.min(f.at[3 * index.shin_l + 2], f.at[3 * index.shin_r + 2]) - 0.02;
    this.astray = new Map();
    // a hand is only put right while both legs carry, and then the legs wait for it
    const treads = [f, list[Math.min(list.length - 1, i + 3)]].some((g) => ENDS.some((name) => name[0] === 'f' && Math.hypot(...g.vj.slice(3 * index[name], 3 * index[name] + 3)) > 0.12));
    for (const name of rolls ? [] : ENDS) {
      const k = index[name],
        hand = name[0] === 'h';
      if (!down.has(k) || name[0] === 's' || f.com[1] < (hand ? (sits ? 0 : 0.27) : 0.45)) continue;
      // one hand at a time, and only if it shall lean there
      if (hand && !sits && (treads || this.draws || f.at[3 * k + 1] > 0.06 || this.needs || !down.has(index[name === 'hand_l' ? 'hand_r' : 'hand_l']) || this.astray.size)) continue;
      const other = index[name === 'hand_l' ? 'hand_r' : 'hand_l'];
      if (hand && !sits && [0, 3, 6].some((n) => Math.hypot(...list[Math.min(list.length - 1, i + n)].vj.slice(3 * other, 3 * other + 3)) > 0.12)) continue; // the other one is about to go
      const p = place(f.at.slice(3 * k, 3 * k + 3)),
        miss = Math.hypot(p[0] - me.at[3 * k], p[2] - me.at[3 * k + 2]);
      if (miss > 0.07) this.astray.set(k, Math.min(0.07, 0.8 * miss));
    }
    // kneeling with the toes tucked under: a foot that is not there yet is lifted there, and she waits for it
    const tucked = this.tucking || new Set(); // a foot once begun is brought all the way
    this.tucking = new Set();
    if (!rolls && this.u > (this.stages[2]?.from ?? Infinity) + 0.05 && this.u < (this.stages[3]?.from ?? 0) && f.at[3 * index.shin_l + 1] < 0.08)
      for (const s of tucked.has(index.foot_r) && !tucked.has(index.foot_l) ? 'rl' : 'lr') {
        if (this.tucking.size) break; // one after the other: the rest of her stays where it is
        const k = index[`foot_${s}`],
          p = place(f.at.slice(3 * k, 3 * k + 3)),
          turn = Math.abs(f.q[me.row[k].q] - brain.at[me.row[k].q]);
        const most = tucked.has(k) ? 0.6 : 1;
        if (Math.hypot(...p.map((v, q) => v - me.at[3 * k + q])) > 0.05 || turn > 0.35 * most) (this.tucking.add(k), this.astray.set(k, turn > 0.35 * most ? 0.05 : 0.01));
      }
    // low on the floor a knee that is not where it should be is drawn up along the floor with its whole leg, one leg after the other
    this.draws = null;
    if (!rolls && !sits && (f.com[1] < 0.33 || (f.com[1] < 0.4 && [...down].filter((k) => this.hands.has(k)).length > 1))) {
      const miss = ['l', 'r'].map((s) => {
        const k = index[`shin_${s}`],
          p = place(f.at.slice(3 * k, 3 * k + 3));
        return f.at[3 * k + 1] < 0.08 ? Math.hypot(p[0] - me.at[3 * k], p[2] - me.at[3 * k + 2]) : 0;
      });
      const s = this.drew !== null && this.drew !== undefined && miss[this.drew] > 0.03 ? this.drew : miss[0] > miss[1] ? 0 : 1;
      this.drew = miss[s] > (s === this.drew ? 0.03 : f.com[1] > 0.3 && this.u > (this.stages[1]?.from ?? Infinity) - 3 ? 0.045 : 0.07) ? s : null;
      if (this.drew !== null) {
        this.draws = 'lr'[s];
        for (const part of ['thigh', 'shin', 'foot']) this.astray.set(index[`${part}_${this.draws}`], 0.03);
      }
    } else this.drew = null;
    wishes.begin();
    this.touches(touching, rolls ? null : f);
    const com = place(f.com),
      // on its toes it can rock back as far as its heels: they come down then
      heels = this.u > (this.stages[2]?.from ?? Infinity) ? brain.soles.filter((o) => down.has(o.part)).flatMap(({ part, corners }) => corners.slice(0, 2).map((c) => me.point(part, c))) : [],
      area = hull([...touching.map((c) => c.at), ...heels].map((p) => [p[0], p[2]]));
    if (area.length > 2 && (f.com[1] > LOW || rolls)) [com[0], com[2]] = inside(area, [com[0], com[2]], 0.03); // it can only stay above what carries
    const vel = turned(this.yaw, f.vel).map((v) => v * rate),
      e = com.map((v, q) => v - me.com[q]),
      { middle, line, whirl, curl } = me;
    const pace = Math.sqrt(G / Math.max(0.25, me.com[1])),
      goes = [0, 2].map((q) => me.com[q] + me.vel[q] / pace),
      push = [0, 1].map((q) => goes[q] + habits.lead * (goes[q] - com[2 * q] - vel[2 * q] / pace)),
      edge = area.length > 2 ? inside(area, push, 0.01) : push,
      past = Math.hypot(push[0] - edge[0], push[1] - edge[1]),
      more = f.com[1] > 0.45 && past > 0 ? Math.min(1, habits.swing / past) : 0, // beyond the edge the trunk has to swing for it
      from = edge.map((v, q) => v + more * (push[q] - v)),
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
      if (name === 'hips' || (name === 'chest' && f.com[1] < 0.4)) tilt = Math.max(tilt, Math.hypot(...between(T, 0, me.R, 9 * k)));
    }
    const walks = this.u > (this.stages[1]?.from ?? Infinity) && [...this.hands].some((k) => f.at[3 * k + 1] < 0.12); // on hands and feet
    let late = 0; // metres that a foot or a hand on its way is behind
    for (const name of ENDS) {
      if (this.needs && name[0] === 'h' && down.has(index[name])) continue;
      const k = index[name];
      // on hands and knees a foot goes forward beside the hands: its whole leg has to be lifted there
      const strides = f.com[1] < 0.42 && !rolls && name[0] !== 'h' && f.at[3 * index[`foot_${name.at(-1)}`] + 1] > 0.12 && f.at[3 * index[`shin_${name.at(-1)}`] + 1] > 0.12;
      const steps = strides ? name[0] === 's' : name[0] === 's' && f.com[1] > 0.33 && (f.at[3 * k + 1] > 0.07 || !down.has(k)) && f.at[3 * k + 1] < 0.2; // a knee on its way to another place
      if (name[0] === 's' && f.at[3 * k + 1] > 0.08 && !steps) continue; // only a knee that is leant on has its place
      const p = [0, 1, 2].map((q) => me.at[3 * k + q]),
        to = place(f.at.slice(3 * k, 3 * k + 3)),
        go = turned(this.yaw, f.vj.slice(3 * k, 3 * k + 3)),
        v = me.speed(k, p),
        d = me.drift(k, p);
      // a foot that comes down in front of the body
      const swings = name[0] === 'f' && !down.has(k) && this.u > (this.stages[3]?.from ?? Infinity) + 1.2 && f.com[1] < 0.6 && f.at[3 * k + 1] < 0.16,
        tucks = this.tucking.has(k) || swings;
      const air = tucks || strides || (name[0] === 'f' && !down.has(k) && this.draws !== name[5]) || (name[0] === 's' && (this.draws === name[5] || steps)) || (name[0] === 'h' && (f.com[1] < 0.4 || walks) && f.at[3 * k + 1] < 0.15 && (!down.has(k) || this.astray.has(k) || f.at[3 * k + 1] > 0.045)),
        most = swings ? 40 : tucks ? 60 : air ? 30 : 12;
      if (name[0] === 'f' || strides || (name[0] === 'h' && sits) || (name[0] === 'h' && f.at[3 * k + 1] < 0.12 && f.com[1] > 0.3)) late = Math.max(late, Math.hypot(...to.map((g, q) => g - p[q])));
      to[1] += this.astray.get(k) || 0;
      // a foot that should stand there, but hangs above the floor, reaches for it
      if (name[0] === 'f' && !down.has(k) && f.com[1] > 0.55 && Math.hypot(...f.vj.slice(3 * k, 3 * k + 3)) < 0.25) to[1] -= 0.04;
      me.jac(k, p, J);
      wishes.wish(J, to.map((g, q) => clamp((swings ? 400 : tucks ? 800 : air ? 250 : 80) * (g - p[q]), -most, most) + (air ? 30 : 16) * (go[q] * rate - v[q]) - d[q]), habits.ends * (swings ? 15 : tucks ? 50 : air ? (name[0] === 's' ? habits.draws : 5) : 1) * ease * whole);
      if (name[0] === 'f') {
        const R = f.R.slice(9 * k, 9 * k + 9);
        for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) T[3 * r + c] = Y[3 * r] * R[c] + Y[3 * r + 1] * R[3 + c] + Y[3 * r + 2] * R[6 + c];
        brain.turnTo(k, T, swings ? 350 : tucks ? 1200 : air ? 350 : 150, air ? 35 : 22, 10 * ease);
      }
    }
    const folds = this.u > (this.stages[2]?.from ?? Infinity) + 1.5 && f.com[1] < 0.45;
    brain.posture(f.q, habits.bend, 1.8 * Math.sqrt(habits.bend), habits.limbs * (folds ? habits.trunk : 1), f.v.map((v) => v * rate));
    // on with it, as fast as the body follows
    // being ahead is no reason to wait
    const lag = (behind < 0 ? Math.hypot(...e.map((v, q) => v - (behind * way2[q]) / far)) : Math.hypot(...e)) + (this.needs && [...down].some((k) => this.hands.has(k)) ? 3 * behind : 0) + 0.12 * tilt + 0.4 * Math.max(0, late - 0.05);
    let goal = this.t < 1 || (this.tucking.size && this.u > this.stages[2].from + 0.6) || (!sits && this.u > (this.stages[1]?.from ?? 0) && [...this.astray.keys()].some((k) => this.hands.has(k))) ? 0 : clamp(1.5 - lag / (habits.patient * (sits ? 0.5 : f.com[1] < LOW ? habits.low : 1)), f.com[1] < LOW ? 0.02 : 0.12, 1) + (f.com[1] > 0.45 ? clamp(habits.hurry * (-behind - 0.01), 0, 0.8) : 0);
    // a new part of the way begins only from where it was practised from: until then she waits
    const gate = this.stages.find((s) => s.from > 1 && this.u < s.from && this.u + 0.08 > s.from);
    if (gate && this.t > 1 && lag > 0.2) goal = 0;
    this.rate = rate + (goal - rate) * (1 - Math.exp(-dt / 0.1));
    this.lag = lag;
    this.beside = Math.hypot(...e) + 0.15 * Math.max(0, Math.hypot(...me.vel.map((v, q) => v - vel[q])) - 0.3); // how far off the way she is, ahead of it too
    this.u += dt * this.rate;
    // three seconds without getting on: it lies down and begins again
    if (this.u > (this.mark?.u ?? -1) + 0.15 || this.u < (this.mark?.u ?? 0) - 0.1) this.mark = { u: this.u, t: this.t };
    const hangs = this.t - this.mark.t > (sits ? 6 : 3);
    this.stuck = lag > (f.com[1] < LOW ? 0.8 : 0.4) && this.t > 1.5 ? this.stuck + dt : 0;
    const over = this.u * fps >= list.length - 1;
    if (this.stands(touching, f) || over) return (brain.takes(), null);
    if (this.stuck > 0.5 || hangs) {
      this.mark = null;
      brain.mode = 'fall';
      this.falls();
    }
    return wishes.answer(me.M, me.h, brain.limits, brain.stops(true));
  }

  // nothing but feet on the floor, one of them flat and the weight nearly above it: from here balance can do it
  stands(touching) {
    const { brain } = this,
      { feet, me, pace } = brain,
      own = new Set(feet.map((f) => f.part));
    if (!touching.length || touching.some((c) => !own.has(c.part)) || me.com[1] < 0.8 * brain.high || me.R[9 * brain.index.chest + 4] < 0.85) return false;
    const room = margin(hull(touching.map((c) => [c.at[0], c.at[2]])), [me.com[0] + me.vel[0] / pace, me.com[2] + me.vel[2] / pace]);
    if (room > 0 && feet.every((f) => touching.some((c) => c.part === f.part))) return true;
    // up, but falling out of the feet: that takes a step, and standing knows how
    if (room < -0.02 && this.beside > 0.12 && me.com[1] > 0.88 * brain.high) return true;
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
