// Makes the way up from the belly (up.json): what stays on the floor stays in its place, and the rest of the body is found for each moment from where hips,
// chest and weight should be.   node tools/way.mjs [tell]
import { readFile, writeFile } from 'node:fs/promises';
import { isMainThread } from 'node:worker_threads';
import { JOINTS, kind } from '../body.js';
import { hull, margin } from '../floor.js';
import { about, between, chain, quat, quatOf, solve } from '../model.js';
import { mixed } from '../rise.js';
import { Wishes } from '../solver.js';
import { worldWith } from './alex.mjs';

export const FPS = 15;
const X = [1, 0, 0],
  Z = [0, 0, 1],
  mid = (a, b) => a.map((v, i) => (v + b[i]) / 2);

/** q moved by d, as a speed for one second */
function moved(me, q, d) {
  const out = Float64Array.from(q),
    turn = (o, x, y, z) => {
      const a = Math.hypot(x, y, z),
        [A, B, C] = [new Float64Array(9), new Float64Array(9), new Float64Array(9)];
      if (a < 1e-12) return;
      quat(q, o, A, 0);
      about([x / a, y / a, z / a], a, B);
      chain(A, 0, B, 0, C, 0);
      out.set(quatOf(C), o);
    };
  for (let i = 0; i < 3; i++) out[i] += d[i];
  turn(3, d[3], d[4], d[5]);
  for (const r of me.order)
    if (r.ball) turn(r.q, d[r.v], d[r.v + 1], d[r.v + 2]);
    else for (let j = 0; j < r.many; j++) out[r.q + j] += d[r.v + j];
  return out;
}

/** places by name, each on a part */
export function places(brain) {
  const I = brain.index,
    all = {};
  brain.soles.forEach(({ part, corners: [a, b, c, d] }, s) => {
    all[`heel_${'lr'[s]}`] = { part, at: mid(a, b) };
    all[`toe_${'lr'[s]}`] = { part, at: mid(c, d) };
    all[`rim_${'lr'[s]}`] = { part, at: c }; // level with the toes the foot stands on its whole ball
  });
  for (const [s, m] of [['l', 1], ['r', -1]]) {
    all[`knee_${s}`] = { part: I[`shin_${s}`], at: [0, 0, 0] };
    all[`wrist_${s}`] = { part: I[`hand_${s}`], at: [m * 0.035, -0.01, 0] };
    all[`palm_${s}`] = { part: I[`hand_${s}`], at: [m * 0.09, -0.01, 0] };
    all[`edge_${s}`] = { part: I[`hand_${s}`], at: [m * 0.06, -0.01, 0.06] }; // beside the thumb: level with the palm the whole hand lies flat
    all[`elbow_${s}`] = { part: I[`forearm_${s}`], at: [0, 0, 0] };
  }
  all.hips = { part: 0, at: [0, 0, 0] };
  return all;
}

// limbs that must not go through each other: [part, from, to, how thick], from and to as shares of the way to the next joint. As in `shapes` of ../body.js
const LIMBS = { upper_arm: ['forearm', 0.036], forearm: ['hand', 0.03], hand: [null, 0.02], thigh: ['shin', 0.066], shin: ['foot', 0.048], head: [null, 0.085] };
function solid(brain) {
  const { parts } = brain.body,
    I = brain.index,
    bar = (k, s) => {
      const [next, r] = LIMBS[k],
        name = k === 'head' ? k : `${k}_${s}`,
        at = parts[I[name]].at,
        to = next ? parts[I[`${next}_${s}`]].at.map((v, i) => v - at[i]) : k === 'head' ? [0, 0.1, 0.02] : [(s === 'l' ? 1 : -1) * 0.08, 0, 0];
      return { part: I[name], a: [0, 0, 0], b: to, r };
    };
  const both = (these, those) => these.flatMap((a) => those.map((b) => ({ arm: bar(a, 'r'), leg: bar(b, 'l'), out: 1 }))); // left of each other
  return [
    ...[...'lr'].flatMap((s) => ['thigh', 'shin'].flatMap((leg) => [...['upper_arm', 'forearm', 'hand'].map((arm) => ({ arm: bar(arm, s), leg: bar(leg, s), out: s === 'l' ? 1 : -1 })), { arm: bar('head'), leg: bar(leg, s), out: s === 'l' ? 1 : -1 }])),
    ...both(['thigh', 'shin'], ['thigh', 'shin']),
    ...both(['upper_arm', 'forearm', 'hand'], ['upper_arm', 'forearm', 'hand']),
  ];
}
// where two bars come closest: shares of their lengths
function closest(a, b, c, d) {
  const u = b.map((v, i) => v - a[i]),
    v = d.map((x, i) => x - c[i]),
    w = a.map((x, i) => x - c[i]),
    dot = (x, y) => x[0] * y[0] + x[1] * y[1] + x[2] * y[2],
    [uu, uv, vv, uw, vw] = [dot(u, u), dot(u, v), dot(v, v), dot(u, w), dot(v, w)],
    in1 = (x) => Math.max(0, Math.min(1, x)),
    s = in1((uv * vw - vv * uw) / Math.max(1e-9, uu * vv - uv * uv)),
    t = in1((uv * s + vw) / vv);
  return [in1((uv * t - uw) / uu), t];
}

/** the joints that bring `goals` about, beginning at q: { place or com: [x, y, z, weight], turns: { part: [pitch, weight, lean to the left] } }, near to `like` */
export function find(brain, all, q, goals, like, rounds = 25) {
  const me = brain.ref,
    { nv } = me,
    zero = new Float64Array(nv),
    [J, T] = [new Float64Array(3 * nv), new Float64Array(3 * nv)];
  let far = 0;
  for (let n = 0; n < rounds; n++) {
    me.set(q, zero);
    me.dynamics();
    const K = new Float64Array(nv * nv),
      g = new Float64Array(nv),
      wish = (L, e, w) => {
        for (let r = 0; r < 3; r++) {
          const k = Array.isArray(w) ? w[r] : w;
          if (!k || e[r] === null || Number.isNaN(e[r])) continue;
          for (let i = 0; i < nv; i++) {
            const a = k * L[r * nv + i];
            if (!a) continue;
            g[i] += a * e[r];
            for (let j = 0; j <= i; j++) K[nv * i + j] += a * L[r * nv + j];
          }
        }
      };
    far = 0;
    for (const [name, goal] of Object.entries(goals)) {
      if (name === 'turns' || name === 'solid' || name === 'snug' || !goal) continue;
      const [x, y, z, w = 1] = goal;
      const is = name === 'com' ? me.com : me.point(all[name].part, all[name].at),
        e = [x, y, z].map((v, i) => (v === null ? null : v - is[i]));
      if (name === 'com') wish(me.middle, e, w);
      else (me.jac(all[name].part, is, J), wish(J, e, w));
      if (w >= 30) far = Math.max(far, ...e.map(Math.abs));
    }
    for (const [name, [pitch, w, lean = 0]] of Object.entries(goals.turns || {})) {
      const k = brain.index[name],
        [R, S] = [new Float64Array(9), new Float64Array(9)];
      (about(X, pitch, R), about(Z, -lean, S), chain(S, 0, R, 0, R, 0));
      me.jac(k, [0, 1, 2].map((i) => me.at[3 * k + i]), J, T);
      wish(T, between(R, 0, me.R, 9 * k), w);
    }
    // arms between the knees, and nothing goes through anything else
    if (goals.solid)
      for (const { arm, leg, out } of (brain.solid ??= solid(brain))) {
        const [a, b, c, d] = [me.point(arm.part, arm.a), me.point(arm.part, arm.b), me.point(leg.part, leg.a), me.point(leg.part, leg.b)],
          [s, t] = closest(a, b, c, d),
          p1 = a.map((v, i) => v + s * (b[i] - v)),
          p2 = c.map((v, i) => v + t * (d[i] - v)),
          n = p2.map((v, i) => v - p1[i] + (i ? 0 : out * 0.12)), // the leg is outside
          l = Math.hypot(...n),
          is = p2.reduce((x, v, i) => x + ((v - p1[i]) * n[i]) / l, 0),
          need = arm.r + leg.r + 0.012;
        if (is >= need) continue;
        const [J1, J2] = [new Float64Array(3 * nv), new Float64Array(3 * nv)],
          row = new Float64Array(nv);
        (me.jac(arm.part, p1, J1), me.jac(leg.part, p2, J2));
        for (let i = 0; i < nv; i++) for (let q = 0; q < 3; q++) row[i] += (n[q] / l) * (J2[nv * q + i] - J1[nv * q + i]);
        for (let i = 0; i < nv; i++) {
          g[i] += 30 * row[i] * (need - is);
          for (let j = 0; j <= i; j++) K[nv * i + j] += 30 * row[i] * row[j];
        }
      }
    // near to a pose, and within what joints allow
    for (const r of me.order) {
      if (!r.many) continue;
      const p = brain.body.parts[r.part];
      if (r.ball) {
        const [A, B] = [new Float64Array(9), new Float64Array(9)];
        (quat(like, r.q, A, 0), quat(q, r.q, B, 0));
        const e = between(A, 0, B, 0);
        for (let j = 0; j < 3; j++) ((K[(nv + 1) * (r.v + j)] += 0.004), (g[r.v + j] += 0.004 * (B[j] * e[0] + B[3 + j] * e[1] + B[6 + j] * e[2])));
        const home = between([1, 0, 0, 0, 1, 0, 0, 0, 1], 0, B, 0),
          far = Math.hypot(...home),
          most = JOINTS[kind(p.name)].ball - (goals.snug && kind(p.name) === 'spine' ? 0.15 : kind(p.name) === 'thigh' ? 0.3 : kind(p.name) === 'chest' && goals.solid ? 0.4 : 0.12);
        const hard = goals.snug ? 30 : 3;
        if (far > most) for (let j = 0; j < 3; j++) ((K[(nv + 1) * (r.v + j)] += hard), (g[r.v + j] += hard * (1 - most / far) * (B[j] * home[0] + B[3 + j] * home[1] + B[6 + j] * home[2])));
      } else
        for (let j = 0; j < r.many; j++) {
          const [low, high] = p.hinges[j],
            a = q[r.q + j],
            to = a < low + 0.03 ? low + 0.03 : a > high - 0.03 ? high - 0.03 : null;
          ((K[(nv + 1) * (r.v + j)] += 0.004), (g[r.v + j] += 0.004 * (like[r.q + j] - a)));
          if (to !== null) ((K[(nv + 1) * (r.v + j)] += 3), (g[r.v + j] += 3 * (to - a)));
        }
    }
    for (let i = 0; i < nv; i++) K[(nv + 1) * i] += 1e-3;
    solve(K, g, nv);
    const most = Math.max(...g.map(Math.abs));
    q = moved(me, q, g.map((v) => v * Math.min(1, 0.3 / most)));
    if (most < 1e-4) break;
  }
  me.set(q, zero);
  return { q, far };
}

// What it goes through. t: seconds; every row says only what it changes. A number for a place: [x, y, z]. null: free
const H = 0.02, // height of wrist and palm on the floor
  KNEE = 0.05;
export const PLAN = {
  // hands beside the chest, elbows out behind
  hand: { x: 0.21, z: 0.12 },
  knee: { x: 0.12, z: -0.47 },
  feet: { x: 0.2, z: -0.89 }, // where the balls of the feet are put down, and how far out the knees are over them
  foot: { x: 0.23, z: -0.15 }, // where the right one is put down: its ball
  walk: { x: 0.2, z: 0.13, far: -0.18, near: -0.42, in: 0.15 }, // hands: under the shoulders, then between the knees, each time nearer to the feet
  ...JSON.parse(await readFile(new URL('./way.json', import.meta.url)).catch(() => '{}')).plan, // made easier by ease.mjs
};
export function plan(p = PLAN) {
  const { hand, knee, feet, foot, walk } = p,
    palm = (s, z = hand.z, h = 0, w = 60, turns = 0) => ({ [`wrist_${s}`]: [(s === 'l' ? 1 : -1) * (turns || hand.x), H + h, z, w], [`palm_${s}`]: [(s === 'l' ? 1 : -1) * (turns || hand.x), H + h - 0.004, z + 0.055, turns ? 20 : w], [`edge_${s}`]: turns && !h ? [null, H - 0.002, null, 20] : null }),
    kneel = (s, w = 60) => ({ [`knee_${s}`]: [(s === 'l' ? 1 : -1) * knee.x, KNEE, knee.z, w] }),
    lie = knee.z + 0.25, // where the hips lie
    on = 0.26, // how far the hands go on ahead, so that the chest can stay low
    wide = 0.28, // from the middle to a knee that was drawn up
    cx = 0, // the middle of who lies there
    knees = (s, x, z, h = 0) => ({ [`knee_${s}`]: [cx + (s === 'l' ? 1 : -1) * x, KNEE + h, z, 60], [`toe_${s}`]: [cx + (s === 'l' ? 1 : -1) * (0.12 + 0.6 * (x - 0.12)), 0.027 + h, z - 0.595, 30] }),
    hands = (s, on = 0, h = 0, turns = 0) => {
      const p = palm(s, lie + hand.z + on, h, 60, turns);
      for (const k in p) if (p[k]?.[0]) p[k][0] += cx;
      return p;
    },
    foot_ = (s, z, h = 0, w = 60, knee = null) => ({ [`knee_${s}`]: knee && [(s === 'l' ? 1 : -1) * knee[0], ...knee.slice(1), 10], [`toe_${s}`]: [(s === 'l' ? 1 : -1) * feet.x, h, z, w], [`rim_${s}`]: h ? null : [null, 0, null, 20] }),
    knees_ = (x) => ({ knee_l: [x, null, null, 5], knee_r: [-x, null, null, 5] }),
    sole = (s) => ({ [`heel_${s}`]: [(s === 'l' ? 1 : -1) * feet.x, 0, feet.z - 0.171, 60] }),
    toes = (z, h = 0) => ({ ...foot_('l', z, h), ...foot_('r', z, h), ...Object.fromEntries(['l', 'r'].map((s, i) => [`knee_${s}`, [(i ? -1 : 1) * wide, KNEE, knee.z, 60]])) }),
    // hands in the air
    reach = (x, y, z) => ({ wrist_l: [x, y, z, 5], wrist_r: [-x, y, z, 5], palm_l: null, palm_r: null, edge_l: null, edge_r: null }),
    free = { knee_l: null, knee_r: null },
    lies = { arm: 0.6, twist: 0.9, ahead: 0.1, elbow: 2.2, hand: -1.0, neck: -0.3, foot: 0.5, hip: 0, knee: 0.1, out: 0.05 },
    fours = { arm: 0.25, twist: 0.6, ahead: 1.4, elbow: 0.25, hand: -1.1, neck: -0.3, foot: 0, hip: 1.4, knee: 1.5, out: 0.05 },
    upright = { arm: 0.3, twist: 0.3, ahead: 0.5, elbow: 0.7, hand: 0, neck: 0, foot: -0.6, hip: 0.1, knee: 1.6, out: 0.35 },
    kneels = { arm: 0.25, twist: 0.3, ahead: 0.6, elbow: 0.7, hand: 0, neck: 0, foot: [-0.6, 0], hip: [0.1, 1.5], knee: [1.6, 1.5], out: [0.35, 0.05] },
    table = { arm: 0.15, twist: 0.4, ahead: 1.45, elbow: 0.1, hand: -1.2, neck: -0.3, foot: 0, hip: 1.4, knee: 1.5, out: 0.2 },
    bear = { arm: 0.2, twist: 0.4, ahead: 1.9, elbow: 0.3, hand: -0.9, neck: -0.2, foot: -0.4, hip: 1.9, knee: 1.5, out: 0.1 };
  const heels = { arm: 0.3, twist: 0.3, ahead: 1.2, elbow: 0.3, hand: -0.6, neck: -0.2, foot: 0, hip: 1.6, knee: 2.3, out: 0.35 },
    squat = { arm: 0.3, twist: 0.3, ahead: 1.3, elbow: 0.1, hand: -0.8, neck: -0.2, foot: -0.4, hip: 1.8, knee: 2.3, out: 0.4 };
  return [
    // one knee after the other is drawn up along the floor, wide, while chest and forearms still lie. The left one is where it will kneel on later
    { t: 0, like: lies, hips: [cx, 0.1, lie, 5], turns: { hips: [1.47, 3], chest: [1.05, 3] }, ...hands('l'), ...hands('r'), ...knees('l', 0.12, lie - 0.47), ...knees('r', 0.12, lie - 0.47) },
    { t: 0.8, like: { ...lies, hip: [0, 1.0], knee: [0.1, 1.2], out: [0.05, 0.7] }, hips: [cx + 0.02, 0.12, lie, 5], turns: { hips: [1.5, 2], chest: [1.05, 3] }, ...knees('r', wide, knee.z), ...hands('l', on / 2, 0.03), ...hands('r', on / 2, 0.03) },
    { t: 1.6, like: { ...lies, ahead: 1.2, elbow: 1.5, hip: 1.0, knee: 1.2, out: 0.7 }, hips: [cx, 0.2, lie - 0.03, 5], turns: { hips: [1.65, 2], chest: [1.45, 3] }, ...knees('l', wide, knee.z), ...hands('l', on), ...hands('r', on) },
    // the hips go up and back until it nearly sits on its heels: then the arms, too weak to push the trunk up, have nothing left to carry
    { t: 2.4, like: { ...fours, ahead: 1.8, elbow: 1.2, out: 0.5 }, hips: [cx, 0.33, lie - 0.22, 5], com: [cx, 0.22, null, 20], turns: { hips: [1.8, 2], chest: [1.9, 2] } },
    { t: 4.0, hips: [cx, 0.32, lie - 0.46, 5], com: [cx, 0.24, -0.52, 5], turns: { hips: [1.6, 2], chest: [1.75, 2] } },
    // with the weight back there the hands are free: one after the other is put where it shall lean, wherever it slipped to before
    { t: 4.35, through: true, ...hands('r', on, 0.07) },
    { t: 4.65, ...hands('r', on) },
    { t: 5.0, through: true, ...hands('l', on, 0.07) },
    { t: 5.3, ...hands('l', on) },
    // up on hands and knees, with little weight on the hands, and one knee after the other comes in under it
    { t: 6.2, like: { ...fours, ahead: 1.8, elbow: 0.4, out: 0.4 }, hips: [0.03, 0.44, null, 5], com: [0.06, null, -0.42, 5], turns: { hips: [1.4, 1], chest: [1.6, 1] } },
    // still on both knees, the hands walk back until they stand under the shoulders: a straight arm carries without muscle
    { t: 6.55, through: true, ...hands('r', (on + walk.z) / 2, 0.05, walk.x) },
    { t: 6.85, ...hands('r', walk.z, 0, walk.x) },
    { t: 7.2, like: table, hips: [0.02, 0.47, null, 5], com: [-0.05, null, -0.44, 5], turns: { hips: [1.35, 1], chest: [1.5, 1] } },
    { t: 7.55, through: true, ...hands('l', (on + walk.z) / 2, 0.05, walk.x) },
    { t: 7.85, ...hands('l', walk.z, 0, walk.x) },
    { t: 8.4, solid: true, hips: [0, 0.48, null, 5], com: [0, null, -0.44, 5], turns: { hips: [1.3, 1], chest: [1.4, 1] } },
    // with both knees and both hands on the floor the toes are tucked under
    { t: 8.8, through: true, like: { ...table, foot: 0 }, ...toes(feet.z - 0.04, 0.07) },
    { t: 9.3, ...toes(feet.z) },
    // it sits back on its heels, and the hands, free now, come to just before the knees
    { t: 10.3, like: heels, com: [0, null, -0.68, 30], hips: [null, 0.33, null, 5], turns: { hips: [0.8, 1], chest: [0.95, 1] }, ...reach(0.18, 0.28, -0.2) },
    // up onto both knees, with the toes still tucked under: that is a wide base
    { t: 11.4, holds: 0.05, like: upright, com: [0, null, -0.62, 20], hips: [null, 0.5, null, 5], turns: { hips: [0.15, 2], chest: [0.2, 2] }, wrist_l: null, wrist_r: null },
    // the weight goes over the left knee
    { t: 12.3, like: upright, com: [0.25, null, -0.64, 60], hips: [0.18, null, null, 5], turns: { hips: [0.05, 2, 0.05], chest: [0.1, 2, 0.2] } },
    // the right foot comes forward
    { t: 12.65, through: true, like: { ...kneels, arm: [0.9, 0.25], hip: [0, 0.8], knee: [1.5, 1.8] }, com: [0.26, null, -0.62, 60], turns: { hips: [-0.05, 2, 0.1], chest: [0, 2, 0.3] }, knee_r: [-0.2, 0.26, -0.26, 30], toe_r: [-0.17, 0.09, -0.8, 10], rim_r: null },
    { t: 13.05, through: true, like: { ...kneels, arm: [0.9, 0.25], hip: [0, 1.5], knee: [1.5, 1.8] }, com: [0.255, null, -0.61, 60], turns: { hips: [-0.1, 2, 0.1], chest: [0, 2, 0.25] }, knee_r: [-0.17, 0.56, -0.24, 30], toe_r: [-0.2, 0.14, -0.41, 10] },
    { t: 13.45, through: true, like: { ...kneels, arm: [0.7, 0.25] }, com: [0.24, null, -0.6, 60], knee_r: [-0.14, 0.57, -0.2, 20], toe_r: [-foot.x, 0.08, foot.z - 0.03, 20], heel_r: [-foot.x, 0.06, foot.z - 0.2, 20] },
    { t: 13.8, like: kneels, com: [0.06, null, -0.55, 20], hips: [null, 0.5, null, 5], turns: { hips: [-0.05, 2, 0], chest: [0.05, 2, 0.12] }, knee_r: null, toe_r: [-foot.x, 0, foot.z, 60], heel_r: [-foot.x, 0, foot.z - 0.171, 60] },
    // forward over the foot, and the left knee leaves
    { t: 14.8, like: kneels, com: [-0.03, null, -0.42, 20], turns: { hips: [0.2, 2], chest: [0.4, 2] } },
    { t: 15.3, like: kneels, hips: [null, 0.5, null, 5], com: [-.12, null, -.35, 40], turns: { hips: [0.4, 2], chest: [0.65, 2] } },
    { t: 16.1, like: { ...kneels, foot: [-0.5, 0], hip: [0, 1.3], knee: [1.3, 1.3], ahead: 0.5 }, hips: [null, 0.56, null, 5], com: [-.18, null, -.32, 40], turns: { hips: [0.45, 2], chest: [0.65, 2] }, knee_l: [0.22, 0.12, -0.5, 30] },
    { t: 16.9, like: { ...kneels, foot: [-0.3, 0], hip: [0, 0.8], knee: [0.8, 0.9], ahead: 0.3 }, hips: [null, 0.67, null, 5], com: [-.18, null, -.32, 40], turns: { hips: [0.4, 2], chest: [0.55, 2] }, knee_l: [0.17, 0.26, -0.5, 20] },
    { t: 17.6, like: { ...kneels, foot: [-0.1, 0], hip: [0, 0.4], knee: [0.5, 0.5], ahead: 0.2 }, hips: [null, 0.77, null, 5], com: [-0.2, null, -.32, 30], turns: { hips: [0.35, 2], chest: [0.45, 2] }, knee_l: null },
    // both feet stay until the weight is over the one in front
    { t: 18.4, like: { ...kneels, foot: [0.2, 0], hip: [0, 0.3], knee: [0.4, 0.4], ahead: 0.2 }, hips: [null, 0.84, null, 5], com: [-0.215, null, -0.29, 20], turns: { hips: [0.15, 2], chest: [0.15, 2] } },
    { t: 18.75, through: true, like: { ...kneels, foot: 0, hip: [0.4, 0.2], knee: [0.9, 0.3], ahead: 0.1 }, hips: [null, 0.95, null, 5], com: [-0.18, null, -0.24, 5], turns: { hips: [0.1, 2], chest: [0.12, 2] }, toe_l: [0.08, 0.08, foot.z - 0.35, 20], rim_l: null },
    { t: 19.1, like: {}, hips: [null, 1.01, null, 5], com: [-0.15, null, -0.25, 5], turns: { hips: [0, 2], chest: [0.03, 2] }, toe_l: [0.05, 0, foot.z, 40], heel_l: [0.05, 0, foot.z - 0.171, 40] },
    { t: 19.6, com: [-0.09, null, -0.26, 5] },
  ];
}

// What may be bred of it (learn_up.mjs): row by row the time it takes, where the weight goes, how high the hips are, how the trunk leans
const FAR = { t: 0.25, x: 0.03, z: 0.04, y: 0.02, pitch: 0.12, holds: 0.15 };
export const slotsOf = (keys) =>
  keys.flatMap((k, i) => [
    ...(i ? [{ i, is: 't' }] : []),
    ...(k.com ? [{ i, is: 'x' }, { i, is: 'z' }] : []),
    ...(k.hips && k.hips[1] !== null && i ? [{ i, is: 'y' }] : []),
    ...(k.turns ? Object.keys(k.turns).map((part) => ({ i, is: 'pitch', part })) : []),
    ...(k.holds ? [{ i, is: 'holds' }] : []),
  ]);
export function tweaked(keys, x) {
  const times = keys.map((k, i) => (i ? k.t - keys[i - 1].t : 0)),
    out = structuredClone(keys);
  slotsOf(keys).forEach(({ i, is, part }, n) => {
    const by = FAR[is] * (x?.[n] || 0),
      k = out[i];
    if (is === 't') times[i] *= 2 ** (by * 2);
    else if (is === 'x') k.com[0] += by;
    else if (is === 'z') k.com[2] += by;
    else if (is === 'y') k.hips[1] += by;
    else if (is === 'holds') k.holds = Math.min(0.95, Math.max(0.05, k.holds + by));
    else k.turns[part][0] += by;
  });
  let t = 0;
  out.forEach((k, i) => (k.t = t += times[i]));
  return out;
}

// from 0 to 1; it begins and ends at rest (0) or goes through (1)
const smooth = (s, from = 0, to = 0) => s * s * (3 - 2 * s) + from * s * (1 - s) ** 2 - to * s * s * (1 - s);
/** all moments of a plan -> [q] */
export function draw(world, keys, tell = null, begin = null, by = 1) {
  const { brain } = world,
    all = places(brain),
    me = brain.ref,
    names = [...new Set(keys.flatMap((k) => Object.keys(k)))].filter((k) => all[k] || k === 'com'),
    full = []; // each row holds what it does not say
  for (const k of keys) full.push({ ...(full.at(-1) || {}), ...k });
  const likes = full.map((k) => brain.pose(k.like));
  let q = brain.pose(keys[0].like);
  {
    const R = new Float64Array(9);
    about(X, 1.5, R);
    q.set(quatOf(R), 3);
    q.set(keys[0].hips.slice(0, 3), 0);
  }
  const list = [];
  let spot = {};
  if (begin) ({ q, spot } = structuredClone(begin));
  for (let n = begin?.n ?? 0; n <= Math.round(keys.at(-1).t * FPS); n += by) {
    const t = n / FPS,
      next = keys.findIndex((k) => t < k.t - 1e-9),
      at = next < 0 ? keys.length - 2 : next - 1,
      [a, b] = [full[at], full[at + 1]],
      s = smooth(Math.min(1, (t - a.t) / (b.t - a.t)), +!!keys[at].through, +!!keys[at + 1].through),
      mix = (x, y) => (x === null || y === null ? null : x + s * (y - x)),
      goals = { turns: {}, solid: b.solid, snug: b.snug };
    for (const k of names) {
      const [x, y] = [a[k], b[k]];
      if (x && y) goals[k] = x.map((v, j) => mix(v === null && j === 2 && y[j] !== null ? (spot[k] ?? null) : v, y[j]));
      else if (x && !y && s < (keys[at + 1].holds ?? 0.35)) goals[k] = x; // it leaves
      else if (!x && y && s > 0.8) goals[k] = [...y.slice(0, 3), y[3] * (s - 0.8) * 5];
      // where a toe came down it stays
      if (goals[k] && goals[k][2] === null && spot[k]) goals[k][2] = spot[k];
    }
    for (const k of Object.keys(a.turns)) goals.turns[k] = [0, 1, 2].map((j) => a.turns[k][j] || 0).map((v, j) => mix(v, b.turns[k][j] || 0));
    const like = mixed(me, likes[at], likes[at + 1], s),
      found = find(brain, all, q, goals, like, n ? 25 : 200);
    q = found.q;
    if (!n) for (const k of ['toe_l', 'toe_r']) spot[k] = me.point(all[k].part, all[k].at)[2];
    list.push(q);
    tell?.({ n, t, q, far: found.far, spot });
  }
  return list;
}

// how hard it is to be like this: which muscles are asked for most of what they have
export const strain = (world) => {
  const { brain } = world,
    me = brain.ref,
    wishes = new Wishes(me.nv),
    J = new Float64Array(3 * me.nv),
    zero = new Float64Array(me.nv),
    out = new Float64Array(me.nv);
  return (q) => {
    const low = Float64Array.from(q);
    low[1] -= 0.03;
    world.reset(low);
    const every = world.floor(),
      deep = {};
    for (const c of every) deep[world.body.parts[c.part].name] = Math.max(deep[world.body.parts[c.part].name] ?? -1, c.deep - 0.03);
    const on = every.filter((c) => c.deep > 0.005).slice(0, 24);
    me.set(q, zero);
    me.dynamics();
    world.model.set(q, zero);
    world.force.reset();
    world.force.step(0.004, out);
    world.force.command(out.fill(0), 0.004);
    wishes.begin();
    for (const { part, at } of on) (me.jac(part, at, J), wishes.touch(J, 0.6, 1e-5));
    for (let i = 0; i < me.nv; i++) wishes.own(i, 0, 1);
    const { a, torque } = wishes.answer(me.M, me.h, world.force.limits()),
      hard = [];
    let most = 0;
    for (const { of, by, low, high } of world.force.limits()) {
      const t = of.reduce((x, j, k) => x + by[k] * torque[j], 0),
        part = t > 0 ? t / high : t / low;
      most = Math.max(most, part);
      if (part > 0.7) hard.push(`${world.body.parts[me.order.find((r) => of[0] >= r.v && of[0] < r.v + r.many).part].name} ${t.toFixed(0)}/${(t > 0 ? high : low).toFixed(0)}@${by.map((v) => v.toFixed(1))}`);
    }
    const area = hull(on.map((c) => [c.at[0], c.at[2]]));
    return { most, hard, left: Math.hypot(...a.slice(0, 3)), room: area.length > 2 ? margin(area, [me.com[0], me.com[2]]) : -1, on: Object.entries(deep).map(([k, v]) => `${k} ${(1000 * v).toFixed(0)}`) };
  };
};

if (isMainThread && process.argv[1] === new URL(import.meta.url).pathname) {
  const world = await worldWith('alex', undefined, null),
    look = strain(world),
    f = (v) => v.toFixed(2),
    me = world.brain.ref,
    { x } = JSON.parse(await readFile(new URL('./way.json', import.meta.url)).catch(() => '{}')),
    list = draw(world, tweaked(plan(), x), ({ t, q, far }) => {
      if (process.argv[2] !== 'tell' || Math.round(t * FPS) % 3) return;
      const s = look(q);
      me.set(q, new Float64Array(me.nv));
      console.log(f(t), 'off', far.toFixed(3), 'com', me.com.map(f).join('/'), 'room', f(s.room), 'left', f(s.left), 'most', f(s.most), s.hard.join(', '), '|', s.on.join(' '));
    }),
    file = new URL('../up.json', import.meta.url),
    up = JSON.parse(await readFile(file));
  up.belly = list.map((q) => [...q].map((v) => +v.toFixed(3)));
  await writeFile(file, JSON.stringify(up));
  process.exit();
}
