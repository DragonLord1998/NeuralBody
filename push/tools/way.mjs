// Makes the way up from the belly (up.json): what stays on the floor stays in its place, and the rest of the body is found for each moment from where hips,
// chest and weight should be.   node tools/way.mjs [tell]
import { readFile, writeFile } from 'node:fs/promises';
import { isMainThread } from 'node:worker_threads';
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
  });
  for (const [s, m] of [['l', 1], ['r', -1]]) {
    all[`knee_${s}`] = { part: I[`shin_${s}`], at: [0, 0, 0] };
    all[`wrist_${s}`] = { part: I[`hand_${s}`], at: [m * 0.035, -0.01, 0] };
    all[`palm_${s}`] = { part: I[`hand_${s}`], at: [m * 0.09, -0.01, 0] };
    all[`elbow_${s}`] = { part: I[`forearm_${s}`], at: [0, 0, 0] };
  }
  all.hips = { part: 0, at: [0, 0, 0] };
  return all;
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
      if (name === 'turns') continue;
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
    // near to a pose, and within what joints allow
    for (const r of me.order) {
      if (!r.many) continue;
      const p = brain.body.parts[r.part];
      if (r.ball) {
        const [A, B] = [new Float64Array(9), new Float64Array(9)];
        (quat(like, r.q, A, 0), quat(q, r.q, B, 0));
        const e = between(A, 0, B, 0);
        for (let j = 0; j < 3; j++) ((K[(nv + 1) * (r.v + j)] += 0.004), (g[r.v + j] += 0.004 * (B[j] * e[0] + B[3 + j] * e[1] + B[6 + j] * e[2])));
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
  hand: { x: 0.21, z: 0.12, back: -0.2 },
  knee: { x: 0.12, z: -0.47 },
  foot: { x: 0.19, z: -0.19 }, // where the right one is put down: its ball
};
export function plan(p = PLAN) {
  const { hand, knee, foot } = p,
    palm = (s, z = hand.z, h = 0, w = 60) => ({ [`wrist_${s}`]: [(s === 'l' ? 1 : -1) * hand.x, H + h, z, w], [`palm_${s}`]: [(s === 'l' ? 1 : -1) * hand.x, H + h - 0.004, z + 0.055, w] }),
    kneel = (s, w = 60) => ({ [`knee_${s}`]: [(s === 'l' ? 1 : -1) * knee.x, KNEE, knee.z, w] }),
    toes = (s, h = 0.027, w = 30) => ({ [`toe_${s}`]: [(s === 'l' ? 1 : -1) * knee.x, h, null, w] }),
    flat = (h = 0, w = 60, z = foot.z) => ({ toe_r: [-foot.x, h, z, w], heel_r: [-foot.x, h, z - 0.171, w] }),
    lies = { arm: 0.6, twist: 0.9, ahead: 0.1, elbow: 2.2, hand: -1.0, neck: -0.3, foot: 0.5, hip: 0, knee: 0.1, out: 0.05 },
    fours = { arm: 0.25, twist: 0.6, ahead: 1.4, elbow: 0.25, hand: -1.1, neck: -0.3, foot: 0, hip: 1.4, knee: 1.5, out: 0.05 },
    upright = { arm: 0.3, twist: 0.3, ahead: 0.5, elbow: 0.7, hand: 0, neck: 0, foot: 0.1, hip: 0.1, knee: 1.6, out: 0.05 },
    kneels = { arm: 0.25, twist: 0.3, ahead: 0.6, elbow: 0.7, hand: 0, neck: 0, foot: [-0.5, 0], hip: [0.1, 1.5], knee: [1.6, 1.5], out: 0.05 };
  return [
    { t: 0, like: lies, hips: [0, 0.115, 0, 5], turns: { hips: [1.5, 3], chest: [1.42, 3] }, ...palm('l'), ...palm('r'), ...kneel('l'), ...kneel('r'), ...toes('l'), ...toes('r') },
    { t: 0.9, like: { ...fours, hip: 0, knee: 0.1 }, hips: [0, 0.13, -0.02, 5], turns: { hips: [1.3, 2], chest: [0.85, 3] } },
    { t: 2.4, like: fours, hips: [0, 0.48, -0.35, 5], com: [0, null, -0.28, 5], turns: { hips: [1.35, 2], chest: [1.25, 2] } },
    // one hand after the other comes back, nearer to the knees
    { t: 2.6, com: [0.03, null, -0.32, 5], hips: [null, 0.48, null, 5] },
    { t: 2.8, ...palm('r', -0.04, 0.05, 30) },
    { t: 3, com: [0, null, -0.34, 5], ...palm('r', hand.back) },
    { t: 3.15, com: [-0.03, null, -0.35, 5] },
    { t: 3.35, ...palm('l', -0.04, 0.05, 30) },
    { t: 3.55, com: [0, null, -0.4, 5], ...palm('l', hand.back) },
    // back over the shins, off the hands, and upright on both knees. holds: how far into the way from the row before hands still press
    { t: 3.95, hips: [null, 0.47, null, 5], com: [0, null, -0.52, 5], turns: { hips: [1.0, 1], chest: [1.15, 1] } },
    { t: 4.2, holds: 0.7, like: upright, com: [0, null, -0.55, 5] },
    { t: 4.6, hips: [null, 0.47, null, 5], com: [0, null, -0.57, 5], turns: { hips: [0.7, 1], chest: [0.9, 1] }, wrist_l: null, wrist_r: null, palm_l: null, palm_r: null },
    { t: 5.3, like: upright, hips: [null, 0.5, null, 5], com: [0.02, null, -0.56, 5], turns: { hips: [0.1, 2], chest: [0.15, 2] } },
    { t: 6.7, like: upright, com: [0.145, null, -0.6, 5], hips: [0.07, 0.5, null, 5], turns: { hips: [0.05, 2, 0.05], chest: [0.1, 2, 0.2] } },
    // the right foot comes forward
    { t: 7.05, through: true, like: { ...kneels, arm: [0.9, 0.25], foot: [-0.5, 0], hip: [0, 0.8], knee: [1.5, 1.8] }, com: [0.136, null, -0.6, 5], turns: { hips: [-0.05, 2, 0.1], chest: [0, 2, 0.25] }, knee_r: [-0.13, 0.26, -0.26, 30], toe_r: [-0.13, 0.09, -0.8, 10] },
    { t: 7.45, through: true, like: { ...kneels, arm: [0.9, 0.25], foot: [-0.5, -0.1], hip: [0, 1.5], knee: [1.5, 1.8] }, com: [0.144, null, -0.59, 5], turns: { hips: [-0.1, 2, 0.1], chest: [0, 2, 0.25] }, knee_r: [-0.15, 0.56, -0.24, 30], toe_r: [-0.17, 0.14, -0.43, 10] },
    { t: 7.85, through: true, like: { ...kneels, arm: [0.7, 0.25] }, com: [0.139, null, -0.58, 5], knee_r: [-0.12, 0.57, -0.2, 20], toe_r: [-foot.x, 0.08, foot.z - 0.03, 20], heel_r: [-foot.x, 0.06, foot.z - 0.2, 20] },
    { t: 8.25, like: kneels, com: [0.03, null, -0.55, 5], hips: [null, 0.5, null, 5], turns: { hips: [-0.05, 2, 0], chest: [0.05, 2, 0.12] }, knee_r: null, ...flat() },
    { t: 9.65, like: kneels, com: [-0.08, null, -0.4, 5], turns: { hips: [0.2, 2], chest: [0.4, 2] } },
    // forward over the foot, and the left knee leaves
    { t: 9.95, like: kneels, hips: [null, 0.56, null, 5], com: [-0.11, null, -0.35, 5], turns: { hips: [0.6, 2], chest: [0.85, 2] }, ...kneel('l') },
    { t: 10.2 },
    { t: 10.7, like: { ...kneels, hip: [0.1, 0.8], knee: [0.6, 0.8], ahead: 0.3 }, hips: [null, 0.78, null, 5], com: [-0.13, null, -0.315, 5], turns: { hips: [0.35, 2], chest: [0.5, 2] }, knee_l: null },
    { t: 11.2, like: { ...kneels, foot: 0, hip: [0.3, 0.3], knee: [0.6, 0.3], ahead: 0.1 }, hips: [null, 0.94, null, 5], com: [-0.14, null, -0.305, 5], turns: { hips: [0.1, 2], chest: [0.12, 2] }, toe_l: [0.09, 0.06, foot.z - 0.2, 4] },
    { t: 11.8, like: {}, hips: [null, 1.01, null, 5], com: [-0.09, null, -0.305, 5], turns: { hips: [0, 2], chest: [0.03, 2] }, toe_l: [0.09, 0, foot.z, 40], heel_l: [0.09, 0, foot.z - 0.171, 40] },
    { t: 12.2, com: [-0.05, null, -0.305, 5] },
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
export function draw(world, keys, tell = null) {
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
    ((q[0] = 0), (q[1] = 0.12), (q[2] = 0));
  }
  const list = [];
  let spot = {};
  for (let n = 0; n <= Math.round(keys.at(-1).t * FPS); n++) {
    const t = n / FPS,
      next = keys.findIndex((k) => t < k.t - 1e-9),
      at = next < 0 ? keys.length - 2 : next - 1,
      [a, b] = [full[at], full[at + 1]],
      s = smooth(Math.min(1, (t - a.t) / (b.t - a.t)), +!!keys[at].through, +!!keys[at + 1].through),
      mix = (x, y) => (x === null || y === null ? null : x + s * (y - x)),
      goals = { turns: {} };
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
    tell?.({ t, q, far: found.far });
  }
  return list;
}

// how hard it is to be like this: which muscles are asked for most of what they have
const strain = (world) => {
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
