// Learns to get up as far as kneeling by trying: node learn_over.mjs over|kneel [rounds] [how far, 1 as usual]
// What is bred (breed.mjs) are poses in ../rise.js. over: from how somebody really came to lie after a shove (lying.json) onto the belly.
// kneel: from there (bellies.json) to upright on both knees, and on until the recorded way up has taken over. The best goes to ../up.json.
import { readFile, writeFile } from 'node:fs/promises';
import { isMainThread, parentPort } from 'node:worker_threads';
import { KNEEL, OVER } from '../rise.js';
import { worldWith } from './alex.mjs';
import { breed, crew } from './breed.mjs';

const UP = new URL('../up.json', import.meta.url),
  [, , what = 'over', rounds = 40, size = 1] = process.argv,
  EACH = what === 'over' ? 10 : 6;

// how far a number may go, and where to
const RANGE = { t: [0.25, 1.6, 0.5], firm: [0.4, 3, 1], hold: [0, 1, 0.5], foot: [-0.8, 0.5, 0.5], twist: [-0.3, 1.5, 0.6], hand: [-1.2, 0.6, 0.7], hip: [-0.2, 2.2, 1], knee: [0.05, 2.4, 1], ahead: [-0.4, 2.8, 1.2], arm: [0, 2.4, 1], elbow: [0.05, 2.3, 1], twirl: [-0.9, 0.9, 0.8], lean: [-0.4, 0.8, 0.5], neck: [-0.6, 0.6, 0.4], out: [-0.3, 0.6, 0.4] };
const LISTS = { over: OVER, kneel: KNEEL };
const slots = (LISTS[what] || OVER).flatMap((k, i) => Object.entries(k).flatMap(([n, v]) => (Array.isArray(v) ? [0, 1].map((j) => ({ i, n, j })) : [{ i, n }])));
const made = (first, x) => {
  const out = structuredClone(first);
  slots.forEach(({ i, n, j }, m) => {
    const [low, high, by] = RANGE[n],
      to = (v) => +Math.max(low, Math.min(high, v + 2 * by * size * (x[m] - 0.5))).toFixed(3);
    if (j === undefined) out[i][n] = to(out[i][n]);
    else out[i][n][j] = to(out[i][n][j]);
  });
  return out;
};

/** -> { cost, good, t } from one lying */
export function rolls(world, q, most = 7) {
  const { brain } = world,
    rise = brain.ways,
    hips = 9 * brain.index.hips + 5;
  world.reset(Float64Array.from(q));
  world.hand = null;
  brain.mode = 'fall';
  rise.falls();
  Object.assign(rise, { gathers: true, goal: null, far: 2 });
  let hard = 0;
  for (let t = 0; t < most; t += 0.04) {
    world.step(0.04);
    if (!(world.model.com[1] < 3)) return { cost: 5, good: false, t };
    if (world.model.com[1] > 0.4) hard += 0.04;
    if (rise.kneels || brain.mode === 'up') return { cost: 0.03 * t + hard, good: true, t };
  }
  return { cost: 1 + (1 + world.model.R[hips]) + 0.3 * Math.min(2, rise.far ?? 2) + hard, good: false, t: most };
}

/** -> { cost, good, t } from the belly */
export function kneels(world, q, most = 8) {
  const { brain, model } = world,
    rise = brain.ways,
    chest = 9 * brain.index.chest + 4;
  world.reset(Float64Array.from(q));
  world.hand = null;
  brain.mode = 'fall';
  rise.falls();
  Object.assign(rise, { gathers: true, goal: brain.at?.slice() || Float64Array.from(q), from: Float64Array.from(q), t: 0, key: 0, low: 0, kneels: true });
  let [best, hard] = [9, 0];
  for (let t = 0; t < most; t += 0.04) {
    world.step(0.04);
    if (!(model.com[1] < 3)) return { cost: 9, good: false, t };
    hard += 0.04 * Math.max(0, Math.hypot(...model.vel) - 0.6);
    if (brain.mode === 'up' && rise.u > 6.3) return { cost: 0.03 * t + hard, good: true, t };
    if (brain.mode === 'up') best = Math.min(best, 1 - 0.3 * (rise.u - 5));
    if (brain.mode === 'fall' && !(rise.kneels && rise.gathers)) break;
    if (brain.mode === 'fall') best = Math.min(best, 1 + 2 * Math.max(0, 0.45 - model.com[1]) / 0.45 + 1.2 * (1 - model.R[chest]) + Math.max(0, Math.hypot(...model.vel) - 0.4));
  }
  return { cost: best + 0.3 + hard, good: false, t: most };
}

if (!isMainThread) {
  const world = await worldWith('alex');
  parentPort.on('message', ({ id, list, tries }) => {
    world.brain.ways[what] = list;
    parentPort.postMessage({ id, all: tries.map((q) => (what === 'over' ? rolls : kneels)(world, q)) });
  });
  parentPort.postMessage({ ready: true });
} else if (process.argv[1] === new URL(import.meta.url).pathname) {
  const lying = JSON.parse(await readFile(new URL(what === 'over' ? './lying.json' : './bellies.json', import.meta.url))),
    first = JSON.parse(await readFile(UP))[what] || LISTS[what],
    ask = crew(new URL(import.meta.url), process.argv.slice(2)),
    mean = (all) => all.reduce((a, r) => a + r.cost, 0) / all.length;
  let least = Infinity;
  await breed({
    m: Array(slots.length).fill(0.5),
    sigma: 0.15,
    lambda: 20,
    rounds: +rounds,
    tries: (round) => Array.from({ length: EACH }, (_, i) => lying[(round * 7 + 5 * i) % lying.length]),
    cost: async (v, tries) => mean((await ask({ list: made(first, v), tries })).all),
    async each(m, _, round) {
      if (round % 3 !== 2 && round !== rounds - 1) return;
      const list = made(first, m),
        all = (await Promise.all([0, 1, 2, 3].map((k) => ask({ list, tries: lying.filter((_, i) => i % 4 === k) })))).flatMap((r) => r.all),
        c = mean(all);
      console.log('   middle of all got there', all.filter((r) => r.good).length, 'of', all.length, c.toFixed(3));
      if (c >= least) return;
      least = c;
      await writeFile(UP, JSON.stringify({ ...JSON.parse(await readFile(UP)), [what]: list }));
    },
  });
  process.exit();
}
