// Learns the first steps out of a lunge (FIRST in ../brain.js) from how Alex really rose into it (row 28 in arrivals.json): node learn_in.mjs [rounds]
import { readFile, writeFile } from 'node:fs/promises';
import { isMainThread, parentPort } from 'node:worker_threads';
import { worldWith } from './alex.mjs';
import { resume } from './arrivals.mjs';
import { breed, crew } from './breed.mjs';
import { plan, tweaked } from './way.mjs';

const read = async (name) => JSON.parse(await readFile(new URL(name, import.meta.url))),
  ROW = 28,
  UP = new URL('../up.json', import.meta.url),
  // from, to, and whether it is the factor that counts
  RANGE = {
    gate: [-0.05, 0.03], over: [0.3, 5, 1], wait: [0, 0.4], unfold: [0.25, 1.8], tall: [5, 600, 1], long: [0.2, 0.7], lift: [0.04, 0.2], quick: [30, 130], foot: [20, 500, 1], fold: [0.03, 6, 1], out: [0, 0.15], on: [1, 2],
    weight: [500, 9000, 1], bend: [10, 150, 1], limbs: [0.2, 4, 1], hips: [2, 60, 1], gain: [1, 2], soon: [-0.09, 0.02], trunk: [0.5, 12, 1], doubt: [-0.01, 0.03], learns: [0.04, 0.6, 1], still: [1, 20, 1], whirl: [0.005, 0.6, 1], flat: [1, 40, 1], knee: [0.3, 1.8],
  }, // prettier-ignore
  keys = Object.keys(RANGE),
  real = (k, v) => ((([a, b, by]) => (by ? a * (b / a) ** v : a + (b - a) * v))(RANGE[k])),
  part = (k, x) => ((([a, b, by]) => Math.max(0, Math.min(1, by ? Math.log(x / a) / Math.log(b / a) : (x - a) / (b - a))))(RANGE[k])),
  habits = (x) => Object.fromEntries(keys.map((k, i) => [k, +real(k, x[i]).toPrecision(4)])), clear = 1;

if (!isMainThread) {
  const world = await worldWith('alex'),
    { brain } = world,
    u = tweaked(plan(), (await read('./way.json')).x)[ROW].t,
    all = [];
  // only those from which she gets to the point of stepping at all
  for (const l of (await read('./arrivals.json'))[ROW]) {
    resume(world, u, l, 0, 0);
    for (let t = 0; t < 2 && brain.mode === 'up'; t += 0.04) world.step(0.04);
    if (brain.mode === 'stand') all.push(l);
  }
  parentPort.on('message', ({ id, first, tries }) => {
    Object.assign(brain.first, first, { clear });
    parentPort.postMessage({
      id,
      all: tries.map((s) => {
        resume(world, u, all[s % all.length], s < all.length ? 0 : 0.01, s);
        let [t, stood] = [0, 0];
        for (; t < 6 && stood < 3 && (brain.mode === 'stand' || (brain.mode === 'up' && !stood)); t += 0.04) (world.step(0.04), brain.mode === 'stand' && (stood += 0.04));
        return stood >= 3 ? { good: 1, cost: 0.04 * brain.steps } : { good: 0, cost: 1.5 - 0.35 * stood };
      }),
    });
  });
  parentPort.postMessage({ ready: true, n: all.length });
} else {
  const ask = crew(new URL(import.meta.url)),
    world = await worldWith('alex', undefined, null),
    { FIRST, HABITS } = await import('../brain.js'),
    up = JSON.parse(await readFile(UP)),
    now = { ...HABITS, ...FIRST, flat: 10, fold: 1, lift: 0.06, soon: -0.03, unfold: 2, gate: 0.01, long: 0.42 },
    mean = (l) => l.reduce((a, r) => a + r.cost, 0) / l.length;
  let least = Infinity;
  await breed({
    m: keys.map((k) => part(k, now[k])),
    sigma: 0.15,
    lambda: 14,
    rounds: +(process.argv[2] || 30),
    tries: (n) => Array.from({ length: 8 }, (_, i) => 8 * n + i),
    cost: async (x, tries) => mean((await ask({ first: habits(x), tries })).all),
    async each(m, best) {
      for (const [name, x] of Object.entries({ middle: m, best })) {
        const all = (await Promise.all([0, 1, 2, 3].map((k) => ask({ first: habits(x), tries: Array.from({ length: 8 }, (_, i) => 5000 + 8 * k + i) })))).flatMap((r) => r.all),
          c = mean(all);
        console.log('  ', name, all.map((r) => r.good).join(''), all.reduce((a, r) => a + r.good, 0), c.toFixed(3));
        if (c < least) ((least = c), await writeFile(UP, JSON.stringify({ ...JSON.parse(await readFile(UP)), first: { ...habits(x), clear } })));
      }
    },
  });
  process.exit();
}
