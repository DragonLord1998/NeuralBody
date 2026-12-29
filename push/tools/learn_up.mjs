// Learns to get up by trying: node learn_up.mjs [rounds] [first row of the plan] [last row] [how far, 1 as usual]
// What is bred (breed.mjs) are the numbers of these rows of the plan in way.mjs: how long each part takes, where weight, hips and trunk go. A try begins at the
// first row, a little beside it, and is good when the last row is reached, or when Alex stands. The best goes to way.json, and with it to ../up.json.
import { readFile, writeFile } from 'node:fs/promises';
import { isMainThread, parentPort } from 'node:worker_threads';
import { worldWith } from './alex.mjs';
import { breed, crew } from './breed.mjs';
import { draw, plan, slotsOf, tweaked } from './way.mjs';

const UP = new URL('../up.json', import.meta.url),
  WAY = new URL('./way.json', import.meta.url),
  [, , rounds = 30, from = 0, to = 99, size = 1] = process.argv,
  SEEDS = 6;

/** gets up from second u of the way, a little beside it, as far as second `till` -> { cost, stood } */
export function rises(world, name, u, seed = 0, till = Infinity) {
  const { brain } = world,
    rise = brain.ways,
    way = rise.ways[name],
    end = Math.min(till, way.list.length / way.fps),
    q = way.list[Math.round(u * way.fps)].q.slice();
  let r = seed * 7919 + 1;
  const some = () => (((r = (r * 16807) % 2147483647) / 2147483647) - 0.5) * 2;
  for (const o of brain.me.order) if (!o.ball) for (let i = 0; i < o.many; i++) q[o.q + i] += 0.04 * some();
  q[1] += 0.004;
  world.reset(q);
  world.hand = null;
  Object.assign(rise, { way, name, u, t: 1.2, rate: 0, stuck: 0, yaw: 0, off: [0, 0, 0] });
  brain.mode = 'up';
  let [good, time, stood, lags, n, lost] = [u, 0, 0, 0, 0, 0];
  for (; time < 14; time += 0.04) {
    world.step(0.04);
    if (brain.mode === 'fall' || !(world.model.com[1] < 3)) break;
    if (brain.mode === 'stand') {
      if ((stood += 0.04) > 2.5) return { cost: 0.3 * (lags / n) + 0.02 * (time - (end - u)) + 0.01 * brain.steps, stood: true };
    } else {
      lost = rise.lag > 0.22 ? lost + 0.04 : 0;
      if (lost > 0.5) break;
      if (rise.u > till && rise.lag < 0.12) return { cost: lags / n + 0.02 * (time - (end - u)), stood: true };
      if (rise.lag < 0.2) good = Math.max(good, rise.u);
      ((lags += rise.lag), n++);
    }
  }
  return { cost: stood ? 0.6 - 0.1 * stood : 0.8 + 1.5 * Math.max(0, (end - good) / (end - u)) + 0.5 * Math.min(1, lags / n), stood: false };
}

if (!isMainThread) {
  const world = await worldWith('alex');
  parentPort.on('message', ({ id, x, roll, tries }) => {
    const keys = tweaked(plan(), x),
      belly = draw(world, keys);
    world.brain.ways.learn({ roll, belly });
    parentPort.postMessage({ id, all: tries.map((seed) => rises(world, 'belly', keys[from].t, seed, keys[to]?.t)) });
  });
  parentPort.postMessage({ ready: true });
} else if (process.argv[1] === new URL(import.meta.url).pathname) {
  const { roll } = JSON.parse(await readFile(UP)),
    was = JSON.parse(await readFile(WAY).catch(() => '{}')),
    slots = slotsOf(plan()),
    first = was.x?.length === slots.length ? was.x : Array(slots.length).fill(0),
    mine = slots.flatMap(({ i }, n) => (i >= from && i <= to ? [n] : [])),
    make = (v) => {
      const x = [...first];
      mine.forEach((n, k) => (x[n] = +(x[n] + 2 * (2 * v[k] - 1) * size).toFixed(3)));
      return x;
    },
    ask = crew(new URL(import.meta.url), process.argv.slice(2)),
    one = await worldWith('alex', undefined, null),
    mean = (all) => all.reduce((a, r) => a + r.cost, 0) / all.length;
  let least = Infinity;
  await breed({
    m: Array(mine.length).fill(0.5),
    sigma: 0.12,
    lambda: 16,
    rounds: +rounds,
    tries: (round) => Array.from({ length: SEEDS }, (_, i) => 10 * round + i),
    cost: async (v, tries) => mean((await ask({ x: make(v), roll, tries })).all),
    async each(m) {
      const all = (await Promise.all([0, 1, 2, 3].map((k) => ask({ x: make(m), roll, tries: [0, 1, 2, 3].map((s) => 1000 + 4 * k + s) })))).flatMap((r) => r.all),
        c = mean(all);
      console.log('   middle of all got there', all.map((r) => +r.stood).join(''), c.toFixed(3));
      if (c >= least) return;
      least = c;
      const x = make(m);
      await writeFile(WAY, JSON.stringify({ x }));
      await writeFile(UP, JSON.stringify({ belly: draw(one, tweaked(plan(), x)).map((q) => [...q].map((v) => +v.toFixed(3))), roll }));
    },
  });
  process.exit();
}
