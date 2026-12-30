// Learns to get up by trying: node learn_up.mjs [rounds] [first row of the plan] [last row] [how far, 1 as usual]
// What is bred (breed.mjs) are the numbers of these rows of the plan in way.mjs: how long each part takes, where weight, hips and trunk go. A try begins at the
// first row, a little beside it, and is good when the last row is reached, or when Alex stands. The best goes to way.json, and with it to ../up.json.
import { readFile, writeFile } from 'node:fs/promises';
import { isMainThread, parentPort } from 'node:worker_threads';
import { RISE } from '../rise.js';
import { worldWith } from './alex.mjs';
import { helped, lies, resume } from './arrivals.mjs';
import { breed, crew } from './breed.mjs';
import { draw, plan, slotsOf, tweaked } from './way.mjs';

const UP = new URL('../up.json', import.meta.url),
  WAY = new URL('./way.json', import.meta.url),
  [, , rounds = 30, from = 0, to = 99, size = 1] = process.argv,
  SEEDS = 8,
  STAGES = [0, 9, 15, 19, 26], // the rows from which on it has habits of its own: hands and knees, the feet step under, the hands walk back, standing up
  bellies = JSON.parse(await readFile(new URL('./bellies.json', import.meta.url)).catch(() => '[]')), // how somebody lay who had just rolled over
  arrivals = JSON.parse(await readFile(new URL('./arrivals.json', import.meta.url)).catch(() => '{}')); // and how they came to some rows, from arrivals.mjs

// how it goes about it is bred with the plan: each habit up to so many times more or less for 1
const HOW = Object.keys(RISE).filter((k) => k !== 'firm'),
  how = (x) => Object.fromEntries(HOW.map((k, i) => [k, +(RISE[k] * 1.6 ** (x[i] ?? 0)).toPrecision(4)]));

export const stagesOf = (keys, habits) => STAGES.map((row, k) => ({ from: +keys[row].t.toFixed(3), ...how(habits[k] || []) }));

/** as a pose of the way has it, with the muscles already at work: nobody comes there with loose arms */
export function poised(world, name, u, q) {
  const { brain, data } = world,
    rise = brain.ways;
  world.reset(q);
  world.hand = null;
  const at = data.qpos.slice(),
    none = data.qvel.slice().fill(0),
    way = rise.ways[name];
  for (let t = 0; t < 0.3; t += 0.008) {
    Object.assign(rise, { way, name, u, t: 1.2, rate: 0, stuck: 0, mark: null, yaw: 0, off: [0, 0, 0] });
    brain.mode = 'up';
    world.step(0.008);
    (data.qpos.set(at), data.qvel.set(none));
  }
  Object.assign(rise, { rocked: 0, u, t: 1.2, rate: 0, stuck: 0, mark: null, yaw: 0, off: [0, 0, 0] });
}

/** gets up from second u of the way, a little beside it, as far as second `till` -> { cost, stood } */
export function rises(world, name, u, seed = 0, till = Infinity, from = null, pull = 0) {
  const { brain } = world,
    rise = brain.ways,
    way = rise.ways[name],
    end = Math.min(till, way.list.length / way.fps),
    q = way.list[Math.round(u * way.fps)].q.slice();
  let r = seed * 7919 + 1;
  const some = () => (((r = (r * 16807) % 2147483647) / 2147483647) - 0.5) * 2;
  for (const o of brain.me.order) if (!o.ball) for (let i = 0; i < o.many; i++) q[o.q + i] += 0.04 * some();
  q[1] -= 0.004;
  if (!u && bellies.length) {
    lies(world, bellies[seed % bellies.length]);
  } else if (from?.length) {
    resume(world, u, from[seed % from.length], 0.02, seed); // never twice the same: what only works for these very moments is worth nothing
  } else {
    poised(world, name, u, q);
  }
  world.hand = null;
  brain.mode = 'up';
  let wild = null;
  let [good, time, stood, lags, n, lost, short] = [u, 0, 0, 0, 0, 0, 0.4];
  const rocks = false; // rocking back onto the feet: how far the weight is from getting there says more than how the film goes
  for (; time < end - u + 9; time += 0.04) {
    for (let n = 0; n < 2; n++) (helped(world, 0, pull), world.step(0.02));
    if ((rocks && rise.rocked > 1) || brain.mode === 'fall' || !(world.model.com[1] < 3)) break;
    if (brain.mode === 'stand') {
      // how far beside its feet it would fall when standing begins
      wild ??= Math.max(0, -brain.room()) + 0.1 * Math.max(0, Math.hypot(...brain.me.vel) - 0.2);
      if ((stood += 0.04) > 2.5) return { cost: 0.3 * (lags / (n || 1)) + 0.02 * (time - (end - u)) + 0.01 * brain.steps, stood: true };
    } else {
      if (rocks) short = Math.min(short, Math.max(0, rise.short - 0.2 * rise.speed));
      const low = rise.u < rise.stages[1].from,
        off = low ? rise.lag : Math.max(rise.lag, rise.beside);
      lost = off > (low ? 0.8 : 0.35) && !(rocks && rise.u < rise.stages[3].from + 1.6) ? lost + 0.04 : 0;
      if (lost > 0.5) break;
      if (rise.u > till && off < 0.14) return { cost: lags / (n || 1) + 0.02 * (time - (end - u)), stood: true };
      if (off < (low ? 0.35 : 0.18)) good = Math.max(good, rise.u);
      ((lags += off), n++);
    }
  }
  return { cost: stood ? 0.7 + Math.min(1, 2 * wild) - 0.1 * stood : 0.8 + 1.5 * Math.max(0, (end - good) / (end - u)) + 0.5 * Math.min(1, lags / (n || 1)) + 5 * (rocks ? short : 0), stood: false };
}

if (!isMainThread) {
  const world = await worldWith('alex');
  parentPort.on('message', ({ id, x, habits, roll, tries, pull }) => {
    const keys = tweaked(plan(), x),
      belly = draw(world, keys);
    world.brain.ways.learn({ roll, belly });
    world.brain.ways.stages = stagesOf(keys, habits);
    parentPort.postMessage({ id, all: tries.map((seed) => rises(world, 'belly', keys[from].t, seed, keys[to]?.t, arrivals[from], pull)) });
  });
  parentPort.postMessage({ ready: true });
} else if (process.argv[1] === new URL(import.meta.url).pathname) {
  const { belly: _, ...up } = JSON.parse(await readFile(UP)),
    was = JSON.parse(await readFile(WAY).catch(() => '{}')),
    slots = slotsOf(plan()),
    first = was.x?.length === slots.length ? was.x : Array(slots.length).fill(0),
    mine = slots.flatMap(({ i }, n) => (i >= from && i <= Math.min(to, process.env.LAST || 99) ? [n] : [])),
    zeros = HOW.map(() => 0),
habits = STAGES.map((_, k) => zeros.map((_, i) => was.habits?.[k]?.[i] ?? 0)),
    first_ = STAGES.findLastIndex((row) => row <= from),
    mended = STAGES.flatMap((row, k) => (k === first_ || (row > from && row < to) ? [k] : [])), // the habits of every stage on the way
    far = (v) => 2 * (2 * v - 1) * size,
    make = (v) => {
      const x = [...first];
      mine.forEach((n, k) => (x[n] = +(x[n] + far(v[k])).toFixed(3)));
      return { x, habits: habits.map((h, s) => (mended.includes(s) ? h.map((n, k) => +(n + far(v[mine.length + mended.indexOf(s) * HOW.length + k])).toFixed(3)) : h)) };
    },
    ask = crew(new URL(import.meta.url), process.argv.slice(2)),
    one = await worldWith('alex', undefined, null),
    mean = (all) => all.reduce((a, r) => a + r.cost, 0) / all.length;
  let [least, pull] = [Infinity, +(process.env.PULL || 0)]; // N: training wheels, less and less of them
  await breed({
    m: Array(mine.length + mended.length * HOW.length).fill(0.5),
    sigma: 0.1,
    lambda: 12,
    rounds: +rounds,
    tries: (round) => Array.from({ length: SEEDS }, (_, i) => SEEDS * round + i),
    cost: async (v, tries) => mean((await ask({ ...make(v), roll: up.roll, tries, pull })).all),
    async each(m, _, round) {
      if (round % 2) return;
      const all = (await Promise.all([0, 1, 2, 3].map((k) => ask({ ...make(m), roll: up.roll, tries: [0, 1, 2, 3].flatMap((s) => [1000 + 4 * k + s, 1016 + 4 * k + s]), pull })))).flatMap((r) => r.all),
        c = mean(all);
      console.log('   middle of all got there', all.map((r) => +r.stood).join(''), c.toFixed(3), 'pull', pull.toFixed(0));
      const share = all.filter((r) => r.stood).length / all.length;
      if (c >= least && !(pull && share > 0.6)) return;
      least = c;
      if (pull && share > 0.6) ((pull = pull < 3 ? 0 : pull * 0.7), (least = Infinity));
      const { x, habits } = make(m),
        keys = tweaked(plan(), x);
      await writeFile(WAY, JSON.stringify({ ...was, x, habits }));
      await writeFile(UP, JSON.stringify({ belly: draw(one, keys).map((q) => [...q].map((v) => +v.toFixed(3))), ...up, stages: stagesOf(keys, habits) }));
    },
  });
  process.exit();
}
