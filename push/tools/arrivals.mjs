// Goes on from how Alex really came to one row of the way up to another row, and writes down how she comes there (arrivals.json), for learn_up.mjs to practise
// from: node arrivals.mjs [first row, 0: on the belly] [last row] [tries for each]
import { readFile, writeFile } from 'node:fs/promises';
import { isMainThread, parentPort } from 'node:worker_threads';
import { worldWith } from './alex.mjs';
import { crew } from './breed.mjs';
import { plan, tweaked } from './way.mjs';

globalThis.X = JSON.parse(process.env.X || '{}');
const read = async (name) => JSON.parse(await readFile(new URL(name, import.meta.url))),
  [from, to, many = 1] = process.argv.slice(2).map(Number);

/** puts Alex into a moment that was written down. shake: joints that much beside it, in radians */
export function resume(world, u, { q, v, yaw, off }, shake = 0, seed = 1) {
  const { brain } = world,
    { me, ways: rise } = brain,
    is = Float64Array.from(q);
  let r = seed * 7919 + 1;
  const some = () => (((r = (r * 16807) % 2147483647) / 2147483647) - 0.5) * 2;
  if (shake) for (const o of me.order) if (!o.ball) for (let i = 0; i < o.many; i++) is[o.q + i] += shake * some();
  world.reset(is);
  world.data.qvel.set(v);
  me.set(is, Float64Array.from(v));
  Object.assign(rise, { way: rise.ways.belly, name: 'belly', u, t: 1.2, rate: 1, stuck: 0, mark: null, yaw, off: [...off], rocked: 0 });
  world.hand = null;
  brain.mode = 'up';
}
/** a pull on the chest while she rocks back onto her feet and stands up: only for practice, and it has to go down to nothing. N up, N back */
export function helped(world, up = 0, back = 0) {
  const { brain } = world,
    { ways } = brain,
    on = (up || back) && brain.mode === 'up' && ways.u > ways.stages[3].from + 0.5 && ways.short > 0;
  world.push = on ? { part: brain.index.chest, force: [-back * Math.sin(ways.yaw), up, -back * Math.cos(ways.yaw)] } : null;
}
/** ... and the moment it is in */
export const moment = ({ data, brain: { me, ways } }) => {
  const short = (a) => [...a].map((v) => +v.toFixed(4));
  return { q: short(data.qpos.slice(0, me.nq)), v: short(data.qvel.slice(0, me.nv)), yaw: +ways.yaw.toFixed(4), off: short(ways.off) };
};
/** rolled over onto the belly */
export function lies(world, q) {
  const { brain } = world,
    is = Float64Array.from(q);
  world.reset(is);
  brain.me.set(is, new Float64Array(brain.me.nv)); // it has to know how it lies
  world.hand = null;
  brain.mode = 'fall';
  brain.ways.starts();
}

if (!process.argv[1]?.endsWith('arrivals.mjs')) {
  // only what it offers
} else if (!isMainThread) {
  const world = await worldWith('alex'),
    { brain } = world,
    keys = tweaked(plan(), (await read('./way.json')).x);
  parentPort.on('message', ({ id, at, n }) => {
    if (from && at) resume(world, keys[from].t, at, n ? 0.02 : 0, n);
    else lies(world, at);
    let t = 0;
    while (t < 25 && brain.mode === 'up' && brain.ways.u < keys[to].t) (helped(world, X.up, X.back), world.step(0.02), (t += 0.02));
    // it does not count if she only falls past it
    const there = brain.mode === 'up' && brain.ways.u >= keys[to].t && brain.ways.lag < (to < 10 ? 0.35 : 0.18) && (to < 10 || brain.ways.beside < 0.14) ? moment(world) : null;
    // standing is as good as any row: but it has to last
    let stood = 0;
    while (t < 32 && brain.mode === 'stand' && stood < 2.5) (world.step(0.02), (t += 0.02), (stood += world.model.com[1] > 0.85 * brain.high ? 0.02 : 0));
    parentPort.postMessage({ id, there, u: brain.ways.u, stood: stood >= 2.5 });
  });
  parentPort.postMessage({ ready: true });
} else {
  const ask = crew(new URL(import.meta.url), process.argv.slice(2)),
    all = await read('./arrivals.json').catch(() => ({})),
    starts = from ? all[from] : await read('./bellies.json'),
    got = await Promise.all(Array.from({ length: many }, (_, n) => starts.map((at) => ask({ at, n }))).flat());
  all[to] = got.map((r) => r.there).filter(Boolean);
  await writeFile(new URL('./arrivals.json', import.meta.url), JSON.stringify(all));
  console.log(`row ${from} to ${to}: ${all[to].length} of ${got.length}, ${got.filter((r) => r.stood).length} stood up. The others got to second`, got.filter((r) => !r.there && !r.stood).map((r) => r.u.toFixed(1)).sort().join(' '));
  process.exit();
}
