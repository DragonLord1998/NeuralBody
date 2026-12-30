// Makes the way up as easy as can be, before anybody tries it: node ease.mjs [rounds] [first row] [last row]
// In each moment she has to be able to hold still: enough muscle for it, and the weight well within what carries. Bred (breed.mjs) are the places of hands and
// feet and what learn_up.mjs may change too, only here nothing moves: it takes a hundredth of the time of real tries. The best goes to way.json and up.json
import { readFile, writeFile } from 'node:fs/promises';
import { isMainThread, parentPort } from 'node:worker_threads';
import { worldWith } from './alex.mjs';
import { breed, crew } from './breed.mjs';
import { draw, FPS, PLAN, plan, slotsOf, strain, tweaked } from './way.mjs';

const WAY = new URL('./way.json', import.meta.url),
  [, , rounds = 60, from = 10, to = 99] = process.argv,
  was = JSON.parse(await readFile(WAY)),
  slots = slotsOf(plan()),
  mine = slots.flatMap(({ i, is }, n) => (i >= from && i <= to && is !== 't' ? [n] : [])),
  places = ['feet', 'walk'].flatMap((a) => Object.keys(PLAN[a]).map((b) => [a, b])),
  now = PLAN,
  make = (v) => {
    const x = [...was.x],
      p = structuredClone(now);
    mine.forEach((n, k) => (x[n] = +(x[n] + 6 * (v[k] - 0.5)).toFixed(3)));
    places.forEach(([a, b], k) => (p[a][b] = +(p[a][b] + 0.2 * (v[mine.length + k] - 0.5)).toFixed(4)));
    return { x, plan: p };
  };

if (!isMainThread) {
  const world = await worldWith('alex', undefined, null),
    look = strain(world),
    first = tweaked(plan(now), was.x);
  let begin = null;
  const start = Math.floor(first[from - 1].t * FPS);
  draw(world, first.slice(0, +from + 1), ({ n, q, spot }) => n === start && (begin = structuredClone({ n, q, spot })));
  const cost = ({ x, plan: p }) => {
    let [sum, many] = [0, 0];
    const keys = tweaked(plan(p), x).slice(0, +to + 1);
    draw(world, keys, ({ q, far }) => {
      const { most, left, room } = look(q);
      many++;
      sum += Math.min(3, 0.3 * left) + 1.5 * Math.min(2, Math.max(0, most - 0.45)) + 12 * Math.min(0.15, Math.max(0, 0.07 - room)) + 15 * Math.max(0, far - 0.01);
    }, begin, 3);
    return sum / many;
  };
  parentPort.on('message', ({ id, x, p }) => parentPort.postMessage({ id, cost: cost({ x, plan: p }) }));
  parentPort.postMessage({ ready: true });
} else {
  const ask = crew(new URL(import.meta.url), process.argv.slice(2));
  let least = Infinity;
  await breed({
    m: Array(mine.length + places.length).fill(0.5),
    sigma: 0.05,
    lambda: 16,
    rounds: +rounds,
    cost: async (v) => (({ x, plan: p }) => ask({ x, p }))(make(v)).then((r) => r.cost),
    async each(m, best, round) {
      const { x, plan: p } = make(m),
        { cost } = await ask({ x, p });
      if (round % 5 === 0) console.log('   middle', cost.toFixed(4));
      if (cost < least) ((least = cost), await writeFile(WAY, JSON.stringify({ ...was, x, plan: p })));
    },
  });
  console.log('least', least);
  process.exit();
}
