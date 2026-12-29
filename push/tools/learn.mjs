// Learns the habits of the brain (HABITS in ../brain.js) by being shoved: node learn.mjs [rounds] [workers] [newtons,...]
// Many brains, each a little different, are shoved in the same ways, and the next ones are bred from those that fall least (breed.mjs). Nothing else is changed: bones, muscles and floor stay as they are. Every round is written to learned.json beside this file.
import { writeFile } from 'node:fs/promises';
import { isMainThread, parentPort } from 'node:worker_threads';
import { HABITS } from '../brain.js';
import { shove, ways, worldWith } from './alex.mjs';
import { breed, crew } from './breed.mjs';

// how far each may go. All are looked at by their logarithm, or as they are where they can be 0 or less
const RANGE = {
  gain: [1, 6], edge: [0.002, 0.03], whirl: [0.001, 0.3], still: [0.5, 10], trunk: [0.1, 10], ease: [0.5, 60], limbs: [0.01, 1.5], weight: [40, 20000], height: [10, 2000], soon: [-0.05, 0.04],
  long: [0.18, 0.6], load: [0.0, 0.14], heavy: [-0.3, 0.8], lift: [0.02, 0.09], quick: [20, 120], foot: [1, 400], bend: [20, 250], out: [-0.03, 0.12], on: [0.7, 1.6], again: [0, 0.2], stiff: [0.01, 0.12], twice: [0, 0.4], apart: [0.09, 0.26], around: [0.8, 2], gently: [0.03, 1.5], knee: [0.1, 1.6], fold: [0.02, 30], hips: [0.2, 30], over: [0, 4], doubt: [0.002, 0.045], astray: [-0.06, 0.02], learns: [0.04, 0.5], most: [0.2, 3], settled: [0.05, 1],
}; // prettier-ignore
const keys = Object.keys(RANGE),
  straight = (k) => RANGE[k][0] <= 0,
  to = (k, v) => (straight(k) ? (v - RANGE[k][0]) / (RANGE[k][1] - RANGE[k][0]) : Math.log(v / RANGE[k][0]) / Math.log(RANGE[k][1] / RANGE[k][0])),
  from = (k, u) => (straight(k) ? RANGE[k][0] + u * (RANGE[k][1] - RANGE[k][0]) : RANGE[k][0] * (RANGE[k][1] / RANGE[k][0]) ** u);

/** how badly it went: 0 stands still at once */
export const bad = (r) => (r.fell ? 4 - 0.3 * Math.min(4, r.after) : 0.12 * r.steps + 0.15 * r.after + (r.still ? 0 : 0.5));

if (!isMainThread) {
  const world = await worldWith('alex');
  parentPort.on('message', ({ id, habits, shoves }) => {
    Object.assign(world.brain.habits, habits);
    parentPort.postMessage({ id, all: shoves.map((s) => shove(world, s, { after: 4 })) });
  });
  parentPort.postMessage({ ready: true });
} else {
  const [rounds = 30, many = undefined, newtons = '70,110,150'] = process.argv.slice(2),
    ask = crew(new URL(import.meta.url), [], many && +many),
    habitsOf = (x) => Object.fromEntries(keys.map((k, i) => [k, +from(k, x[i]).toPrecision(4)]));
  await breed({
    m: keys.map((k) => Math.max(0, Math.min(1, to(k, HABITS[k])))),
    rounds: +rounds,
    tries() {
      const turn = Math.random() * 6.28;
      return newtons.split(',').flatMap((force, f) => ways(6, turn + f * 0.5).map((way) => ({ way, force: +force, part: Math.random() < 0.7 ? 'chest' : 'hips' })));
    },
    async cost(x, shoves) {
      const { all } = await ask({ habits: habitsOf(x), shoves });
      return all.reduce((a, r) => a + bad(r), 0) / all.length;
    },
    each: (m) => writeFile(new URL('./learned.json', import.meta.url), JSON.stringify(habitsOf(m), null, 1)),
  });
  process.exit();
}
