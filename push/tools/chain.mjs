// The whole way up from how Alex really lay after a fall, with as many goes as it takes: node chain.mjs [how many] [seconds]
// Only who is still on both feet ten seconds later has got up
import { readFile } from 'node:fs/promises';
import { isMainThread, parentPort } from 'node:worker_threads';
import { worldWith } from './alex.mjs';
import { crew } from './breed.mjs';
const LYING = JSON.parse(await readFile(new URL('./lying.json', import.meta.url))),
  [many = 48, seconds = 60] = process.argv.slice(2).map(Number);
if (!isMainThread) {
  const world = await worldWith('alex'),
    { brain } = world;
  parentPort.on('message', ({ id, q }) => {
    const is = Float64Array.from(q);
    world.reset(is);
    brain.me.set(is, new Float64Array(brain.me.nv));
    world.hand = null;
    brain.mode = 'fall';
    let [t, up, best, goes, was] = [0, 0, 0, 0, 'fall'];
    const ends = [];
    for (; t < seconds && up < 10; t += 0.05) {
      world.step(0.05);
      if (brain.mode === 'up' && was !== 'up') (goes++, (best = 0));
      if (brain.mode === 'up') best = brain.ways.u;
      else if (was === 'up' && brain.mode === 'fall') ends.push(+best.toFixed(1));
      up = brain.mode === 'stand' && world.model.com[1] > 0.85 * brain.high ? up + 0.05 : 0;
      was = brain.mode;
    }
    parentPort.postMessage({ id, t, stood: up >= 10, goes, ends });
  });
  parentPort.postMessage({ ready: true });
} else {
  const ask = crew(new URL(import.meta.url), process.argv.slice(2)),
    got = await Promise.all(LYING.slice(0, many).map((l) => ask({ q: l.q || l }))),
    up = got.filter((r) => r.stood);
  console.log(`${up.length} of ${got.length} stood up. Seconds:`, up.map((r) => r.t.toFixed(0)).sort((a, b) => a - b).join(' '), '| goes', up.map((r) => r.goes).join(' '));
  console.log('goes ended at second', got.flatMap((r) => r.ends).sort((a, b) => a - b).join(' '));
  process.exit();
}
