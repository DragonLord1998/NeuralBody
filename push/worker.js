// The world of world.js beside the page, so that no picture waits for it.
// In:  { t: 'start', d, body, wasm, up }, { t: 'step', dt, hand, muscles }, { t: 'cube', size, mass }, { t: 'throw', force }, { t: 'reset' }, { t: 'up', tries }
// Out: { t: 'ready' }, { t: 'none', text }, { t: 'moment', time, q, active, ways, ... } for every sixtieth of a second
import { createWorld } from './world.js';

const EVERY = 1 / 60;
let world = null,
  owed = 0;

onmessage = async ({ data: m }) => {
  if (m.t === 'start') {
    try {
      world = await createWorld(m);
      postMessage({ t: 'ready' });
    } catch (e) {
      postMessage({ t: 'none', text: e.message });
    }
    return;
  }
  if (!world) return;
  if (m.t === 'cube') return world.cube(m);
  if (m.t === 'throw') return world.toss(m.force);
  if (m.t === 'reset') return world.reset();
  if (m.t === 'up') return void (world.brain.ways.stays = !m.tries); // whoever is down stays there, or tries to get up
  world.hand = m.hand;
  owed = Math.min(owed + m.dt, 3 * EVERY); // a device that cannot keep up shows it slower, and does not fall behind
  const began = performance.now();
  let some = 0;
  for (; owed >= EVERY; owed -= EVERY, some++) {
    world.step(EVERY);
    const { force, brain, touch, nq } = world,
      q = Float32Array.from(world.q),
      active = Float32Array.from(force.active),
      ways = m.muscles ? Float32Array.from(force.P) : null;
    postMessage(
      { t: 'moment', time: world.time, q, nq, active, ways, power: force.power, touch: { ...touch }, state: brain.tells, ms: (performance.now() - began) / (some + 1) },
      [q.buffer, active.buffer, ...(ways ? [ways.buffer] : [])],
    );
  }
  postMessage({ t: 'idle' });
};
postMessage({ t: 'here' });
