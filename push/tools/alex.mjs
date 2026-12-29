// Somebody and the world around, without a page: for tests and for tools/learn.mjs. NeuralShaders, NeuralMotion and NeuralCharacterEngine beside this repo
import { readFile } from 'node:fs/promises';
import { Rig } from '../../../NeuralMotion/js/play.js';
import { readCharacter } from '../../../NeuralShaders/src/glb.js';
import { load, read } from '../../js/tissue.js';
import { bodyOf } from '../body.js';
import { createWorld } from '../world.js';

const at = (path) => new URL(path, import.meta.url);

export async function somebody(name = 'alex') {
  const glb = await readFile(at(`../../../NeuralCharacterEngine/examples/${name}.glb`)),
    mesh = readCharacter(glb.buffer.slice(glb.byteOffset, glb.byteOffset + glb.byteLength)),
    rig = new Rig(mesh);
  const d = read(await load(await readFile(at(`../../flesh/${name === 'alex' ? 'alex.other' : name}.flesh`))));
  return { mesh, rig, d, body: bodyOf(d, mesh, rig) };
}
export const worldWith = async (name, habits, up) => {
  const { d, body, rig, mesh } = await somebody(name);
  up ??= up === null ? null : JSON.parse(await readFile(at('../up.json')));
  return Object.assign(await createWorld({ d, body, habits, up }), { rig, mesh, d });
};

/** a shove at a part: { part, way: [x, z], force, long } -> what became of it. after: seconds that are looked at */
export function shove(world, { part = 'chest', way, force, long = 0.2 }, { after = 4, each = null } = {}) {
  const { brain } = world;
  world.reset();
  world.step(0.6);
  world.push = { part: brain.index[part], force: [force * way[0], 0, force * way[1]] };
  world.step(long);
  world.push = null;
  let still = 0;
  for (let t = 0; t < after; t += 0.04) {
    world.step(0.04);
    each?.(t);
    if (brain.mode !== 'stand' || world.model.com[1] < 0.55 * brain.high || !(world.model.com[1] < 3)) return { fell: true, after: t, steps: brain.steps };
    still = Math.hypot(...world.model.vel) < 0.06 && !brain.swing && !brain.shift ? still + 0.04 : 0;
    if (still > 0.7) return { fell: false, after: t, steps: brain.steps, still: true };
  }
  return { fell: false, after, steps: brain.steps, still: false };
}
export const ways = (many, first = 0) => Array.from({ length: many }, (_, i) => [Math.sin(first + (2 * Math.PI * i) / many), Math.cos(first + (2 * Math.PI * i) / many)]);
