// The body that stands by its muscles (push/), without a page: node tests/push.mjs [numbers,...]
// NeuralShaders, NeuralMotion and NeuralCharacterEngine beside this folder
import { readFile } from 'node:fs/promises';
import { Model } from '../push/model.js';
import { shove, ways, worldWith } from '../push/tools/alex.mjs';

const only = process.argv[2]?.split(',').map(Number),
  world = await worldWith('alex'),
  { brain, mj, m, data, nv, nq } = world;
let bad = 0,
  number = 0;
const check = (name, ok, say = '') => (console.log(`${ok ? 'ok ' : 'NOT'} ${name}  ${say}`), (bad += !ok)),
  part = async (f) => (++number, (!only || only.includes(number)) && (await f()));

// 1: what the brain believes about its own weight is what physics says
await part(() => {
  let r = 1;
  const some = () => ((r = (r * 16807) % 2147483647) / 2147483647) * 2 - 1;
  world.reset();
  world.step(0.3);
  data.qvel.set(Array.from({ length: nv }, some));
  mj.mj_forward(m, data);
  const all = nv + 6,
    full = new mj.DoubleBuffer(all * all),
    me = new Model(world.body);
  mj.mj_fullM(m, data, full);
  const M = full.GetView();
  me.set(data.qpos.slice(0, nq), data.qvel.slice(0, nv));
  me.dynamics();
  let [e, f] = [0, 0];
  for (let i = 0; i < nv; i++) {
    f = Math.max(f, Math.abs(data.qfrc_bias[i] - data.qfrc_spring[i] - me.h[i]));
    for (let j = 0; j < nv; j++) e = Math.max(e, Math.abs(M[all * i + j] - (i === j ? m.dof_armature[i] : 0) - me.M[nv * i + j]));
  }
  check('weights and forces of all joints are those of MuJoCo', e < 1e-3 && f < 0.01, `${e.toExponential(1)} kg m2, ${f.toExponential(1)} N`);
});

// 2: nothing holds the body: forces come from muscles and the floor only
await part(() => {
  world.reset();
  let held = 0,
    most = 0;
  for (let t = 0; t < 4; t += 0.05) {
    world.step(0.05);
    held = Math.max(held, ...data.qfrc_applied.slice(0, 6).map(Math.abs), ...data.xfrc_applied.slice(6, 6 * world.box).map(Math.abs));
    most = Math.max(most, ...world.force.active);
  }
  const far = Math.hypot(world.model.com[0], world.model.com[2]);
  check('stands for 4 s by its muscles, with nerves that are 0.09 s late', brain.mode === 'stand' && world.model.com[1] > 0.95 * brain.high && !brain.steps, `sways ${(100 * far).toFixed(1)} cm, the hardest muscle pulls with ${Math.round(100 * most)} %`);
  check('nothing pulls or holds it from outside', held === 0);
});

// 3: shoves, many, as which side it stays up from changes with the smallest thing. In a world of their own: what is left in one from before is such a thing
await part(async () => {
  const world = await worldWith('alex');
  for (const [force, least] of [[60, 58], [90, 44], [120, 18]]) {
    const all = ['chest', 'hips'].flatMap((part) => [0, 0.2].flatMap((turn) => ways(16, turn).map((way) => shove(world, { way, force, part }, { after: 5 })))),
      good = all.filter((a) => !a.fell);
    check(`${force} N against chest and hips for 0.2 s, each from 32 sides`, good.length >= least, `${good.length} of 64 stay up for 5 s, ${good.filter((a) => a.steps < 2).length} of them with one step or none`);
  }
});

// 4 and 5: down, and there it lies still. On the page it stays down unless told to try and get up, as that cannot be relied on yet
for (const [name, way] of [['forward', [0, 1]], ['backward', [0, -1]]])
  await part(() => {
    brain.ways.stays = true;
    world.reset();
    world.step(0.4);
    world.push = { part: brain.index.chest, force: [300 * way[0], 0, 300 * way[1]] };
    world.step(0.25);
    world.push = null;
    world.step(5);
    const speed = Math.hypot(...world.model.vel);
    check(`knocked down ${name} it falls and then lies still`, brain.tells === 'lies' && world.model.com[1] < 0.3 && speed < 0.05, `${brain.tells}, ${(100 * speed).toFixed(1)} cm/s`);
  });

// 6: the cube
await part(() => {
  world.reset();
  world.cube({ size: 0.2, mass: 5 });
  let [most, deep] = [0, 0];
  world.hand = { at: [0, 1.15, 0.12], force: 40 };
  data.qpos.set([0, 1.15, 0.45], nq);
  for (let t = 0; t < 1.2; t += 0.02) {
    world.step(0.02);
    ((most = Math.max(most, world.touch.force)), (deep = Math.max(deep, world.touch.deep)));
  }
  world.hand = null;
  check('the cube is stopped by flesh, and flesh gives way to it', most > 20 && deep > 0.003 && deep < 0.08, `${Math.round(most)} N, ${(1000 * deep).toFixed(0)} mm deep`);
  world.reset();
  world.cube({ size: 0.15, mass: 3 });
  data.qpos.set([0.1, 1.2, 1.2], nq);
  world.toss(200);
  const fast = Math.hypot(...data.qvel.slice(nv, nv + 3));
  world.step(0.3);
  check('a thrown cube hits and bounces off', data.qvel[nv + 2] > -0.6 * fast && data.qpos[nq + 2] > 0, `${fast.toFixed(1)} m/s, then ${Math.hypot(...data.qvel.slice(nv, nv + 3)).toFixed(1)}`);
});

// 7: fast enough for a phone, which has about a third of the speed of this computer
await part(() => {
  world.reset();
  const began = performance.now();
  world.step(2);
  const ms = performance.now() - began;
  check('two seconds of the world take less than one', ms < 1000, `${ms.toFixed(0)} ms`);
});

// 8: told to get up, it comes onto one knee by its muscles from how it really lay after two falls. How often it stands in the end is for push/tools/chain.mjs to count
await part(async () => {
  const lying = JSON.parse(await readFile(new URL('../push/tools/lying.json', import.meta.url)));
  let high = 0;
  brain.ways.stays = false;
  for (const n of [2, 9]) {
    const q = Float64Array.from(lying[n]);
    world.reset(q);
    brain.me.set(q, new Float64Array(nv));
    world.hand = null;
    brain.mode = 'fall';
    for (let t = 0; t < 30; t += 0.1) (world.step(0.1), (high = Math.max(high, world.model.com[1])));
  }
  brain.ways.stays = true;
  check('lying after a fall it gets at least onto one knee', high > 0.5, `weight ${high.toFixed(2)} m above the floor`);
});

console.log(bad ? `${bad} wrong` : 'all right');
process.exit(bad ? 1 : 0);
