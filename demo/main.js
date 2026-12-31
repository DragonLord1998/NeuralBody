// The demo: what lies under the skin of Alex and Sam, while they move. The stage and the drawing come from NeuralShaders, the movements from NeuralMotion,
// the characters from NeuralCharacterEngine; all three have to stand beside this folder, as they do online.
import { chips, createShow, el, segment, slider } from '../../NeuralShaders/show/show.js';
import { Rig, mixed, readMovement } from '../../NeuralMotion/js/play.js';
import { Moments } from '../../NeuralCharacterEngine/js/bones.js';
import { createFlesh } from '../js/flesh.js';
import { Life } from './life.js';

const MOVES = [
  ['idle_calm', 'Stand', 0],
  ['walk', 'Walk', 0.2],
  ['exercise_jog', 'Jog', 0.6],
  ['jumping_jack', 'Jumping jacks', 0.85],
  ['squat', 'Squats', 0.6],
  ['dance_groove', 'Dance', 0.45],
  ['dance_video', 'Dance from a video', 0.7],
  ['stretch', 'Stretch', 0.1],
]; // and how hard each works, 0 to 1
const CAPTURED = ['dance_video']; // from a person in a video, fitted to each body
const FIRST = 'walk',
  EVERY = 1 / 30, // seconds from one moment of the flesh to the next
  BLEND = 0.45;

const show = await createShow({ name: 'NeuralBody', what: 'What lies under the skin' });
if (show) start().catch((e) => (console.error(e), show.say('Something is missing', e.message)));

async function start() {
  const life = new Life(),
    moments = new Moments(),
    files = new Map(),
    people = new Map(),
    set = { soft: 1, muscles: 1, on: true };
  let who = null, // { rig, mesh, drawing, flesh }
    whose = 'alex',
    now = null, // { m, t, at }
    from = null,
    u = 1,
    work = 0,
    clock = 0, // seconds of the world
    since = 0,
    asked = 0;

  const movement = async (name) => {
    const file = CAPTURED.includes(name) ? `captured/${name}${whose === 'alex' ? '.alex' : ''}` : `motions/${name}`;
    if (!files.has(file)) {
      const r = await fetch(new URL(`../../NeuralMotion/${file}.motion.json`, import.meta.url));
      if (!r.ok) throw Error(`${name} could not be loaded. It lies in NeuralMotion, which has to stand beside this folder.`);
      files.set(file, readMovement(await r.json()));
    }
    return files.get(file);
  };
  const person = async (name) => {
    if (!people.has(name)) {
      const { mesh, drawing } = await show.character(name),
        { points, normals, faces, joints } = mesh,
        flesh = await createFlesh({ character: new URL(`../flesh/${name}.flesh`, import.meta.url), points, normals, faces, names: joints });
      flesh.furnish([], { floor: 0 });
      people.set(name, { rig: new Rig(mesh), mesh, drawing, flesh });
    }
    whose = name;
    if (now && CAPTURED.includes(now.m.name)) {
      const m = await movement(now.m.name);
      if (whose === name && m.name === now.m.name) now = { ...now, m };
    }
    if (whose !== name) return;
    who = people.get(name);
    Object.assign(who.flesh, { softness: set.soft, muscles: set.muscles });
    moments.clear();
  };
  const strides = new Map(), // how far each of them gets with each movement
    stride = (m) => {
      const key = `${who.rig.tall} ${m.name}`;
      if (!strides.has(key)) strides.set(key, who.rig.stride(m));
      return strides.get(key);
    };
  const poseOf = ({ m, t, at }) => {
    const p = m.at(t, { ahead: stride(m) });
    p.hips[0] += at[0];
    p.hips[2] += at[1];
    return p;
  };
  async function choose(name) {
    const mine = ++asked,
      m = await movement(name);
    if (mine !== asked) return;
    const begin = m.at(0).hips,
      hips = now ? poseOf(now).hips : [0, 0, 0];
    from = now;
    u = now ? 0 : 1;
    now = { m, t: 0, at: [hips[0] - begin[0], hips[2] - begin[2]] };
    work = MOVES.find(([n]) => n === name)[2];
    effort.set(work);
    list.set(name);
  }

  // ---- the panel ----
  const list = chips(MOVES, FIRST, choose, 'Movement'),
    effort = slider({ label: 'Effort', value: 0, ends: ['At rest', 'As hard as it gets'], on: (v) => (work = v) }),
    sign = (name) => {
      const dd = el('dd', { textContent: '…' });
      return [dd, el('div', {}, el('dt', { textContent: name }), dd)];
    },
    [beat, beats] = sign('heartbeats a minute'),
    [rate, rates] = sign('breaths a minute'),
    [deep, deeps] = sign('each breath');

  await Promise.all([person('alex'), choose(FIRST)]);
  show.panel(
    el('dl', { className: 'signs' }, beats, rates, deeps),
    list,
    effort,
    el(
      'div',
      { className: 'two' },
      slider({ label: 'Softness', min: 0.5, max: 2.5, step: 0.05, value: 1, text: (v) => `${v.toFixed(1)} ×`, on: (v) => (who.flesh.softness = set.soft = v) }),
      slider({ label: 'Muscles', min: 0, max: 2, step: 0.05, value: 1, text: (v) => (v ? `${v.toFixed(1)} ×` : 'none'), on: (v) => (who.flesh.muscles = set.muscles = v) }),
    ),
    el(
      'div',
      { className: 'two' },
      segment([['on', 'Alive'], ['off', 'Stiff']], 'on', (v) => (set.on = v === 'on'), 'Compare'),
      segment([['alex', 'Alex'], ['sam', 'Sam']], 'alex', person, 'Character'),
    ),
    el('a', { className: 'more', href: 'push/', textContent: 'Push Alex over with a cube' }),
  );

  let told = 0;
  const step = (dt) => {
    clock += dt;
    now.t += dt;
    if (!now.m.loop && now.t >= now.m.long + 0.7) {
      from = { ...now };
      now.t = u = 0;
    }
    u = Math.min(1, u + dt / BLEND);
    const w = u * u * (3 - 2 * u),
      bones = who.rig.bones(w < 1 && from ? mixed(poseOf(from), poseOf(now), w) : poseOf(now)),
      { litres, values } = life.step(work, dt);
    moments.add({ time: clock, bones });
    who.flesh.moment({ time: clock, bones: bones.slice(), air: litres, values, arms: true });
  };
  show.run((dt) => {
    for (since += dt; since >= EVERY; since -= EVERY) step(EVERY);
    const at = moments.at(dt);
    if (!at) return null;
    const { rig, drawing, flesh } = who,
      skin = flesh.at(at.time);
    drawing.pose(at.bones);
    drawing.eyes({ blink: true });
    if (!set.on) {
      if (who.shown) (drawing.offset(null), drawing.values({ blood: 0, sweat: 0, tense: null }));
      who.shown = false;
    } else if (skin) {
      drawing.offset(skin.offset, skin.normals);
      if (skin.values || !who.shown) drawing.values((who.values = { ...who.values, ...skin.values }));
      who.shown = true;
    }
    if (clock - told > 0.5) {
      told = clock;
      beat.textContent = Math.round(life.beat);
      rate.textContent = Math.round(life.rate);
      deep.textContent = `${life.depth.toFixed(1)} l`;
    }
    const [head, l, r] = ['head', 'foot_l', 'foot_r'].map((role) => rig.where(role)),
      middle = [0, 2].map((k) => (2 * head[k] + l[k] + r[k]) / 4);
    return { things: [drawing], tall: rig.height, middle, places: ['head', 'hand_l', 'hand_r', 'foot_l', 'foot_r'].map((role) => rig.where(role)) };
  });
  globalThis.demo = { show, choose, person, life, set, get who() { return who; }, get now() { return now; } }; // for tests
}
