// Fly a cube into Alex. Physics, muscles and the brain run in a worker (worker.js), the flesh in its own (../js/flesh.js); here are the picture and the hands.
import { createShow, el, segment, slider } from '../../NeuralShaders/show/show.js';
import { Rig } from '../../NeuralMotion/js/play.js';
import { Moments } from '../../NeuralCharacterEngine/js/bones.js';
import { createFlesh } from '../js/flesh.js';
import { skinOf } from '../js/skin.js';
import { Life } from '../demo/life.js';
import { createBlocks, LOOKS } from './blocks.js';
import { bodyOf } from './body.js';
import { createCube, createMuscles } from './draw.js';
import { orderOf } from './model.js';

const KEYS = { KeyW: [0, 0, 1], KeyS: [0, 0, -1], KeyA: [-1, 0, 0], KeyD: [1, 0, 0], KeyE: [0, 1, 0], KeyQ: [0, -1, 0] }, // right, up, away from the eye
  FLIES = 1.3, // m/s with a key
  ROOM = 2.4, // metres from Alex that the cube may be away
  EVERY = 1 / 30, // seconds from one moment of the flesh to the next
  WEAR = { bare: 1, underwear: { colour: [0.05, 0.075, 0.12], grow: 5 } }; // shorts and a fitted top
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

const show = await createShow({ name: 'NeuralBody', what: 'Push Alex' });
if (show) start().catch((e) => (console.error(e), show.say('Something is missing', e.message)));

async function start() {
  const { stage } = show,
    { device, options } = stage,
    { mesh, drawing } = await show.character('alex'),
    rig = new Rig(mesh);
  drawing.look(WEAR);
  show.say('Getting ready', 'Muscles, bones and flesh are on the way.');
  const { points, normals, faces, joints } = mesh,
    file = new URL('../flesh/alex.flesh', import.meta.url).href,
    { d } = await skinOf(file, { points, normals, faces }),
    body = bodyOf(d, mesh, rig),
    order = orderOf(body),
    names = body.parts.map((p) => p.name),
    up = await (await fetch(new URL('up.json', import.meta.url))).json(),
    cube = await createCube(device, options),
    [flesh, muscles, sim] = await Promise.all([
      createFlesh({ character: file, points, normals, faces, names: joints, bears: 6 }),
      createMuscles(device, options, d, cube),
      begin({ t: 'start', d, body, up: { ...up, stays: true }, wasm: new URL('lib/mujoco.wasm', import.meta.url).href }),
    ]);
  flesh.furnish([], { floor: 0 });

  const life = new Life({ quick: 3 }),
    moments = new Moments(),
    set = { force: 150, size: 0.2, mass: 5, muscles: false, tries: false, solid: false, without: new Set(), cut: 0.25 },
    keys = new Set(),
    hand = { at: [0.62, 1.2, 0.5], force: set.force },
    dragging = new Map();
  let now = null, // the newest moment of the world
    owed = 0,
    waits = false,
    since = 0,
    work = 0,
    told = 0,
    most = 0,
    blocks = null, // Alex in solid blocks, from the first time somebody wants to see them
    turnTo = null; // the eye goes there by itself, once, to look into the cut

  sim.onmessage = ({ data: m }) => {
    if (m.t === 'idle') return void (waits = false);
    if (m.t !== 'moment') return;
    now = m;
    since += 1 / 60;
    // part of what the body can give for minutes, some 250 W of the muscles
    work += (clamp(m.power / 250, 0, 1) - work) * (1 - Math.exp(-1 / 60 / 1.5));
    const bones = rig.bones(poseOf(m.q));
    moments.add({ time: m.time, bones, m });
    if (since < EVERY - 1e-6) return;
    const { litres, values } = life.step(work, since);
    since = 0;
    flesh.moment({ time: m.time, bones: bones.slice(), air: litres, values, arms: true, active: m.active, holds: [{ matrix: rowsOf(m.q, m.nq), box: [0, 0, 0, set.size, set.size, set.size] }] });
  };

  // the numbers of the physics -> a pose as NeuralMotion has it: how every part is turned in the room
  const turns = new Float64Array(4 * names.length);
  function poseOf(q) {
    for (const { part, q: a, ball, many } of order) {
      const { up: p, axes } = body.parts[part];
      let t;
      if (p < 0) t = [q[3], q[4], q[5], q[6]];
      else {
        t = turns.subarray(4 * p, 4 * p + 4);
        if (ball && many) t = times(t, q.subarray(a, a + 4));
        else for (let j = 0; j < many; j++) t = times(t, [Math.cos(q[a + j] / 2), ...axes[j].map((v) => v * Math.sin(q[a + j] / 2))]);
      }
      turns.set(t, 4 * part);
    }
    return { roles: names, turns: turns.map((_, i) => turns[i % 4 === 3 ? i - 3 : i + 1]), hips: [q[0], q[1], q[2]].map((v) => v / rig.tall) };
  }

  // ---- the panel ----
  const say = (text, name) => {
      const dd = el('dd', { textContent: '…' });
      return [dd, el('div', {}, el('dt', { textContent: name }), dd)];
    },
    [push, pushes] = say('', 'newtons on the skin'),
    [dent, dents] = say('', 'deep in the flesh'),
    [does, doing] = say('', 'Alex'),
    mass = (u) => 40 ** u, // 1 to 40 kg
    strong = (u) => 20 * 30 ** u, // 20 to 600 N
    round = (v) => (v < 10 ? v.toFixed(1) : String(Math.round(v / 5) * 5)),
    tell = () => sim.postMessage({ t: 'cube', size: set.size, mass: set.mass });
  // what shows: the skin, the muscles through it, or the solid blocks, which can be cut open and taken away one stuff after the other
  const edge = (u) => (u ? 0.17 - 0.34 * u : 9), // metres to the left of the middle of the body
    tellBlocks = () => blocks?.show({ kinds: Object.fromEntries([...set.without].map((k) => [k, false])), cut: edge(set.cut) }),
    looks = segment([['skin', 'Skin'], ['muscles', 'Muscles at work'], ['solid', 'Blocks']], 'skin', look, 'What shows'),
    stuffs = el(
      'div',
      { className: 'rail stuffs', role: 'group', ariaLabel: 'What the blocks are made of' },
      ...Object.entries(LOOKS).map(([k, [name, colour]]) => {
        const b = el('button', { onclick: () => (set.without.delete(k) || set.without.add(k), (b.ariaPressed = String(!set.without.has(k))), tellBlocks()) }, el('i'), name);
        b.firstChild.style.background = `rgb(${colour.map((v) => Math.round(255 * Math.min(1, v) ** (1 / 2.2)))})`;
        b.ariaPressed = 'true';
        return b;
      }),
    ),
    inside = el(
      'div',
      { className: 'inside', hidden: true },
      stuffs,
      slider({
        label: 'Cut open',
        value: set.cut,
        text: (u) => {
          const cm = Math.round(100 * edge(u));
          return !u ? 'Whole' : cm ? `${Math.abs(cm)} cm ${cm > 0 ? 'left' : 'right'} of the middle` : 'Down the middle';
        },
        on: (u) => ((set.cut = u), tellBlocks()),
      }),
      el('p', { className: 'small', textContent: 'Solid blocks. Here they only follow the skin and the bones; the slow simulation has a page of its own, linked below.' }),
    );
  let coming = null;
  async function look(v) {
    set.muscles = v === 'muscles';
    set.solid = v === 'solid';
    inside.hidden = !set.solid;
    if (!set.solid || blocks) return;
    coming ??= createBlocks(device, options, { file: new URL('../flesh/alex.blocks', import.meta.url).href, joints, points: points.length / 3 });
    try {
      const made = await coming;
      if (blocks) return;
      blocks = made;
      await tellBlocks();
      turnTo = 1.4;
    } catch (e) {
      console.error(e);
      coming = null;
      looks.set('skin');
      look('skin');
      hint.textContent = `The blocks could not be loaded. ${e.message}`;
      hint.className = '';
      hint.hidden = false;
    }
  }
  show.panel(
    el('dl', { className: 'signs' }, pushes, dents, doing),
    el(
      'div',
      { className: 'does' },
      el('button', { textContent: 'Throw it', onclick: () => sim.postMessage({ t: 'throw', force: set.force }) }),
      el('button', { textContent: 'Start again', onclick: again }),
      el('button', { className: 'folds', textContent: 'Sliders', onclick: () => show.grip.click() }), // on a phone the picture comes first
    ),
    slider({ label: 'How hard it pushes', value: Math.log(set.force / 20) / Math.log(30), text: (u) => `${Math.round(strong(u) / 5) * 5} N`, ends: ['A nudge', 'A shove by two people'], on: (u) => (hand.force = set.force = strong(u)) }),
    el(
      'div',
      { className: 'two' },
      slider({ label: 'Size', min: 0.08, max: 0.4, step: 0.01, value: set.size, text: (v) => `${Math.round(v * 100)} cm`, on: (v) => ((set.size = v), tell()) }),
      slider({ label: 'Weight', value: Math.log(set.mass) / Math.log(40), text: (u) => `${round(mass(u))} kg`, on: (u) => ((set.mass = mass(u)), tell()) }),
    ),
    looks,
    inside,
    segment([['off', 'Stays down'], ['on', 'Tries to get up']], 'off', (v) => sim.postMessage({ t: 'up', tries: (set.tries = v === 'on') }), 'After a fall'),
    el('p', { className: 'keys', textContent: 'Drag the cube, and scroll while you hold it to move it nearer or farther. Or fly it: W A S D, Q down, E up.' }),
    el('a', { className: 'more', href: '../chest/', textContent: 'The slow simulation of the chest' }),
    el('a', { className: 'more', href: '../', textContent: 'Soft tissue, breath and sweat' }),
  );
  const hint = el('p', { id: 'hint', textContent: 'Drag the cube into Alex. A second finger moves it nearer or farther. Drag beside it to turn.' });
  const down = () => (set.tries ? 'Down. Alex tries to get up by muscles alone. Most tries fail so far.' : 'Down. Start again puts Alex back on both feet.');
  hint.className = 'first';
  document.body.append(hint);
  if (show.root.dataset.side === 'bottom') show.grip.click();
  function again() {
    sim.postMessage({ t: 'reset' });
    Object.assign(hand, { at: [0.62, 1.2, 0.5] });
    moments.clear();
  }

  // ---- hands: whoever begins on the cube moves it, all others turn the picture as in every demo ----
  const { canvas } = show,
    old = { down: canvas.onpointerdown, move: canvas.onpointermove, up: canvas.onpointerup },
    seen = (p) => {
      // -> pixels, and metres of a pixel there
      const v = stage.last,
        r = p.map((x, i) => x - v.eye[i]),
        ahead = v.ahead,
        far = dot(r, ahead),
        [W, H] = [canvas.clientWidth, canvas.clientHeight],
        x = dot(r, v.right) / (far * v.t * v.wide) + v.cx,
        y = dot(r, v.up) / (far * v.t) + v.cy;
      return { x: ((x + 1) / 2) * W, y: ((1 - y) / 2) * H, far, pixel: (2 * far * v.t) / H };
    },
    box = canvas.getBoundingClientRect.bind(canvas),
    cubeAt = () => (now ? [...now.q.subarray(now.nq, now.nq + 3)] : hand.at),
    move = (right, upward, away) => {
      const v = stage.last,
        flat = [v.ahead[0], 0, v.ahead[2]],
        l = Math.hypot(...flat) || 1;
      hand.at = hand.at.map((p, i) => p + v.right[i] * right + (i === 1 ? upward : 0) + (flat[i] / l) * away);
      hold();
    },
    hold = () => {
      const [x, z] = stage.middle,
        r = Math.hypot(hand.at[0] - x, hand.at[2] - z),
        s = Math.min(1, ROOM / Math.max(r, 1e-6));
      hand.at = [x + (hand.at[0] - x) * s, clamp(hand.at[1], set.size / 2, 2.3), z + (hand.at[2] - z) * s];
    };
  canvas.onpointerdown = (e) => {
    const b = box();
    if (dragging.size) {
      canvas.setPointerCapture(e.pointerId);
      return dragging.set(e.pointerId, { x: e.clientX, y: e.clientY, second: true });
    }
    if (now && stage.last && e.button !== 2) {
      const at = cubeAt(),
        s = seen(at),
        reach = Math.max((set.size * 0.75) / s.pixel, e.pointerType === 'mouse' ? 14 : 34);
      if (Math.hypot(e.clientX - b.left - s.x, e.clientY - b.top - s.y) < reach) {
        canvas.setPointerCapture(e.pointerId);
        hand.at = at;
        hint.hidden = true;
        canvas.style.cursor = 'grabbing';
        return dragging.set(e.pointerId, { x: e.clientX, y: e.clientY });
      }
    }
    old.down(e);
  };
  canvas.onpointermove = (e) => {
    const was = dragging.get(e.pointerId);
    if (!was) return old.move(e);
    const { pixel } = seen(hand.at),
      [dx, dy] = [(e.clientX - was.x) * pixel, (e.clientY - was.y) * pixel];
    if (was.second) move(0, 0, -dy * 1.5);
    else move(dx, -dy, 0);
    Object.assign(was, { x: e.clientX, y: e.clientY });
  };
  canvas.onpointerup = canvas.onpointercancel = (e) => {
    const was = dragging.get(e.pointerId);
    if (!was) return old.up(e);
    dragging.delete(e.pointerId);
    if (!was.second) (dragging.clear(), (canvas.style.cursor = ''));
  };
  canvas.addEventListener(
    'wheel',
    (e) => {
      if (!dragging.size) return;
      (e.preventDefault(), e.stopImmediatePropagation(), move(0, 0, -e.deltaY * (e.deltaMode ? 0.03 : 0.0012)));
    },
    { passive: false, capture: true },
  );
  addEventListener('keydown', (e) => {
    if (!(e.code in KEYS) || e.metaKey || e.ctrlKey || e.altKey) return;
    (e.preventDefault(), keys.add(e.code));
  });
  addEventListener('keyup', (e) => keys.delete(e.code));
  addEventListener('blur', () => keys.clear());

  show.run((dt) => {
    if (keys.size && stage.last) {
      const go = [0, 0, 0];
      for (const k of keys) KEYS[k].forEach((v, i) => (go[i] += v * FLIES * dt));
      move(...go);
    }
    owed = Math.min(owed + dt, 0.1);
    if (!waits) {
      waits = true;
      sim.postMessage({ t: 'step', dt: owed, hand, muscles: set.muscles });
      owed = 0;
    }
    const at = moments.at(dt);
    if (!at) return null;
    const skin = flesh.at(at.time),
      { m } = at.to;
    drawing.pose(at.bones);
    drawing.eyes({ blink: true });
    if (skin) {
      drawing.offset(skin.offset, skin.normals);
      if (skin.values) drawing.values(skin.values);
    }
    cube.place(rowsOf(blend(at), m.nq), set.size, clamp(m.touch.force / 150, 0, 1));
    muscles.set(set.muscles ? m.ways : null, m.active);
    most = Math.max(most * Math.exp(-dt / 0.7), m.touch.force);
    if ((told += dt) > 0.15) {
      told = 0;
      push.textContent = most > 1 ? Math.round(most) : 0;
      dent.textContent = `${(m.touch.deep * 1000).toFixed(0)} mm`;
      does.textContent = m.state;
      const lost = m.state === 'lies';
      if (lost !== (hint.textContent === down())) ((hint.hidden = !lost), (hint.className = ''), (hint.textContent = lost ? down() : ''));
    }
    const tall = rig.height,
      hips = rig.where('hips');
    const solid = set.solid && blocks?.faces > 0;
    if (solid) {
      blocks.pose(at.bones, skin?.offset, m.active);
      const { eye } = stage;
      if (dragging.size || eye.yaw !== (turnTo?.last ?? eye.yaw)) turnTo = null; // whoever turns it themselves is right
      if (turnTo !== null) {
        const to = turnTo.to ?? turnTo;
        eye.yaw += (to - eye.yaw) * Math.min(1, dt * 4);
        turnTo = Math.abs(to - eye.yaw) < 0.01 ? null : { to, last: eye.yaw };
      }
    }
    return { things: [solid ? blocks : drawing, cube, muscles], tall, middle: [hips[0], hips[2]], wide: 0.95, places: ['head', 'hand_l', 'hand_r', 'foot_l', 'foot_r'].map((r) => rig.where(r)) };
  });

  // the cube between two moments
  function blend({ time, from, to }) {
    const u = to.time > from.time ? clamp((time - from.time) / (to.time - from.time), 0, 1) : 1;
    return to.m.q.map((v, i) => from.m.q[i] + (v - from.m.q[i]) * u);
  }
  globalThis.demo = { show, set, hand, life, flesh, rig, body, again, sim, get blocks() { return blocks; }, where: () => { const s = seen(cubeAt()), b = box(); return [s.x + b.left, s.y + b.top]; }, get now() { return now; } }; // for tests
}

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const times = ([w, x, y, z], [p, i, j, k]) => [w * p - x * i - y * j - z * k, w * i + x * p + y * k - z * j, w * j - x * k + y * p + z * i, w * k + x * j - y * i + z * p];

// 12 numbers, three rows, from the cube into the room
function rowsOf(q, o) {
  let [x, y, z, w, i, j, k] = q.subarray(o, o + 7);
  const l = Math.hypot(w, i, j, k) || 1;
  [w, i, j, k] = [w / l, i / l, j / l, k / l];
  return [
    1 - 2 * (j * j + k * k), 2 * (i * j - k * w), 2 * (i * k + j * w), x,
    2 * (i * j + k * w), 1 - 2 * (i * i + k * k), 2 * (j * k - i * w), y,
    2 * (i * k - j * w), 2 * (j * k + i * w), 1 - 2 * (i * i + j * j), z,
  ]; // prettier-ignore
}

// the worker with the world in it, as soon as it is ready
function begin(message) {
  const worker = new Worker(new URL('worker.js', import.meta.url), { type: 'module' });
  return new Promise((good, bad) => {
    worker.onerror = (e) => bad(Error(e.message || 'The physics could not be loaded.'));
    worker.onmessage = ({ data }) => {
      if (data.t === 'here') worker.postMessage(message);
      else if (data.t === 'ready') good(worker);
      else if (data.t === 'none') bad(Error(data.text));
    };
  });
}
