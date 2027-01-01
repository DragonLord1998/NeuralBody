// Alex's chest as the slow simulation has it (train/chest.py), played back as a mix of shapes, and as the small network has it that learned from it (net.js).
import { chips, createShow, el, segment, slider } from '../../NeuralShaders/show/show.js';
import { createTrunk } from './draw.js';
import { readMoves } from './moves.js';
import { readLower } from './lower.js';
import { readNet } from './net.js';
import { createStrap } from './strap.js';

const SAYS = {
  press: ['Glass', 'Alex is moved 6 cm into a pane of glass, waits, and goes back. The flesh has to go sideways.'],
  arms: ['Arms', 'Two upper arms come in by 7 cm from the sides, wait, and go back.'],
  twist: ['Twist', '20 degrees to each side, then a dead stop. The flesh comes late and swings on.'],
  run: ['Run', '4 cm up and down, 2.7 times a second, as in a run without a bra. The tips travel 20 cm.'],
  hop: ['Hop', 'The same twice a second, about as fast as the breasts swing by themselves.'],
  lean: ['Lean', '80 degrees forward. In the footage we compare with, the flesh hangs lower still.'],
};
const BELOW = {
  walk: ['Walk', 'The thighs swing past each other, and the seat follows each step.'],
  jog: ['Jog', 'Every step sends a wave through seat and thighs.'],
  jump: ['Jump', 'Belly, seat and thighs arrive after the bones do, and swing out.'],
  squat: ['Squat', 'Buttocks and thighs pull and get firm, the skin of the seat is drawn tight, and the belly folds.'],
  chair_sit: ['Sit', 'Seat and thighs are pressed flat on a chair, spread sideways, and come back.'],
};
// movements that the network never saw; `made`: put together by chance
const NEW = { walk_brisk: 'Brisk walk', dance_groove: 'Dance', dance_video: 'Dance from a video', turn_right: 'Turn', pillow_shake: 'Shake a pillow', drawer_low: 'Low drawer', sofa_lie: 'Lie down', made_28: 'Wild 1', made_29: 'Wild 2', made_30: 'Wild 3', strap: 'Strap', force_60: 'Pushes 1', force_61: 'Pushes 2', force_62: 'Pushes 3', force_63: 'Pushes 4', force_64: 'Pushes 5', force_65: 'Pushes 6' };
const NEW_BELOW = { walk_brisk: 'Brisk walk', dance_groove: 'Dance', dance_video: 'Dance from a video', turn_right: 'Turn', pillow_shake: 'Shake a pillow', drawer_low: 'Low drawer', made_16: 'Wild 1', made_17: 'Wild 2' };
const show = await createShow({ name: 'NeuralBody', what: 'The slow simulation' });
if (show) start().catch((e) => (console.error(e), show.say('Something is missing', e.message)));

async function start() {
  const { stage } = show;
  show.say('Getting ready', 'The simulated movements are on the way.');
  const film = await readMoves(new URL('chest.moves', import.meta.url).href),
    trunk = await createTrunk(stage.device, stage.options, { rest: film.rest, faces: film.tri, glass: film.glass }),
    net = await readNet(new URL('chest.net', import.meta.url).href),
    chest = net.flesh(),
    strap = await createStrap(show, { rest: film.rest, places: net.places }),
    mix = new Float32Array(net.shapes),
    // you: what the sliders ask for, and how far the bones have followed: lean, twist, up
    set = { by: 'film', move: film.moves[0], own: null, time: 0, speed: 1, shapes: film.shapes, truth: false, ask: [0, 0, 0], you: [0, 0, 0], fast: [0, 0, 0], left: 0, hop: -1 },
    tells = el('p', { className: 'small', style: 'margin: 0; min-height: 2.7em' }),
    pick = (name) => {
      Object.assign(set, { move: film.moves.find((m) => m.name === name), time: 0 });
      tells.textContent = SAYS[name][1];
    },
    still = film.placed(0, 0, 0, 0, 0),
    begin = (name) => {
      set.own = net.moves.find((m) => m.name === name) || null;
      Object.assign(set, { time: 0, left: 0, step: 0, you: [0, 0, 0], fast: [0, 0, 0], hop: -1 });
      chest.begin(set.own ? bones(0) : still, set.own?.truth.subarray(0, net.shapes));
      last = bones0 = set.own ? bones(0) : still;
      strap.lets();
      strap.pull.on = !set.own;
      seen(yours, !set.own);
      seen(beside, set.own);
    },
    bones = (i) => Array.from(set.own.bones.subarray(12 * i, 12 * i + 12)),
    // only on the spot: where they walk to is taken off for the picture
    here = (m) => {
      const [hx, hy, hz] = film.hip,
        off = [0, 4, 8].map((k) => m[k] * hx + m[k + 1] * hy + m[k + 2] * hz + m[k + 3]);
      return m.map((v, k) => (k === 3 ? v - off[0] + hx : k === 7 ? v - off[1] + hy + Math.max(-0.1, Math.min(0.1, off[1] - hy)) : k === 11 ? v - off[2] + hz : v));
    };
  const seen = (box, yes) => (box.style.display = yes ? 'grid' : 'none');
  let last = still, bones0 = still;
  Object.assign(stage.eye, { yaw: 0.85, pitch: 0.12, far: 0.62, at: [0, 0.76, 0] });
  stage.blocks([[0, 0.49, -0.02, 0.24, 0.98, 0.16]]);
  pick(set.move.name);
  let low = null; // belly, seat and thighs: fetched when somebody asks for them
  const lowTells = el('p', { className: 'small', style: 'margin: 0; min-height: 2.7em' }),
    lowPick = (name) => {
      Object.assign(set, { low: low.film.moves.find((m) => m.name === name), time: 0 });
      lowTells.textContent = BELOW[name][1];
      const [high, front] = set.low.seat;
      stage.blocks(high ? [[0, high / 2, front - 0.225, 0.6, high, 0.45]] : []);
    },
    lowBones = (i) => low.own.bones.subarray(12 * low.net.many * i, 12 * low.net.many * (i + 1)),
    lowBegin = (name) => {
      low.own = low.net.moves.find((m) => m.name === name);
      low.flesh.begin(lowBones(0), low.own.truth.subarray(0, low.net.shapes));
      Object.assign(set, { left: 0, step: 0 });
      stage.blocks([]);
    },
    lowNow = (dt) => {
      const { net, flesh, own, mix } = low, K = net.shapes, G = net.groups;
      set.left = Math.min(set.left + dt * set.speed * 60, 6);
      while (set.left >= 1) {
        set.left--;
        if (++set.step >= own.steps) lowBegin(own.name);
        else flesh.step(lowBones(set.step), own.pull.subarray(G * set.step, G * (set.step + 1)));
      }
      const i = set.step, h = Math.max(i - 1, 0), u = set.left, a = lowBones(h), b = lowBones(i);
      if (low.truth) net.real(own.truth.subarray(K * i, K * i + K), own.truth.subarray(K * h, K * h + K), u, mix);
      else net.real(flesh.now, flesh.before, u, mix);
      return low.film.show(net.table, mix, K, a.map((v, k) => v + (b[k] - v) * u), false);
    },
    lowBox = el('div', { style: 'display: none; gap: 14px' }),
    where = async (part) => {
      if (part === 'low' && !low) {
        show.say('Getting ready', 'The simulated movements are on the way.');
        const film = await readLower(new URL('lower.moves', import.meta.url).href);
        const net = await readNet(new URL('lower.net', import.meta.url).href);
        low = { film, net, flesh: net.flesh(), mix: new Float32Array(net.shapes), by: 'film', truth: false, own: net.moves[0], trunk: await createTrunk(stage.device, stage.options, { rest: film.rest, faces: film.tri, legs: true }) };
        const box = (...all) => el('div', { style: 'display: grid; gap: 14px' }, ...all),
          filmed = box(chips(film.moves.map((m) => [m.name, BELOW[m.name][0]]), film.moves[0].name, lowPick, 'Movement'), lowTells),
          learnt = box(
            chips(net.moves.map((m) => [m.name, NEW_BELOW[m.name] || m.name]), low.own.name, lowBegin, 'Movement'),
            el('p', { className: 'small', style: 'margin: 0', textContent: 'The network never saw any of these. It is told how pelvis, spine and thighs move and how hard the muscles pull. It knows no chair and no clothes yet.' }),
            segment([['', 'Network'], ['1', 'Simulation']], '', (v) => (low.truth = !!v), 'Who moves the flesh'),
          );
        lowBox.append(segment([['film', 'Simulated'], ['net', 'Learned']], 'film', (by) => {
          low.by = by;
          (seen(filmed, by === 'film'), seen(learnt, by !== 'film'));
          if (by === 'film') lowPick(set.low.name);
          else lowBegin(low.own.name);
        }, 'Flesh'), filmed, learnt);
        seen(learnt, false);
        show.say();
      }
      set.part = part;
      (strap.lets(), (strap.pull.on = part !== 'low' && set.by === 'net' && !set.own));
      (seen(lowBox, part === 'low'), seen(top, part !== 'low'));
      if (part === 'low' && low.by === 'net') lowBegin(low.own.name);
      else if (part === 'low') lowPick((set.low || low.film.moves[0]).name);
      else stage.blocks([[0, 0.49, -0.02, 0.24, 0.98, 0.16]]);
      Object.assign(stage.eye, part === 'low' ? { yaw: 2.5, pitch: 0.08, far: 0.8, at: [0, 0.5, 0] } : { yaw: 0.85, pitch: 0.12, far: 0.62, at: [0, 0.76, 0] });
    };
  const lean = slider({ label: 'Lean', min: -20, max: 90, step: 1, value: 0, text: (v) => `${v}°`, on: (v) => (set.ask[0] = (v * Math.PI) / 180) }),
    twist = slider({ label: 'Turn', min: -40, max: 40, step: 1, value: 0, text: (v) => `${v}°`, on: (v) => (set.ask[1] = (v * Math.PI) / 180) }),
    force = el('p', { className: 'small', style: 'margin: 0; min-height: 2.7em' }),
    yours = el('div', { style: 'display: grid; gap: 14px' },
      segment([['pull', 'Pull a strap'], ['press', 'Press in']], 'pull', (how) => (strap.lets(), (strap.pull.how = how)), 'What your finger does'), force, lean, twist, el('button', { type: 'button', textContent: 'Make her hop', onclick: () => (set.hop = 0) })),
    beside = el('div', { style: 'display: grid' }, segment([['', 'Network'], ['1', 'Simulation']], '', (v) => (set.truth = !!v), 'Who moves the flesh')),
    played = el('div', { style: 'display: grid; gap: 14px' },
      chips(film.moves.map((m) => [m.name, SAYS[m.name][0]]), set.move.name, pick, 'Movement'),
      tells,
      slider({ label: 'Shapes that are mixed', min: 0, max: film.shapes, step: 1, value: film.shapes, text: (v) => (v ? `${v} of ${film.shapes}` : 'None: only the bones move'), on: (v) => (set.shapes = v) }),
    ),
    learned = el('div', { style: 'display: grid; gap: 14px' },
      chips([['', 'You move her'], ...net.moves.map((m) => [m.name, NEW[m.name] || m.name])], '', begin, 'Movement'),
      el('p', { className: 'small', style: 'margin: 0', textContent: 'The network never saw any of these. It feels forces on the skin: straps, tight fabric and hands are all the same to it. It knows no glass and no arms by themselves yet.' }),
      yours, beside,
    ),
    side = (by) => {
      set.by = by;
      (strap.lets(), (strap.pull.on = false));
      (seen(played, by === 'film'), seen(learned, by !== 'film'));
      if (by === 'net') begin(set.own?.name || '');
    };
  const top = el('div', { style: 'display: grid; gap: 14px' }, segment([['film', 'Simulated'], ['net', 'Learned']], 'film', side, 'Flesh'), played, learned);
  side('film');
  show.panel(
    segment([['chest', 'Chest'], ['low', 'Belly, seat, thighs']], 'chest', where, 'Part of the body'),
    top,
    lowBox,
    segment([['1', 'As it is'], ['0.25', 'Slow'], ['0', 'Stop']], '1', (v) => (set.speed = +v), 'Speed'),
    el('a', { className: 'more', href: '../push/', textContent: 'Push Alex with a cube' }),
  );
  // the bones follow the sliders like something with weight
  const follow = () => {
    for (let k = 0; k < 2; k++) {
      set.fast[k] += (Math.max(-60, Math.min(60, 80 * (set.ask[k] - set.you[k]))) - 17 * set.fast[k]) / 60;
      set.you[k] += set.fast[k] / 60;
    }
    // two hops, 4 cm up and down like the simulated one
    if (set.hop >= 0) {
      const t = (set.hop += 1 / 60), ease = (u) => ((u = Math.min(Math.max(u, 0), 1)), u * u * u * (10 - 15 * u + 6 * u * u));
      set.you[2] = 0.04 * Math.sin(4 * Math.PI * t) * ease(t / 0.2) * (1 - ease((t - 1.5) / 0.2));
      if (t > 1.8) ((set.hop = -1), (set.you[2] = 0));
    }
    return film.placed(0, set.you[2], 0, set.you[0], set.you[1]);
  };
  const touch = (i) => set.own.force?.subarray(3 * net.places.length * i, 3 * net.places.length * (i + 1)) ?? null;
  const learnedNow = (dt) => {
    set.left = Math.min(set.left + dt * set.speed * 60, 6);
    while (set.left >= 1) {
      set.left--;
      if (set.own && ++set.step >= set.own.steps) begin(set.own.name);
      bones0 = last;
      last = set.own ? bones(set.step) : follow();
      if (set.step || !set.own) chest.step(last, null, set.own ? touch(set.step) : strap.force());
      else bones0 = last;
    }
    const K = net.shapes, u = set.left, i = set.step;
    if (set.own && set.truth) net.real(set.own.truth.subarray(K * i, K * i + K), set.own.truth.subarray(K * Math.max(i - 1, 0), K * Math.max(i - 1, 0) + K), u, mix);
    else net.real(chest.now, chest.before, u, mix);
    set.time += dt * set.speed;
    const [a, b] = [here(bones0), here(last)];
    const at = a.map((v, k) => v + (b[k] - v) * u),
      now = film.show(net.table, mix, K, at);
    strap.follow(now, at);
    if (set.own) strap.shows(touch(i));
    const { newtons, corner } = strap.pull;
    force.textContent = corner < 0 ? 'Drag on the chest: the flesh follows your finger, and falls back when you let go. Beside it you turn the picture.' : `${newtons.toFixed(0)} newtons, the weight of ${(newtons / 9.81).toFixed(1)} kg.`;
    return now;
  };
  show.run((dt) => {
    if (set.part === 'low' && set.low) {
      set.time += dt * set.speed;
      if (set.time > set.low.long + 0.4) set.time = 0;
      const net = low.by === 'net';
      low.trunk.set(net ? lowNow(dt) : low.film.at(set.low, set.time), 0, null);
      return { things: [low.trunk], tall: 0.9, middle: [0, !net && set.low.seat.length ? -0.2 : 0], wide: 0.4, places: [[0, 0.8 + (set.time % 1), 0]] };
    }
    if (set.by === 'net') trunk.set(learnedNow(dt), 0, null);
    else {
      set.time += dt * set.speed;
      if (set.time > set.move.long + 0.4) set.time = 0;
      trunk.set(film.at(set.move, set.time, set.shapes), set.move.name === 'press' ? 1 : 0, set.move.arms ? film.arms(set.move, set.time) : null);
    }
    return { things: set.by === 'net' ? [trunk, strap.thing] : [trunk], tall: 0.9, middle: [0, 0.03], wide: 0.4, places: [[0, 1.2 + (set.time % 1), 0]] };
  });
  globalThis.demo = { show, set, film, net, chest, trunk, strap, get low() { return low; } }; // for tests
}
