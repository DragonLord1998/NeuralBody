// Alex's chest as the slow simulation has it (train/chest.py). Nothing is worked out here but the picture: the page mixes the shapes that were simulated.
import { chips, createShow, el, segment, slider } from '../../NeuralShaders/show/show.js';
import { createTrunk } from './draw.js';
import { readMoves } from './moves.js';

const SAYS = {
  press: ['Glass', 'Alex is moved 6 cm into a pane of glass, waits, and goes back. The flesh has to go sideways.'],
  arms: ['Arms', 'Two upper arms come in by 7 cm from the sides, wait, and go back.'],
  twist: ['Twist', '20 degrees to each side, then a dead stop. The flesh comes late and swings on.'],
  run: ['Run', '4 cm up and down, 2.7 times a second, as in a run without a bra. The tips travel 20 cm.'],
  hop: ['Hop', 'The same twice a second, about as fast as the breasts swing by themselves.'],
  lean: ['Lean', '80 degrees forward. In the footage we compare with, the flesh hangs lower still.'],
};
const show = await createShow({ name: 'NeuralBody', what: 'The slow simulation' });
if (show) start().catch((e) => (console.error(e), show.say('Something is missing', e.message)));

async function start() {
  const { stage } = show;
  show.say('Getting ready', 'The simulated movements are on the way.');
  const film = await readMoves(new URL('chest.moves', import.meta.url).href),
    trunk = await createTrunk(stage.device, stage.options, { rest: film.rest, faces: film.tri, glass: film.glass }),
    set = { move: film.moves[0], time: 0, speed: 1, shapes: film.shapes },
    tells = el('p', { className: 'small', style: 'margin: 0; min-height: 2.7em' }),
    pick = (name) => {
      Object.assign(set, { move: film.moves.find((m) => m.name === name), time: 0 });
      tells.textContent = SAYS[name][1];
    };
  Object.assign(stage.eye, { yaw: 0.85, pitch: 0.12, far: 0.62, at: [0, 0.76, 0] });
  stage.blocks([[0, 0.49, -0.02, 0.24, 0.98, 0.16]]);
  pick(set.move.name);
  show.panel(
    chips(film.moves.map((m) => [m.name, SAYS[m.name][0]]), set.move.name, pick, 'Movement'),
    tells,
    segment([['1', 'As it is'], ['0.25', 'Slow'], ['0', 'Stop']], '1', (v) => (set.speed = +v), 'Speed'),
    slider({
      label: 'Shapes that are mixed',
      min: 0,
      max: film.shapes,
      step: 1,
      value: film.shapes,
      text: (v) => (v ? `${v} of ${film.shapes}` : 'None: only the bones move'),
      on: (v) => (set.shapes = v),
    }),
    el('a', { className: 'more', href: '../push/', textContent: 'Push Alex with a cube' }),
  );
  show.run((dt) => {
    set.time += dt * set.speed;
    if (set.time > set.move.long + 0.4) set.time = 0;
    trunk.set(film.at(set.move, set.time, set.shapes), set.move.name === 'press' ? 1 : 0, set.move.arms ? film.arms(set.move, set.time) : null);
    return { things: [trunk], tall: 0.9, middle: [0, 0.03], wide: 0.4, places: [[0, 1.2 + (set.time % 1), 0]] };
  });
  globalThis.demo = { show, set, film, trunk }; // for tests
}
