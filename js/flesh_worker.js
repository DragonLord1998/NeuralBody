// The skin of one character (skin.js), worked out beside the page: a moment takes several milliseconds, and the page has to draw meanwhile.
// In:   { t: 'start', from, mesh, names, softness, bears, carried, springs }, { t: 'soften', softness },
//       { t: 'flex', muscles }, { t: 'press', at, size, kpa }, { t: 'furnish', rows, floor }, { t: 'wear', pressure },
//       { t: 'moment', run, time, bones, air, values, water, effort, rests, helps, arms, holds, offset, normals }, the last two to be used again
// Out:  { t: 'here' }, { t: 'ready', names }, { t: 'none', text }, { t: 'skin', run, time, offset, normals, values, ms, springs, muscles }
import { Pace } from './pace.js';
import { skinOf } from './skin.js';
import { Water } from './water.js';

const SELDOM = 0.095; // seconds
let skin = null;
let order = null; // where the page has each bone of the file, if it said so
let bones = null;
let last = null;
let run = 0;
let since = 0;
let given = null; // what the page said about the colours since they were worked out
let mesh = null;
let flows = null; // what is said about water: { streams, still, rubs }
let water = null; // on the skin, as soon as there is any
let work = null; // what is still to be done of its last step
let wetter = false; // has it changed since the colours were worked out
let wanted = null; // { muscles, network }: whether the page wants them, and the file has them. muscles: also how far they rise
let pace = null; // which of them the device has time for

async function start({ from, mesh: as, names, softness, bears, carried, springs, muscles }) {
  const made = await skinOf(from, (mesh = as));
  if (names) {
    order = made.names.map((n) => names.indexOf(n));
    const none = made.names.filter((_, k) => order[k] < 0);
    if (none.length) throw new Error(`these bones of the file are not among the names: ${none.slice(0, 5).join(', ')}`);
  }
  bones = new Float32Array(12 * made.names.length);
  Object.assign(made.tissue, { bears, carried });
  made.tissue.soften(softness);
  wanted = { muscles: made.muscles ? muscles : false, network: !springs && made.tissue.able };
  if (!wanted.network) made.tissue.tense(1, false);
  if (!wanted.muscles) made.flexes = false;
  made.much = made.strong = rises(wanted.muscles);
  pace = new Pace(leaves());
  skin = made;
  // without them flesh goes on by its springs, so this is worth a line and no more
  if (wanted.network) made.learn().then(share, (e) => console.warn(`the learned flesh did not come: ${e.message}`));
  postMessage({
    t: 'ready',
    names: made.names,
    relief: made.d.relief && {
      size: made.d.shape.relief[0],
      data: new Int8Array(made.d.relief),
      mirrored: Boolean(made.d.relief_mirrored[0]),
      at: made.leans,
    },
  });
}

// what may be left out, the first one first
const leaves = () => ['muscles', 'network'].filter((k) => wanted[k]);

// true: as in life; a number: so many times as far, up to twice
const rises = (muscles) => (muscles === true ? 1 : Math.min(Math.max(Number(muscles) || 0, 0), 2));

let told = false; // whether the page knows where clothes move the flesh

function share() {
  skin.flexes = Boolean(wanted.muscles) && pace.has('muscles');
  skin.strong = rises(wanted.muscles);
  const network = wanted.network && pace.has('network');
  skin.tissue.lean(network);
  if (skin.tissue.learned) skin.tissue.learned.wanted = network;
}

// colour, sweat and water change slowly: ten times a second is enough, unless something presses
function looks(m, pose, dt) {
  const { colour, d } = skin;
  if (!colour) return null;
  if (m.values) given = { ...given, ...m.values };
  if (m.water) flows = m.water;
  since += dt;
  // a step of the water is spread over a few moments, and the colours come after it
  if (work) {
    const { done, value } = work.next();
    if (done) ((work = null), (wetter ||= value));
    return null;
  }
  const pressed = colour.touched.size > 0 || colour.pressed;
  if (since < SELDOM && colour.last.blood && !pressed) return null;
  const values = given || wetter || pressed ? colour.step(given, since, wetter ? water : null) : null;
  if (!water && flows && d.rides && (flows.streams?.length || flows.still?.length)) water = new Water(d, mesh.points, mesh.faces);
  else if (water) work = water.pieces(flows, pose, since);
  ((since = 0), (given = null), (wetter = false));
  return values;
}

function moment(m) {
  const { tissue } = skin;
  if (m.run !== run || m.time < last) (skin.clear(), (last = null)); // the world began anew
  run = m.run;
  const began = performance.now();
  if (order) order.forEach((from, k) => bones.set(m.bones.subarray(12 * from, 12 * from + 12), 12 * k));
  const dt = last === null ? 1 / 30 : m.time - last;
  const pose = order ? bones : m.bones;
  const { offset, normals, tense } = skin.step(pose, dt, m.air, m.offset, m.normals, m);
  const values = looks(m, pose, dt);
  const ms = performance.now() - began;
  last = m.time;
  // where clothes move the flesh: said once, and again when the networks come or go
  const feels = Boolean(tissue.learned?.feels && tissue.learned.wanted && skin.contact);
  const felt = feels === told ? undefined : feels ? tissue.learned.felt(skin.d.one) : null;
  told = feels;
  const back = [offset, normals, ...Object.values(values || {})].map((v) => v.buffer).filter(Boolean); // `drips` is a plain list
  postMessage(
    { t: 'skin', run, time: m.time, offset, normals, tense, values, felt, ms, springs: !tissue.network, muscles: skin.flexes && wanted.muscles },
    back,
  );
  if (pace.took(ms)) share();
}

globalThis.onmessage = ({ data: m }) => {
  if (m.t === 'start') return void start(m).catch((e) => postMessage({ t: 'none', text: e.message }));
  if (!skin) return;
  if (m.t === 'moment') return moment(m);
  if (m.t === 'furnish') return skin.contact?.furnish(m.rows, m.floor);
  if (m.t === 'wear') return skin.wears(m.pressure);
  if (m.t === 'press') return skin.colour?.press(m);
  if (m.t === 'soften') return skin.tissue.soften(m.softness);
  const same = Boolean(wanted.muscles) === Boolean(m.muscles);
  wanted.muscles = skin.muscles ? m.muscles : false;
  if (!same || m.muscles === true) pace.begin(leaves(), Boolean(m.muscles)); // a slider that is moved is no new try for a device that was too slow
  share();
};
postMessage({ t: 'here' });
