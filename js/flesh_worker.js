// The skin of one character (skin.js), worked out beside the page: a moment takes several milliseconds, and the page has to draw meanwhile.
// In:   { t: 'start', from, mesh, names, softness, bears, springs }, { t: 'soften', softness, springs },
//       { t: 'flex', muscles }, { t: 'press', at, size, kpa },
//       { t: 'moment', run, time, bones, air, values, water, effort, rests, helps, offset, normals }, the last two to be used again
// Out:  { t: 'here' }, { t: 'ready', names }, { t: 'none', text }, { t: 'skin', run, time, offset, normals, values, ms, springs, muscles }
import { Skin } from './skin.js';
import { load } from './tissue.js';
import { Water } from './water.js';

const SLOW = 18; // milliseconds for a moment, of the 33 there are; above that the muscles are left out, and if that is not enough, the network
const SEEN = 60; // moments that are looked at for this, twice in a row: a page that is still loading makes everything slow for a while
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
let costs = [];
let slow = 0; // how often in a row they were too many

async function start({ from, mesh: as, names, softness, bears, springs, muscles }) {
  const made = new Skin(await load(from), (mesh = as));
  if (names) {
    order = made.names.map((n) => names.indexOf(n));
    const none = made.names.filter((_, k) => order[k] < 0);
    if (none.length) throw new Error(`these bones of the file are not among the names: ${none.slice(0, 5).join(', ')}`);
  }
  bones = new Float32Array(12 * made.names.length);
  made.tissue.bears = bears;
  made.tissue.soften(softness);
  if (springs) made.tissue.tense(1, false);
  if (!muscles) made.flexes = made.much = 0;
  skin = made;
  postMessage({ t: 'ready', names: made.names });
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
  const { offset, normals } = skin.step(pose, dt, m.air, m.offset, m.normals, m);
  const values = looks(m, pose, dt);
  const ms = performance.now() - began;
  last = m.time;
  const back = [offset, normals, ...Object.values(values || {})].map((v) => v.buffer);
  postMessage({ t: 'skin', run, time: m.time, offset, normals, values, ms, springs: !tissue.network, muscles: Boolean(skin.flexes) }, back);
  costs.push(ms);
  if (costs.length < SEEN) return;
  slow = costs.sort((a, b) => a - b)[SEEN >> 1] > SLOW ? slow + 1 : 0;
  costs = [];
  if (slow < 2) return;
  slow = 0;
  if (skin.flexes) skin.flexes = false;
  else if (tissue.network) tissue.tense(1, false);
}

globalThis.onmessage = ({ data: m }) => {
  if (m.t === 'start') return void start(m).catch((e) => postMessage({ t: 'none', text: e.message }));
  if (!skin) return;
  if (m.t === 'moment') return moment(m);
  if (m.t === 'press') return skin.colour?.press(m);
  costs = [];
  if (m.t === 'flex') return void (skin.flexes = m.muscles && Boolean(skin.muscles));
  skin.tissue.soften(m.softness);
  skin.tissue.tense(1, !m.springs);
};
postMessage({ t: 'here' });
