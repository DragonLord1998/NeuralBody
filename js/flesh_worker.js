// The skin of one character (skin.js), worked out beside the page: a moment takes several milliseconds, and the page has to draw meanwhile.
// In:   { t: 'start', from, mesh, names, softness, bears, springs }, { t: 'soften', softness, springs },
//       { t: 'press', at, size, kpa }, { t: 'moment', run, time, bones, air, values, offset, normals }, the last two to be used again
// Out:  { t: 'here' }, { t: 'ready', names }, { t: 'none', text }, { t: 'skin', run, time, offset, normals, values, ms, springs }
import { Skin } from './skin.js';
import { load } from './tissue.js';

const SLOW = 18; // milliseconds for a moment, of the 33 there are; above that the network is left out
const SEEN = 60; // moments that are looked at for this
const SELDOM = 0.095; // seconds
let skin = null;
let order = null; // where the page has each bone of the file, if it said so
let bones = null;
let last = null;
let run = 0;
let since = 0;
let costs = [];

async function start({ from, mesh, names, softness, bears, springs }) {
  const made = new Skin(await load(from), mesh);
  if (names) {
    order = made.names.map((n) => names.indexOf(n));
    const none = made.names.filter((_, k) => order[k] < 0);
    if (none.length) throw new Error(`these bones of the file are not among the names: ${none.slice(0, 5).join(', ')}`);
  }
  bones = new Float32Array(12 * made.names.length);
  made.tissue.bears = bears;
  made.tissue.soften(softness);
  if (springs) made.tissue.tense(1, false);
  skin = made;
  postMessage({ t: 'ready', names: made.names });
}

// colour and sweat change slowly: ten times a second is enough, unless something presses
function looks(m, dt) {
  const { colour } = skin;
  if (!colour) return null;
  since += dt;
  if (since < SELDOM && colour.last.blood && !colour.touched.size && !colour.pressed) return null;
  const values = colour.step(m.values, since);
  since = 0;
  return values;
}

function moment(m) {
  const { tissue } = skin;
  if (m.run !== run || m.time < last) (skin.clear(), (last = null)); // the world began anew
  run = m.run;
  const began = performance.now();
  if (order) order.forEach((from, k) => bones.set(m.bones.subarray(12 * from, 12 * from + 12), 12 * k));
  const dt = last === null ? 1 / 30 : m.time - last;
  const { offset, normals } = skin.step(order ? bones : m.bones, dt, m.air, m.offset, m.normals);
  const values = (m.values || skin.colour?.touched.size || skin.colour?.pressed) && looks(m, dt);
  const ms = performance.now() - began;
  last = m.time;
  const back = [offset, normals, ...Object.values(values || {})].map((v) => v.buffer);
  postMessage({ t: 'skin', run, time: m.time, offset, normals, values, ms, springs: !tissue.network }, back);
  costs.push(ms);
  if (costs.length < SEEN) return;
  if (costs.sort((a, b) => a - b)[SEEN >> 1] > SLOW && tissue.network) tissue.tense(1, false);
  costs = [];
}

globalThis.onmessage = ({ data: m }) => {
  if (m.t === 'start') return void start(m).catch((e) => postMessage({ t: 'none', text: e.message }));
  if (!skin) return;
  if (m.t === 'moment') return moment(m);
  if (m.t === 'press') return skin.colour?.press(m);
  costs = [];
  skin.tissue.soften(m.softness);
  skin.tissue.tense(1, !m.springs);
};
postMessage({ t: 'here' });
