// The skin of one character (skin.js), worked out beside the page: a moment takes several milliseconds, and the page has to draw meanwhile.
// In:   { t: 'start', from, mesh, names, softness, bears, springs }, { t: 'soften', softness, springs },
//       { t: 'moment', run, time, bones, air, offset, normals }, the last two to be used again
// Out:  { t: 'here' }, { t: 'ready', names }, { t: 'none', text }, { t: 'skin', run, time, offset, normals, ms, springs }
import { Skin } from './skin.js';
import { load } from './tissue.js';

const SLOW = 18; // milliseconds for a moment, of the 33 there are; above that the network is left out
const SEEN = 60; // moments that are looked at for this
let skin = null;
let order = null; // where the page has each bone of the file, if it said so
let bones = null;
let last = null;
let run = 0;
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

function moment(m) {
  const { tissue } = skin;
  if (m.run !== run || m.time < last) (skin.clear(), (last = null)); // the world began anew
  run = m.run;
  const began = performance.now();
  if (order) order.forEach((from, k) => bones.set(m.bones.subarray(12 * from, 12 * from + 12), 12 * k));
  const dt = last === null ? 1 / 30 : m.time - last;
  const { offset, normals } = skin.step(order ? bones : m.bones, dt, m.air, m.offset, m.normals);
  const ms = performance.now() - began;
  last = m.time;
  postMessage({ t: 'skin', run, time: m.time, offset, normals, ms, springs: !tissue.network }, [offset.buffer, normals.buffer]);
  costs.push(ms);
  if (costs.length < SEEN) return;
  if (costs.sort((a, b) => a - b)[SEEN >> 1] > SLOW && tissue.network) tissue.tense(1, false);
  costs = [];
}

globalThis.onmessage = ({ data: m }) => {
  if (m.t === 'start') return void start(m).catch((e) => postMessage({ t: 'none', text: e.message }));
  if (!skin) return;
  if (m.t === 'moment') return moment(m);
  costs = [];
  skin.tissue.soften(m.softness);
  skin.tissue.tense(1, !m.springs);
};
postMessage({ t: 'here' });
