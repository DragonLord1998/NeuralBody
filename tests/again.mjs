// A server that is busy for a moment: is a file asked for again, how often and after how long, and is one that is not there given up at once?
import { createServer } from 'node:http';
import { createFlesh } from '../js/flesh.js';
import { load } from '../js/tissue.js';

let wrong = 0;
const check = (what, ok, more = '') => {
  console.log(ok ? '    ok ' : '    NOT', what + (more && `: ${more}`));
  wrong += !ok;
};
const asked = {}; // when, for each address
// /503,503,200: what it answers, one after the other; 0: it hangs up, 1: it breaks off in the middle
const server = createServer((q, r) => {
  const times = (asked[q.url] ??= []);
  const plan = q.url.split('/').pop().split(',').map(Number);
  const status = plan[Math.min(times.length, plan.length - 1)];
  times.push(performance.now());
  if (!status) return q.socket.destroy();
  if (status === 1) return r.writeHead(200, { 'content-length': 100 }).write('half', () => q.socket.destroy());
  r.writeHead(status).end(status === 200 ? 'all of it' : '');
});
await new Promise((go) => server.listen(0, '127.0.0.1', go));
const at = (plan) => `http://127.0.0.1:${server.address().port}/${plan}`;
const said = (go) => go().then((v) => (v instanceof ArrayBuffer ? new TextDecoder().decode(v) : v), (e) => e.message); // prettier-ignore
const pauses = (plan) => asked[`/${plan}`].slice(1).map((t, k) => (t - asked[`/${plan}`][k]) / 1000);
const about = (is, want) => is.length === want.length && is.every((v, k) => v > want[k] - 0.05 && v < want[k] + 0.5);

const plans = { '200': [], '503,200': [0.5], '429,0,200': [0.5, 1.5], '1,200': [0.5], '500,502,503,200': [0.5, 1.5, 4], '503': [0.5, 1.5, 4], '0': [0.5, 1.5, 4], '404': [], '403': [], '503,404': [0.5] }; // prettier-ignore
const texts = await Promise.all(Object.keys(plans).map((plan) => said(() => load(at(plan)))));
Object.entries(plans).forEach(([plan, want], k) => {
  const good = plan.endsWith('200');
  const last = plan.split(',').pop();
  const right = good ? texts[k] === 'all of it' : texts[k].endsWith(last === '0' ? 'cannot be loaded' : `cannot be loaded: ${last}`);
  check(`${plan}: ${good ? 'it comes' : 'it is said'}`, right && about(pauses(plan), want), `asked again after ${pauses(plan).map((v) => v.toFixed(1)).join(', ') || 'nothing'} s`); // prettier-ignore
});

// the worker: a browser says without words that a file of it did not come, and with words that something is wrong in it
const mesh = { points: new Float32Array(9), normals: new Float32Array(9), faces: new Uint32Array(3) };
let [made, stopped, plan] = [[], 0, []];
globalThis.Worker = class {
  constructor() {
    const how = plan[Math.min(made.length, plan.length - 1)];
    made.push(performance.now());
    setTimeout(() => (how === 'here' ? this.onmessage({ data: { t: 'here' } }) : this.onerror({ message: how })), 5);
  }
  postMessage() {
    setTimeout(() => this.onmessage({ data: { t: 'ready', names: ['hips'] } }), 5);
  }
  terminate() {
    stopped++;
  }
};
const real = globalThis.fetch;
let status = 200;
globalThis.fetch = async (url, how) => (how?.method === 'HEAD' ? (status ? { status } : Promise.reject(Error())) : real(url, how));
const begin = async (how, answer) => {
  [made, stopped, plan, status] = [[], 0, how, answer];
  const text = await said(async () => (await createFlesh({ character: new Uint8Array(), ...mesh })).names.join());
  return { text, waits: made.slice(1).map((t, k) => (t - made[k]) / 1000), left: made.length - stopped };
};
let r = await begin([undefined, undefined, 'here'], 503);
check('a worker whose files do not come is begun again', r.text === 'hips' && about(r.waits, [0.5, 1.5]) && r.left === 1, r.waits.map((v) => v.toFixed(1)).join(', ')); // prettier-ignore
r = await begin([undefined], 0);
check('three times, then it is said', /could not be loaded/.test(r.text) && about(r.waits, [0.5, 1.5, 4]) && !r.left, r.text);
r = await begin([undefined], 404);
check('at once if there is none', /could not be loaded/.test(r.text) && !r.waits.length && !r.left);
r = await begin(['x is not defined'], 200);
check('and at once if something is wrong in it', r.text === 'x is not defined' && !r.waits.length && !r.left);
server.close();
console.log(wrong ? `${wrong} wrong` : 'all right');
process.exit(wrong ? 1 : 0);
