// The side of the page, without a browser: is the flesh calm while somebody stands, does it swing when they are shaken, does the breath show, is a
// wrong pair noticed? tests/test_flesh.py calls it with a folder it has filled: <who>.json (names, how it stands), <who>.mesh, <who>.flesh, moves.bin
import { readFileSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { Worker as Thread } from 'node:worker_threads';
import { resolveObjectURL } from 'node:buffer';
import { createFlesh } from '../js/flesh.js';
import { Pace } from '../js/pace.js';
import { Skin } from '../js/skin.js';
import { load } from '../js/tissue.js';
import { Water } from '../js/water.js';
import { counted, judge, quickest, timed } from './clock.mjs';

const folder = process.argv[2];
const cut = (name) => ((b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.length))(readFileSync(`${folder}/${name}`));
let wrong = 0;
const check = (what, ok, more = '') => {
  console.log(ok ? '    ok ' : '    NOT', what + (more && `: ${more}`));
  wrong += !ok;
};
const mm = (v) => `${(1000 * v).toFixed(1)} mm`;
const far = (a, i, b = null) => Math.hypot(...[0, 1, 2].map((q) => a[3 * i + q] - (b ? b[3 * i + q] : 0)));
const most = (a, b, at) => at.reduce((m, i) => Math.max(m, far(a, i, b)), 0);
const refused = async (go) => go().then(() => '', (e) => e.message); // prettier-ignore
const usually = (times) => counted(times)?.reduce((sum, v, _, all) => sum + v / all.length, 0) ?? null;
const people = {};

for (const who of ['alex', 'sam']) {
  const { points: n, faces: many, stand: s, calm: relaxed, names, leg } = JSON.parse(readFileSync(`${folder}/${who}.json`));
  const all = cut(`${who}.mesh`);
  const mesh = {
    points: new Float32Array(all, 0, 3 * n),
    normals: new Float32Array(all, 12 * n, 3 * n),
    faces: new Uint32Array(all, 24 * n, 3 * many),
  };
  const file = await load(cut(`${who}.flesh`));
  const stand = Float32Array.from(s);
  people[who] = { mesh, file, stand, calm: Float32Array.from(relaxed), names };
  const raised = (y, bones = null) => stand.map((v, k) => (k % 12 === 7 && (!bones || bones.includes(Math.floor(k / 12))) ? v + y : v));
  // somebody stands, is shaken up and down like someone who hops, and stands again
  const shaken = (softness, network) => {
    const skin = new Skin(file, mesh);
    skin.flexes = skin.much = 0; // the flesh alone; tests/muscles.mjs has the muscles
    skin.tissue.soften(softness);
    skin.tissue.tense(1, network);
    const go = (moments, y, rest = null) => {
      let past = null;
      let out = { most: 0, step: 0 };
      for (let k = 0; k < moments; k++) {
        const { offset, normals } = skin.step(raised(y(k / 30)), 1 / 30, 0);
        out.most = Math.max(out.most, most(offset, rest, skin.moving));
        if (past && k > moments - 15) out.step = Math.max(out.step, most(offset, past, skin.moving));
        past = offset;
        out = { ...out, offset, normals };
      }
      return out;
    };
    const still = go(60, () => 0);
    return { skin, still, hop: go(60, (t) => 0.05 * Math.sin(2 * Math.PI * 2 * t), still.offset), after: go(90, () => 0) };
  };
  const { skin, still, hop, after } = shaken(1, true);
  check(`${who} is calm while standing`, still.step < 1e-4, `${mm(still.step)} between two moments, hangs ${mm(still.most)} at most`);
  check(`${who} swings when shaken`, hop.most > 0.003 && hop.most < 0.1, `${mm(hop.most)} away from where it hangs`);
  check('and is calm again after three seconds', after.step < 3e-4 && most(after.offset, still.offset, skin.moving) < 0.002, mm(after.step));
  const turns = new Set(skin.turning);
  const rest = Array.from({ length: n }, (_, i) => i).filter((i) => !turns.has(i));
  const same = rest.every((i) => far(still.offset, i) === 0 && far(still.normals, i, mesh.normals) === 0);
  check('the rest of the body stays as it is in the file', rest.length > n / 3 && same, `${rest.length} of ${n} points`);
  const long = skin.turning.every((i) => Math.abs(far(still.normals, i) - 1) < 1e-4);
  check('normals are as long as they should be', long);
  const [firm, soft, springs] = [shaken(0.5, true), shaken(2, true), shaken(1, false)];
  const three = [firm, { hop }, soft].map((v) => mm(v.hop.most)).join(', ');
  check('softer flesh swings more, firmer flesh less', firm.hop.most < hop.most && hop.most < soft.hop.most, three);
  check('both are calm while standing', firm.still.step < 1e-4 && soft.still.step < 1e-4);
  const calm = springs.still.step < 1e-4 && springs.after.step < 3e-4;
  check('so are the springs alone, for slow devices', calm && !springs.skin.tissue.network, `swing ${mm(springs.hop.most)}`);

  // the network goes and comes back while somebody stands: the skin hangs at the same place, and nothing jerks
  {
    const own = new Skin(file, mesh);
    own.flexes = own.much = 0;
    let [past, begins, jerk, away] = [null, null, 0, 0];
    for (let k = 0; k < 240; k++) {
      if (k === 60 || k === 150) own.tissue.lean(k > 100);
      const now = own.step(stand, 1 / 30).offset;
      if (k === 59) begins = now;
      if (k > 59) ((jerk = Math.max(jerk, most(now, past, own.moving))), (away = Math.max(away, most(now, begins, own.moving))));
      past = now;
    }
    check('without the network it hangs at the same place', away < 0.003, `${mm(away)} at most`);
    check('and comes there softly', jerk < 2e-4 && own.tissue.much === 1, `${(1000 * jerk).toFixed(2)} mm between two moments at most`);
  }

  // skin that would fold over itself: faces that look the other way after a jump up and a hard landing. A few tiny ones always do, deep in a crease
  const up = (x, f) => {
    const [a, b, c] = [0, 1, 2].map((q) => 3 * mesh.faces[f + q]);
    const [e, g] = [b, c].map((o) => [0, 1, 2].map((q) => x[o + q] - x[a + q]));
    return [e[1] * g[2] - e[2] * g[1], e[2] * g[0] - e[0] * g[2], e[0] * g[1] - e[1] * g[0]];
  };
  const home = Array.from({ length: many }, (_, f) => up(mesh.points, 3 * f));
  const whole = home.reduce((sum, v) => sum + Math.hypot(...v), 0);
  for (const [softness, network] of [
    [1, true],
    [2, true],
    [1, false],
    [2, false],
  ]) {
    skin.tissue.tense(1, network);
    skin.tissue.soften(softness);
    skin.clear();
    let folded = 0;
    let part = 0;
    for (let k = 0; k < 60; k++) {
      const { offset } = skin.step(raised(0.12 * Math.abs(Math.sin((Math.PI * k) / 15))), 1 / 30, 0);
      const x = mesh.points.map((v, i) => v + offset[i]);
      const bad = home.filter((v, f) => up(x, 3 * f).reduce((sum, w, q) => sum + w * v[q], 0) < 0);
      folded = Math.max(folded, bad.length);
      part = Math.max(part, bad.reduce((sum, v) => sum + Math.hypot(...v), 0) / whole); // prettier-ignore
    }
    const how = (softness === 1 ? 'as it is' : 'twice as soft') + (network ? '' : ', springs alone');
    check(`skin does not fold in a jump, ${how}`, part < 1.5e-4, `${folded} of ${many} faces, ${(100 * part).toFixed(4)} % of the skin`);
  }
  skin.tissue.tense(1, true);

  // a foot that is set down 6 cm away within one moment: `bears` holds the leg back
  const quiver = (bears) => {
    Object.assign(skin.tissue, { bears });
    skin.tissue.soften(1);
    skin.clear();
    const before = skin.step(stand, 1 / 30, 0).offset;
    let far = 0;
    for (let k = 0; k < 20; k++) far = Math.max(far, most(skin.step(raised(0.06, leg), 1 / 30, 0).offset, before, skin.moving));
    return far;
  };
  const [free, held] = [quiver(0), quiver(2)];
  check('a jolt in a leg hardly shows if one wants it so', held < 0.008 && held < free / 2, `${mm(held)} with bears = 2, else ${mm(free)}`);
  skin.tissue.bears = 0;
  for (let k = 0; k < 90; k++) skin.step(stand, 1 / 30, 0);

  // the breath
  const out = skin.step(stand, 1 / 30, 0).offset;
  const grown = [0.5, 1.5].map((air) => most(skin.step(stand, 1 / 30, air).offset, out, skin.moving));
  check('half a litre of air can be seen', grown[0] > 0.004 && grown[0] < 0.013, mm(grown[0]));
  check('and more air better', grown[1] > 2 * grown[0], mm(grown[1]));
}

// how the skin looks: a number for every zone becomes one for every point
{
  const { mesh, file } = people.alex;
  const { colour, d } = new Skin(file, mesh);
  const zones = d.about.zones;
  const only = (name) => zones.map((z) => Number(z.startsWith(name)));
  const mean = (v, i) => i.reduce((sum, k) => sum + v[k], 0) / i.length;
  const calm = colour.step({ blood: 0, sweat: 0, wet: 0, cold: 0 }, 0.1);
  check(
    'calm skin has no colour of its own',
    ['blood', 'sweat', 'wet', 'cold'].every((k) => calm[k].length === mesh.points.length / 3 && calm[k].every((v) => v === 0)),
  );
  check(
    'at the start it says that no water runs',
    calm.runs.length === mesh.points.length / 3 && calm.runs.every((v) => v === 0) && calm.drips.length === 0,
  );
  check('nothing is worked out again as long as nothing changes', colour.step({ blood: 0.001 }, 0.1) === null);
  const red = colour.step({ blood: only('cheeks') }, 0.1);
  const hands = colour.step({ blood: 0, wet: only('hand_l'), sweat: 0.5 }, 0.1);
  const at = (v, least) => Array.from(v.keys()).filter((i) => v[i] > least);
  const x = (i) => mesh.points[3 * i];
  const cheeks = at(red.blood, 0.5);
  check(
    'two cheeks flush, and nothing else',
    cheeks.some((i) => x(i) > 0.02) && cheeks.some((i) => x(i) < -0.02) && cheeks.length < 1500,
    `${cheeks.length} points`,
  );
  check('water stays on the left hand', at(hands.wet, 0.5).length > 100 && at(hands.wet, 0.5).every((i) => x(i) > 0.3));
  const patches = [Math.min(...hands.sweat), mean(hands.sweat, Array.from(hands.sweat.keys())), Math.max(...hands.sweat)];
  check(
    'sweat comes in patches',
    patches[0] < 0.35 && patches[1] > 0.4 && patches[1] < 0.6 && patches[2] > 0.7,
    patches.map((v) => v.toFixed(2)).join(', '),
  );
  // a finger on the belly
  const belly = d.one.findIndex(
    (o, i) => Math.abs(mesh.points[3 * i]) < 0.02 && Math.abs(mesh.points[3 * i + 1] - 1.0) < 0.02 && mesh.normals[3 * i + 2] > 0.8,
  );
  colour.press({ at: belly, kpa: 20 });
  let v = null;
  for (let k = 0; k < 30; k++) v = colour.step(null, 1 / 30);
  const pale = v.blood.reduce((n, b) => n + (b < -0.5), 0);
  check('a finger leaves a pale spot', v.blood[belly] < -0.95 && pale < 400, `${pale} points`);
  colour.press({ at: belly, kpa: 0 });
  let back = 0;
  for (; back < 5 && (v?.blood[belly] ?? 0) < -0.05; back += 1 / 30) v = colour.step(null, 1 / 30) ?? v;
  check('and the blood is back in about a second', back > 0.7 && back < 1.6, `${back.toFixed(1)} s`);
  for (let k = 0; k < 60; k++) v = colour.step(null, 1 / 30);
  check('then it is quiet again', v === null && !colour.touched.size);
  check('only what has changed is named', Object.keys(colour.step({ blood: 0.5, sweat: 0.5 }, 0.1)).join() === 'blood');
  const costs = [0, 1, 2].map(() => usually(Array.from({ length: 40 }, (_, k) => timed(() => colour.step({ blood: k % 2, sweat: k % 2 }, 0.1)))));
  judge(check, 'two of them cost at most 4 ms, ten times a second', quickest(costs), 4);
}

// water on the skin: what a shower hits, how it runs down, a bath, a towel
{
  const { mesh, file, stand } = people.alex;
  const { colour, d } = new Skin(file, mesh);
  const water = new Water(d, mesh.points, mesh.faces);
  const { x, film } = water;
  water.place(stand);
  const top = x.reduce((m, v, k) => (k % 3 === 1 ? Math.max(m, v) : m), 0);
  const points = Array.from(film.keys());
  const part = (pick) =>
    ((all) => all.filter((o) => film[o] > 20).length / all.length)(points.filter((o) => pick(x[3 * o], x[3 * o + 1], x[3 * o + 2])));
  // from the front onto the chest, as warm as the skin
  const shower = { from: [0, 1.32, 0.6], to: [0, 1.22, -0.6], radius: [0.04, 0.1], flow: 8 };
  const go = (flows, seconds) => {
    let seen = 0;
    for (let k = 0; k < 10 * seconds; k++) seen += water.step(flows, stand, 0.1);
    return seen;
  };
  go({ streams: [shower] }, 0.2);
  const [chest, behind, below] = [[0.04, 1.24, 1.31, 1], [0.04, 1.24, 1.31, -1], [0.08, 1.0, 1.1, 1]].map(([w, a, b, s]) => (px, y, z) => Math.abs(px) < w && y > a && y < b && z * s > 0.02); // prettier-ignore
  const first = [part(chest), part(behind), part(below)];
  check(
    'a shower wets the chest it hits, not the back behind it',
    first[0] > 0.8 && first[1] === 0 && first[2] < 0.1,
    first.map((v) => v.toFixed(2)).join(', '),
  );
  const shorter = top - Math.min(...points.filter((o) => film[o] > 20).map((o) => x[3 * o + 1]));
  go({ streams: [shower] }, 6);
  const longer = top - Math.min(...points.filter((o) => film[o] > 20).map((o) => x[3 * o + 1]));
  check('from there it runs down to the feet', longer > shorter + 0.8, `${longer.toFixed(1)} m below the top of the head`);
  check('dry places stay dry', part((px, y) => y > 1.45) === 0);
  const { runs } = water;
  const flows = [[-0.2, 1.24, 1.31, 1], [-1, 0.5, 0.8, 1]].map(([w, a, b, s]) => points.filter((o) => Math.abs(x[3 * o]) < Math.abs(w) && x[3 * o + 1] > a && x[3 * o + 1] < b && x[3 * o + 2] * s > 0.02).reduce((m, o) => Math.max(m, runs[o]), 0)); // prettier-ignore
  check('it says where water runs', flows.every((v) => v > 0.2) && points.every((o) => runs[o] <= 1 && (film[o] > 0 || !runs[o])), flows.map((v) => v.toFixed(2)).join(', ')); // prettier-ignore
  const { drips } = water;
  const sorted = drips.every(({ much }, k) => much >= 0.05 && (!k || much <= drips[k - 1].much));
  const lowest = Math.min(...points.map((o) => x[3 * o + 1]));
  const falls = drips.reduce((sum, { much }) => sum + much, 0);
  check(
    'and where it falls off, the most first',
    sorted && drips.length > 3 && drips.length <= 20 && drips.every(({ at }) => x[3 * at + 1] > lowest + 0.01),
    `${falls.toFixed(0)} g a second at ${drips.length} places`,
  );
  // four seconds: water passes three points of the skin in a step, and on Alex it runs over the fine strip of the suit between the legs and down both
  go({ streams: [] }, 4);
  const over = Math.max(...film);
  check('turned off, what does not cling runs off', over < 40 && part(chest) > 0.8, `${over.toFixed(0)} g/m2 at most`);
  go({ streams: [] }, 5);
  check('then nothing runs or drips, though the skin is wet', runs.every((v) => v === 0) && !water.drips.length && part(chest) > 0.8);
  go({ streams: [], rubs: [{ at: [0, 1.27, 0.1], reach: 0.2, dry: 1 }] }, 1);
  check('a towel takes it away', part(chest) === 0);
  let minutes = 0;
  while (water.wet && minutes < 60) (go({}, 60), minutes++);
  check('the rest dries by itself', minutes > 10 && minutes < 40, `${minutes} minutes`);
  // hot and cold water, by the colours
  const red = (warmth) => {
    go({ still: [{ outline: [[-1, -1], [1, -1], [1, 1], [-1, 1]], floor: 0, height: 0.5, warmth }] }, 20); // prettier-ignore
    const v = colour.step({ blood: 0, sweat: 0, wet: 0, cold: 0 }, 0.1, water);
    const [foot, face] = [1, 0].map((under) => d.one.findIndex((o) => (under ? x[3 * o + 1] < 0.3 : x[3 * o + 1] > 1.5)));
    return [v.wet[foot], v.blood[foot], v.cold[foot], v.wet[face], v.blood[face]].map((q) => Number(q.toFixed(2)));
  };
  const [hot, cold] = [red(42), red(12)];
  check('legs in a hot bath are wet and flush', hot[0] > 0.9 && hot[1] > 0.15 && hot[2] === 0 && hot[3] === 0 && hot[4] === 0, hot.join(', '));
  check('in cold water they pale and shiver', cold[0] > 0.9 && cold[1] < -0.1 && cold[2] > 0.5, cold.join(', '));
  const costs = [0, 1, 2].map(() => usually(Array.from({ length: 20 }, () => timed(() => water.step({ streams: [shower], still: [] }, stand, 0.1)))));
  judge(check, 'water costs at most 5 ms, ten times a second', quickest(costs), 5);
}

// real movements: the numbers go back to Python, which has worked out the same; and what a moment costs
const { alex, sam } = people;
const moves = new Float32Array(cut('moves.bin'));
const size = alex.stand.length;
const skin = new Skin(alex.file, alex.mesh);
skin.tissue.soften(1.6);
skin.flexes = skin.much = 0; // Python has the soft tissue alone here; tests/muscles.mjs has the muscles
// the same three times over, and the quickest counts
const usual = [0, 1, 2].map(() => {
  skin.clear();
  const costs = [];
  const got = [];
  for (let k = 0; k < moves.length; k += size) {
    costs.push(timed(() => got.push(skin.step(moves.subarray(k, k + size), 1 / 30, 0.4).offset)));
  }
  writeFileSync(`${folder}/offsets.bin`, Buffer.concat(got.map((v) => Buffer.from(v.buffer))));
  const good = counted(costs);
  return good && good.sort((a, b) => a - b)[good.length >> 1];
});
judge(check, 'a moment costs at most 14 ms', quickest(usual), 14, `${usual.map((v) => v?.toFixed(1) ?? 'none').join(', ')} ms in three runs`);

// flesh.js with its worker; Node has workers of another kind, so they get what a browser gives
let slow = 0; // workers made from now on believe that so many moments take 40 ms, and then 5. The others count the time of the processor, not of the clock
globalThis.Worker = class {
  constructor(url) {
    this.ready = (async () => {
      const line = String(url).startsWith('blob:') ? await resolveObjectURL(String(url)).text() : `import ${JSON.stringify(String(url))};`;
      const text = `import { parentPort } from 'node:worker_threads';
        globalThis.postMessage = (m, t) => parentPort.postMessage(m, t);
        parentPort.on('message', (data) => globalThis.onmessage({ data }));
        ${slow ? `let [clock, k] = [0, 0]; performance.now = () => (clock += k++ < ${2 * slow} ? 40 : 5);` : 'performance.now = () => process.threadCpuUsage().user / 1000;'}
        await import('data:text/javascript,' + encodeURIComponent(${JSON.stringify(line)}));`;
      this.thread = new Thread(new URL(`data:text/javascript,${encodeURIComponent(text)}`));
      this.thread.on('message', (data) => this.onmessage({ data }));
      this.thread.on('error', (e) => this.onerror(e));
    })();
  }
  postMessage(m, t) {
    this.thread.postMessage(m, t);
  }
  terminate() {
    this.ready.then(() => this.thread.terminate());
  }
};
const wait = (ms) => new Promise((done) => setTimeout(done, ms));
const until = async (ok) => {
  for (let k = 0; k < 500 && !ok(); k++) await wait(10);
  return ok();
};
const bytes = (who) => new Uint8Array(cut(`${who}.flesh`));
check('a file for somebody else is refused', /points/.test(await refused(() => createFlesh({ character: bytes('sam'), ...alex.mesh }))));
const moved = { ...alex.mesh, points: alex.mesh.points.map((v, i) => (i % 3 === 1 && i < 3000 ? v + 0.003 : v)) };
const text = await refused(() => createFlesh({ character: bytes('alex'), ...moved }));
check('one for an older version of the same character too', /another version/.test(text), text);
const turned = { ...alex.mesh, points: alex.mesh.points.map((v) => v + 0.0001) };
check('but not for the last digit of a number', !(await refused(async () => (await createFlesh({ character: bytes('alex'), ...turned })).end())));
check(
  'no file at all is said, too',
  /none.flesh cannot be loaded/.test(await refused(() => createFlesh({ character: new URL('file:///none.flesh'), ...alex.mesh }))),
);

// a character that was made anew has two files for a while, x.flesh and x.other.flesh, and the page takes the one that fits
const [right, strange] = [bytes('alex'), bytes('sam')];
const folders = { first: [right, strange], second: [strange, right], neither: [strange, strange], alone: [strange, 404], busy: [strange, 503] };
const asked = [];
const server = createServer((q, r) => {
  const [, folder, file] = q.url.split('/');
  asked.push(q.url);
  if (folder === 'flesh') return r.writeHead(200).end(readFileSync(new URL(`../flesh/${file}`, import.meta.url)));
  const what = folders[folder][file.includes('.other.') ? 1 : 0];
  typeof what === 'number' ? r.writeHead(what).end() : r.writeHead(200).end(what);
});
await new Promise((go) => server.listen(0, '127.0.0.1', go));
const comes = async (address, who = 'alex') => {
  const text = await refused(async () =>
    (await createFlesh({ character: `http://127.0.0.1:${server.address().port}/${address}`, ...people[who].mesh })).end(),
  );
  return [text || 'it comes', asked.filter((u) => u.startsWith(`/${address.split('/')[0]}/`)).length];
};
const [first, second, neither, alone, busy] = await Promise.all(Object.keys(folders).map((k) => comes(`${k}/x.flesh?1`)));
check('of two files the first is taken if it fits, and the other one is not asked for', first.join() === 'it comes,1', first.join(', '));
check('if not, the second', second.join() === 'it comes,2', second.join(', '));
check(
  'if neither fits, that is said as with a single one',
  /^this file is for a character with/.test(neither[0]) && neither[0] === alone[0],
  alone[0],
);
check('a server that is too busy for the second is named', /x.other.flesh.* cannot be loaded: 503/.test(busy[0]), busy[0]);
for (const who of ['alex', 'sam']) {
  const [text] = await comes(`flesh/${who}.flesh`, who);
  check(`flesh/${who}.flesh leads to a file for the ${who}.glb of this engine`, text === 'it comes', text);
}
server.close();

// what a device has time for: a model of one that needs so many milliseconds with everything, for as many seconds as there are numbers
const goes = (need, can = ['muscles', 'network']) => {
  const pace = new Pace(can);
  const went = [];
  need.forEach((ms, second) => {
    for (let k = 0; k < 30; k++) {
      const takes = (ms / 2.7) * (pace.has('network') ? 2 : 1) * (pace.has('muscles') ? 1.35 : 1);
      if (pace.took(k === 7 ? 200 : takes)) went.push([second, pace.out]); // now and then one takes very long
    }
  });
  return went;
};
const time = (seconds, ms) => Array(seconds).fill(ms);
const long = (went) => went.map(([second, out]) => `${out} left out after ${second} s`).join(', ') || 'nothing';
const cases = [
  ['a page that loads for four seconds changes nothing', goes([...time(4, 60), ...time(600, 12)]), (w) => w.length === 0],
  ['nor do three slow seconds later on', goes([...time(60, 12), ...time(3, 60), ...time(60, 12)]), (w) => w.length === 0],
  ['a tablet that is too slow comes to rest', goes(time(600, 45)), (w) => w.length === 2 && w[1][0] < 20],
  ['one that has time without muscles only leaves them out', goes(time(600, 20)), (w) => w.length === 1 && w[0][1] === 1],
  ['after a busy minute all comes back', goes([...time(20, 12), ...time(60, 45), ...time(120, 12)]), (w) => w.length === 4 && w[3][1] === 0 && w[3][0] < 110],
  ['slow and quick in turns, it comes back less and less often', goes(Array.from({ length: 1800 }, (_, k) => (k % 60 < 30 ? 45 : 10))), (w) => w.length < 24 && w.filter(([s]) => s > 1200).length < 6],
]; // prettier-ignore
for (const [what, went, ok] of cases) check(what, ok(went), long(went).slice(0, 160));
const pushed = new Pace(['muscles', 'network']);
for (let k = 0; k < 600; k++) pushed.took(40);
pushed.begin(['network'], false);
check('muscles switched off by hand do not bring the network back', !pushed.has('network'));
pushed.begin(['muscles', 'network']);
check('switched on by hand, all of it is tried again', pushed.has('network') && pushed.has('muscles'));

// a page that has the bones in another order, and one bone more
const names = ['a sword', ...alex.names.toReversed()];
const other = (m) => Float32Array.from(names.flatMap((name) => (alex.names.includes(name) ? [...m.subarray(12 * alex.names.indexOf(name)).subarray(0, 12)] : Array(12).fill(0)))); // prettier-ignore
const flesh = await createFlesh({ character: bytes('alex'), ...alex.mesh, names });
check('nothing is shown before there is a moment', flesh.at(0) === null);
const plain = new Skin(alex.file, alex.mesh);
let want = null;
for (let k = 0; k < 60; k++) {
  const bones = moves.subarray(k * size, (k + 1) * size);
  want = plain.step(bones, k ? 1 / 30 : 1 / 30, 0.2);
  flesh.moment({ time: k / 30, bones: other(bones), air: 0.2 });
  await until(() => flesh.idle); // on a busy computer a moment would be left out otherwise
  flesh.at(k / 30);
}
await until(() => flesh.at(59 / 30) && flesh.idle);
const shown = flesh.at(59 / 30);
const off = most(shown.offset, want.offset, plain.moving);
check('the worker gives the same, whatever the order of the bones', off < 0.0005, mm(off));
flesh.moment({ time: 60 / 30, bones: other(alex.stand), values: { blood: 0.4, sweat: 0.2 } });
await until(() => flesh.idle);
const looks = flesh.at(60 / 30);
const { values } = looks;
check('colour comes along with the skin', Math.abs(values.blood[0] - 0.4) < 0.01 && values.sweat.length === values.blood.length);
check('once, until it changes', !['blood', 'sweat', 'wet', 'cold'].some((k) => k in (flesh.at(60 / 30).values ?? {})));
flesh.softness = 2;
flesh.moment({ time: 0, bones: other(alex.stand) }); // begins anew
check('begun anew, it stays as it was for a moment', flesh.at(0) === shown);
for (let k = 1; k < 5; k++) (flesh.moment({ time: k / 30, bones: other(alex.stand) }), await wait(40));
await until(() => flesh.idle);
const soft = new Skin(alex.file, alex.mesh);
soft.tissue.soften(2);
for (let k = 0; k < 5; k++) want = soft.step(alex.stand, 1 / 30, 0);
const hangs = most(flesh.at(4 / 30).offset, want.offset, soft.moving);
check('and then hangs as soft as it was made', hangs < 0.0005, mm(hangs));

// A cut while time goes on: they stand three metres further on in the next moment. Letting the flesh hang still takes the worker many moments; until
// it is done the page has the old skin, and none of the work. Then they hang as before, and no muscle takes the cut for a leap
const old = flesh.at(4 / 30).offset.slice();
const further = alex.stand.map((v, k) => (k % 12 === 3 ? v + 3 : v));
const mine = () => process.threadCpuUsage().user / 1000;
let [longest, pictures, gone] = [0, 0, 0];
for (let k = 5; k < 9; k++) {
  for (let i = 0; i < 4; i++) {
    const began = mine();
    if (i === 0) flesh.moment({ time: k / 30, bones: other(further) });
    const now = flesh.at((k - 1) / 30);
    longest = Math.max(longest, mine() - began);
    pictures++;
    gone = Math.max(gone, now ? most(now.offset, old, soft.moving) : 1);
    await wait(8);
  }
}
await until(() => flesh.idle);
gone = Math.max(gone, most(flesh.at(8 / 30).offset, old, soft.moving));
check('after a cut the skin is there in every picture, and nothing leaps', gone < 0.001, `${mm(gone)} at most in ${pictures} pictures`);
check('the page itself does none of the work', longest < 15, `${longest.toFixed(1)} ms at most`);
check('a wrong number of bones is said', /numbers/.test(await refused(async () => flesh.moment({ time: 1, bones: alex.stand }))));
check('more air than lungs hold is refused', /litres/.test(await refused(async () => flesh.moment({ time: 2, bones: other(alex.stand), air: 500 }))));
const told = [];
const { warn } = console;
console.warn = (text) => told.push(text);
// how often it is said, after four breaths of so many litres, one after the other
const breathe = async (...breaths) => {
  const own = await createFlesh({ character: bytes('alex'), ...alex.mesh });
  told.length = 0;
  let time = 0;
  for (const litres of breaths)
    for (let k = 0; k <= 24; k++) own.moment({ time: (time += 0.5), bones: alex.stand, air: litres * (0.5 - 0.5 * Math.cos(k)) });
  own.end();
  return told.length;
};
check('no breath at all is no mistake', (await breathe(0)) === 0);
check('nor is one that is turned down to nothing', (await breathe(0.0001)) === 0);
check('cubic metres are noticed, once', (await breathe(0.0005, 0.0005)) === 1 && /cubic/.test(told[0]));
check('litres are right, also when somebody breathes less later', (await breathe(0.5, 0.0005)) === 0);
console.warn = warn;

// Nine moments at once are too many: the oldest are left out, but not that the shower was turned on in one of them, or off in another
let clock = 2;
const says = async (water, done) => {
  for (let k = 0; k < 9; k++) flesh.moment({ time: (clock += 1 / 30), bones: other(alex.stand), water: k === 3 ? water : null });
  const began = clock;
  let seen = {};
  while (!done(seen) && clock - began < 30) {
    flesh.moment({ time: (clock += 1 / 30), bones: other(alex.stand) });
    await until(() => flesh.idle);
    seen = { ...seen, ...flesh.at(clock).values };
  }
  return { ...seen, after: clock - began };
};
const above = { from: [0, 2.1, 0.1], to: [0, 0, 0], radius: [0.05, 0.14], flow: 9, warmth: 38 };
const on = await says({ streams: [above], still: [], rubs: [] }, ({ runs, drips }) => runs?.some((v) => v > 0.2) && drips.length > 2);
const points = alex.mesh.points.length / 3;
check(
  'a shower comes to the page with what runs and where it drips',
  on.after < 10 && on.wet.some((v) => v > 0.9) && on.runs.length === points && on.drips.every(({ at }) => at < points),
  `${on.after.toFixed(1)} s until water falls off at ${on.drips.length} places`,
);
const turnedOff = await says({ streams: [], still: [], rubs: [] }, ({ runs, drips }) => runs?.every((v) => v === 0) && !drips.length);
check(
  'turned off, it stops, also when the page falls behind',
  turnedOff.after > 1 && turnedOff.after < 25 && turnedOff.wet.some((v) => v > 0.3),
  `after ${turnedOff.after.toFixed(1)} s nothing runs any more, and the skin is wet`,
);
// pictures between two moments: what the page mixes itself, four numbers at once
for (const up of [0, 0.05]) {
  flesh.moment({ time: (clock += 1 / 30), bones: other(alex.stand.map((v, k) => (k % 12 === 7 ? v + up : v))) });
  await until(() => flesh.idle);
}
const [late, early, middle] = [0, 1, 0.5].map((v) => {
  const { offset, normals } = flesh.at(clock - v / 30);
  return [...offset, ...normals];
});
const apart = middle.reduce((m, v, k) => Math.max(m, Math.abs(v - (late[k] + early[k]) / 2)), 0);
check('between two moments the skin is between the two', apart < 1e-6 && late.some((v, k) => Math.abs(v - early[k]) > 1e-3), mm(apart));

const shows = [];
for (const v of [1.5, false, true]) {
  flesh.muscles = v;
  flesh.moment({ time: (clock += 1 / 30), bones: other(alex.stand) });
  await until(() => flesh.idle);
  shows.push(flesh.muscles);
}
check('muscles take a number, off and on', shows.join() === '1.5,false,true', shows.join(', '));
flesh.end();

// the relief of the muscles comes to the page with the first pull, then how much of it shows, and once that it is over
const pulls = await createFlesh({ character: bytes('sam'), ...people.sam.mesh });
const heard = [];
let grooves = null;
for (let k = 0; k < 150; k++) {
  pulls.moment({ time: k / 30, bones: people.sam.calm, effort: k > 30 && k < 75 ? { upper_arm_l: 1, forearm_l: 1 } : null });
  await until(() => pulls.idle);
  const { values } = pulls.at(k / 30);
  const now = values && 'tense' in values ? `${values.relief ? 'relief and ' : ''}${values.tense ? 'how much' : 'over'}` : 'nothing';
  grooves ??= values?.relief && { ...values.relief, many: values.tense.length, most: values.tense.reduce((a, b) => Math.max(a, b)) };
  if (now !== heard.at(-1)) heard.push(now);
}
check('nobody hears of a relief until somebody pulls', heard.join() === 'nothing,relief and how much,how much,over,nothing', heard.join(', '));
check('it comes as a picture and a number for every point', grooves.data.length === 4 * grooves.size ** 2 && !grooves.mirrored && grooves.many === people.sam.mesh.points.length / 3 && grooves.most > 0); // prettier-ignore
pulls.end();

// what the room and the hands hold comes to the worker and is felt there; tests/contact.mjs looks at it closely
const touched = await createFlesh({ character: bytes('alex'), ...alex.mesh, names });
const direct = new Skin(await load(bytes('alex')), alex.mesh); // read anew: the skins above have worked in the memory of alex.file
const chest = [3, 7, 11].map((k) => alex.stand[12 * alex.names.indexOf(direct.names[0]) + k]);
const wall = [chest[0], 1.2, chest[2] - 0.32, 2, 2.4, 0.4, 0];
const box = { matrix: [1, 0, 0, chest[0], 0, 1, 0, 1.1, 0, 0, 1, chest[2] + 0.1], box: [0, 0.12, 0.15, 0.3, 0.24, 0.3] };
touched.furnish([wall], { floor: 0 });
direct.contact.furnish([wall], 0);
let felt = null;
for (let k = 0; k < 20; k++) {
  felt = direct.step(alex.stand, 1 / 30, 0, undefined, undefined, { arms: true, holds: [box] }).offset;
  touched.moment({ time: k / 30, bones: other(alex.stand), arms: true, holds: [box, { matrix: box.matrix, box: null }] });
  await until(() => touched.idle);
}
touched.at(0); // from the first look on the skin comes in
const { offset: came } = touched.at(3); // and by then it has done so
check('the page and js/skin.js feel the same', direct.contact.some && came.every((v, k) => Math.abs(v - felt[k]) < 1e-6));
touched.end();

slow = 450; // moments, then it is quick
const lame = await createFlesh({ character: bytes('sam'), ...people.sam.mesh });
const kept = [];
let [before, jerk, tried] = [null, 0, 0];
for (let k = 0; k < 1500; k++) {
  lame.moment({ time: k / 30, bones: people.sam.stand });
  await until(() => lame.idle);
  const now = lame.at(k / 30).offset;
  if (before && k > 60) for (let i = 0; i < now.length; i++) jerk = Math.max(jerk, Math.abs(now[i] - before[i]));
  before = now.slice();
  const has = [lame.muscles && 'muscles', !lame.springs && 'network'].filter(Boolean).join(' and ') || 'neither';
  if (has !== kept.at(-1)) (kept.push(has), tried++);
}
const [all, less] = ['muscles and network', 'network'];
check('a slow device leaves out the muscles, then the network; when there is time both come back', kept.join() === [all, less, 'neither', less, all].join(), kept.join(', ')); // prettier-ignore
check('and nobody sees it who stands there', jerk < 1e-4, `${(1000 * jerk).toFixed(3)} mm between two pictures at most`);
lame.end();
console.log(wrong ? `${wrong} wrong` : 'all right');
process.exit(wrong ? 1 : 0);
