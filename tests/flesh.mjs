// The side of the page, without a browser: is the flesh calm while somebody stands, does it swing when they are shaken, does the breath show, is a
// wrong pair noticed? tests/test_flesh.py calls it with a folder it has filled: <who>.json (names, how it stands), <who>.mesh, <who>.flesh, moves.bin
import { readFileSync, writeFileSync } from 'node:fs';
import { Worker as Thread } from 'node:worker_threads';
import { resolveObjectURL } from 'node:buffer';
import { createFlesh } from '../js/flesh.js';
import { Skin } from '../js/skin.js';
import { load } from '../js/tissue.js';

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
const people = {};

for (const who of ['alex', 'sam']) {
  const { points: n, faces: many, stand: s, names, leg } = JSON.parse(readFileSync(`${folder}/${who}.json`));
  const all = cut(`${who}.mesh`);
  const mesh = {
    points: new Float32Array(all, 0, 3 * n),
    normals: new Float32Array(all, 12 * n, 3 * n),
    faces: new Uint32Array(all, 24 * n, 3 * many),
  };
  const file = await load(cut(`${who}.flesh`));
  const stand = Float32Array.from(s);
  people[who] = { mesh, file, stand, names };
  const raised = (y, bones = null) => stand.map((v, k) => (k % 12 === 7 && (!bones || bones.includes(Math.floor(k / 12))) ? v + y : v));
  // somebody stands, is shaken up and down like someone who hops, and stands again
  const shaken = (softness, network) => {
    const skin = new Skin(file, mesh);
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

  // skin that would fold over itself: faces that look the other way after a jump up and a hard landing. A few tiny ones always do, deep in a crease
  const up = (x, f) => {
    const [a, b, c] = [0, 1, 2].map((q) => 3 * mesh.faces[f + q]);
    const [e, g] = [b, c].map((o) => [0, 1, 2].map((q) => x[o + q] - x[a + q]));
    return [e[1] * g[2] - e[2] * g[1], e[2] * g[0] - e[0] * g[2], e[0] * g[1] - e[1] * g[0]];
  };
  const home = Array.from({ length: many }, (_, f) => up(mesh.points, 3 * f));
  const whole = home.reduce((sum, v) => sum + Math.hypot(...v), 0);
  for (const softness of [1, 2]) {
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
    const how = softness === 1 ? 'as it is' : 'twice as soft';
    check(`skin does not fold in a jump, ${how}`, part < 1.5e-4, `${folded} of ${many} faces, ${(100 * part).toFixed(4)} % of the skin`);
  }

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
  let cost = process.threadCpuUsage().user;
  for (let k = 0; k < 40; k++) colour.step({ blood: k % 2, sweat: k % 2 }, 0.1);
  cost = (process.threadCpuUsage().user - cost) / 40000;
  check('two of them cost at most 4 ms, ten times a second', cost < 4, `${cost.toFixed(1)} ms`);
}

// real movements: the numbers go back to Python, which has worked out the same; and what a moment costs
const { alex, sam } = people;
const moves = new Float32Array(cut('moves.bin'));
const size = alex.stand.length;
const skin = new Skin(alex.file, alex.mesh);
skin.tissue.soften(1.6);
const busy = () => (process.threadCpuUsage ?? process.cpuUsage).call(process).user / 1000;
// the same three times over, and the quickest counts: other programs that run beside it make it slower, never quicker
const usual = [0, 1, 2].map(() => {
  skin.clear();
  const costs = [];
  const got = [];
  for (let k = 0; k < moves.length; k += size) {
    const began = busy();
    const { offset } = skin.step(moves.subarray(k, k + size), 1 / 30, 0.4);
    costs.push(busy() - began);
    got.push(offset);
  }
  writeFileSync(`${folder}/offsets.bin`, Buffer.concat(got.map((v) => Buffer.from(v.buffer))));
  return costs.sort((a, b) => a - b)[costs.length >> 1];
});
check('a moment costs at most 14 ms', Math.min(...usual) < 14, `${usual.map((v) => v.toFixed(1)).join(', ')} ms in three runs`);

// flesh.js with its worker; Node has workers of another kind, so they get what a browser gives
globalThis.Worker = class {
  constructor(url) {
    this.ready = (async () => {
      const line = String(url).startsWith('blob:') ? await resolveObjectURL(String(url)).text() : `import ${JSON.stringify(String(url))};`;
      const text = `import { parentPort } from 'node:worker_threads';
        globalThis.postMessage = (m, t) => parentPort.postMessage(m, t);
        parentPort.on('message', (data) => globalThis.onmessage({ data }));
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
  await wait(flesh.ms > 25 ? 60 : 30);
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
check('once, until it changes', flesh.at(60 / 30).values === null);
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
flesh.end();
console.log(wrong ? `${wrong} wrong` : 'all right');
process.exit(wrong ? 1 : 0);
