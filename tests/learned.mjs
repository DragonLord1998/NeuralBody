// The networks that copy the slow simulation, on the whole Alex: tests/test_flesh.py calls it with a folder it has filled: alex.json, alex.mesh, moves.bin
import { readFileSync } from 'node:fs';
import { learnedOf } from '../js/learned.js';
import { Skin } from '../js/skin.js';
import { load, read } from '../js/tissue.js';

const [folder, prepared] = process.argv.slice(2);
const cut = (path) => ((b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.length))(readFileSync(path));
let wrong = 0;
const check = (what, ok, more = '') => {
  console.log(ok ? '    ok ' : '    NOT', what + (more && `: ${more}`));
  wrong += !ok;
};
const mm = (v) => `${(1000 * v).toFixed(1)} mm`;
const { points: n, faces: many, stand } = JSON.parse(readFileSync(`${folder}/alex.json`));
const all = cut(`${folder}/alex.mesh`);
const mesh = { points: new Float32Array(all, 0, 3 * n), normals: new Float32Array(all, 12 * n, 3 * n), faces: new Uint32Array(all, 24 * n, 3 * many) };
const file = await load(cut(prepared));
const { learned: name } = read(file.slice(0)).about;
check('the file of Alex names its networks', /^[\w.]+$/.test(name ?? ''));
const nets = await load(cut(new URL(name, `file://${prepared}`)));
const made = (carried = 1) => {
  const skin = new Skin(file.slice(0), mesh);
  skin.learns(learnedOf(nets.slice(0), skin.d));
  skin.tissue.carried = carried;
  return skin;
};
const DT = 1 / 30;
const skin = made();
const { learned } = skin.tissue;
const first = new Map();
skin.d.one.forEach((o, i) => first.has(o) || first.set(o, i));
const far = (a, i, b) => Math.hypot(a[3 * i] - (b?.[3 * i] ?? 0), a[3 * i + 1] - (b?.[3 * i + 1] ?? 0), a[3 * i + 2] - (b?.[3 * i + 2] ?? 0));
check('they lie on both breasts, belly, seat and thighs', learned.pieces[0].points > 3000 && learned.pieces[1].points > 1500, `${learned.pieces.map((p) => p.points).join(' and ')} points`);

const between = (x, a, b) => Math.hypot(x[3 * a] - x[3 * b], x[3 * a + 1] - x[3 * b + 1], x[3 * a + 2] - x[3 * b + 2]);

// How far neighbours on the breasts and round them go apart, and how far they go. Not at the groin and the waist: there a skin that only
// follows bones folds into itself in a squat, and the simulation takes it out again, by up to 13 cm
const bust = new Set(learned.pieces[0].on.filter((_, i) => learned.pieces[0].share[i] > 0.99));
const moves = new Float32Array(cut(`${folder}/moves.bin`));
const size = stand.length;
const list = Array.from({ length: moves.length / size }, (_, k) => moves.subarray(k * size, (k + 1) * size));
const tears = (skin) => {
  let [most, goes] = [0, 0];
  const { faces } = mesh;
  skin.clear();
  list.forEach((m, t) => {
    const { offset } = skin.step(m, DT, 0, undefined, undefined);
    if (t < 5) return;
    for (let f = 0; f < faces.length; f += 3) {
      const [a, b, c] = [faces[f], faces[f + 1], faces[f + 2]];
      if (![a, b, c].some((i) => bust.has(skin.d.one[i]))) continue;
      most = Math.max(most, between(offset, a, b), between(offset, b, c));
      goes = Math.max(goes, far(offset, a));
    }
  });
  return [most, goes];
};
for (const carried of [1, 0]) {
  const [most, goes] = tears(made(carried));
  check(`in jumps and squats the chest has no crack${carried ? '' : ', nor bare'}`, most < 0.035 && goes > 0.03 && goes < 0.25, `neighbours at most ${mm(most)} apart, flesh goes up to ${mm(goes)}`);
}

// somebody who stands
skin.clear();
let had = null;
let still = 0;
for (let k = 0; k < 60; k++) {
  const { offset } = skin.step(Float32Array.from(stand), DT, 0);
  if (k > 30) still = Math.max(still, ...[...first.values()].map((i) => far(offset, i, had)));
  had = offset.slice();
}
const hangs = Math.max(...[...learned.on].map((o) => far(had, first.get(o))));
check('whoever stands ready to jump is still, and looks nearly as Alex was made', still < 5e-5 && hangs < 0.02, `${mm(hangs)} away at most`);

// they come and go without a jump
const late = new Skin(file.slice(0), mesh);
const plain = new Skin(file.slice(0), mesh);
let [jump, same] = [0, 0];
list.slice(0, 90).forEach((m, t) => {
  if (t === 20) late.learns(learnedOf(nets.slice(0), late.d));
  if (t === 55) late.tissue.learned.wanted = false;
  const [a, b] = [late, plain].map((s) => s.step(m, DT, 0).offset);
  const off = Math.max(...[...first.values()].map((i) => far(a, i, b)));
  if (t === 20) jump = off;
  if (t === 89) same = off;
});
check('they come in little by little', jump < 0.004, `${mm(jump)} in the first moment`);
check('and when a device has no time for them the springs are back as they were', same < 1e-6, mm(same));
const other = read(file.slice(0));
check('networks for another body are refused', learnedOf(nets.slice(0), { ...other, lay_at: other.lay_at.subarray(1) }) === null);
console.log(wrong ? `${wrong} wrong` : 'all right');
process.exitCode = wrong ? 1 : 0;
