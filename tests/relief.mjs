// The relief of muscles that pull, on the side of the page: tests/test_relief.py calls it with a folder it has filled. How much of it shows goes back
// in <who>_<move>.tense
import { readFileSync, writeFileSync } from 'node:fs';
import { Skin } from '../js/skin.js';
import { load } from '../js/tissue.js';

const folder = process.argv[2];
const cut = (name) => ((b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.length))(readFileSync(`${folder}/${name}`));
let wrong = 0;
const check = (what, ok, more = '') => {
  console.log(ok ? '    ok ' : '    NOT', what + (more && `: ${more}`));
  wrong += !ok;
};
const most = (list) => list.reduce((a, b) => Math.max(a, Math.abs(b)), 0);

for (const who of ['alex', 'sam']) {
  const { points: n, faces: many } = JSON.parse(readFileSync(`${folder}/${who}.json`));
  const all = cut(`${who}.mesh`);
  const mesh = {
    points: new Float32Array(all, 0, 3 * n),
    normals: new Float32Array(all, 12 * n, 3 * n),
    faces: new Uint32Array(all, 24 * n, 3 * many),
  };
  const file = await load(cut(`${who}.flesh`));
  const skin = new Skin(file, mesh);
  const size = 12 * skin.names.length;
  const wanted = new Int8Array(cut(`${who}.relief`));
  const [side] = skin.d.shape.relief;
  let off = 0;
  skin.d.relief.forEach((v, k) => (off = Math.max(off, Math.abs(((v << 24) >> 24) - wanted[k]))));
  check(`${who}: the file has the relief`, side === 512 && wanted.length === 4 * side * side && off <= 2, `${off} of 127 apart at most`);

  // everywhere as much as in Python
  for (const move of ['stand', 'squats']) {
    const moves = new Float32Array(cut(`${who}_${move}.bin`));
    const out = [];
    skin.muscles.clear();
    for (let k = 0; k < moves.length; k += size) {
      skin.muscles.step(moves.subarray(k, k + size), 1 / 30);
      const much = new Float32Array(n);
      if (!skin.muscles.quiet) skin.leans.forEach((i, q) => (much[i] = skin.muscles.shown[skin.leanAs[q]]));
      out.push(Buffer.from(much.buffer));
    }
    writeFileSync(`${folder}/${who}_${move}.tense`, Buffer.concat(out));
  }

  const [stand, squat] = ['stand', 'squats'].map((move, k) =>
    new Float32Array(cut(`${who}_${move}.bin`)).subarray([0, 30][k] * size, [1, 31][k] * size),
  );
  const after = (bones, strong, on = true, of = skin) => {
    of.strong = of.much = strong;
    of.flexes = on;
    of.clear();
    let last;
    for (let k = 0; k < 90; k++) last = of.step(bones, 1 / 30);
    return last;
  };
  check(
    `${who}: somebody who stands relaxed has none, at any number`,
    [1, 1.5, 2].every((much) => after(stand, much).tense === null),
  );
  const [half, one, more, two] = [0.5, 1, 1.5, 2].map((much) => after(squat, much));
  const [a, b, c, d] = [half, one, more, two].map((v) => most(v.tense));
  check(`${who}: it grows with the muscles, but not beyond one and a half`, Math.abs(b / a - 2) < 0.01 && Math.abs(c / b - 1.5) < 0.01 && d === c, [a, b, c, d].map((v) => v.toFixed(2)).join(', ')); // prettier-ignore
  check(`${who}: muscles that are off have none`, after(squat, 1, false).tense === null);
  // files made earlier have none, and the skin is the same with it and without
  const bytes = new Uint8Array(file.slice(0));
  const end = bytes.indexOf(10);
  const head = JSON.parse(new TextDecoder().decode(bytes.subarray(0, end)));
  head.arrays = Object.fromEntries(Object.entries(head.arrays).filter(([k]) => !/^(relief|tense)/.test(k)));
  bytes.set(new TextEncoder().encode(JSON.stringify(head).padEnd(end)));
  const without = new Skin(bytes.buffer, mesh);
  const old = after(squat, 1, true, without);
  const same = after(squat, 1);
  check(`${who}: a file without it works as before, and it moves no point`, !without.d.relief && old.tense === null && old.offset.every((v, k) => v === same.offset[k])); // prettier-ignore
}
console.log(wrong ? `${wrong} wrong` : 'all right');
process.exit(wrong ? 1 : 0);
