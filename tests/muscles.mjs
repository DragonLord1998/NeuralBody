// Muscles on the side of the page: tests/test_flesh.py calls it with a folder it has filled. For every movement <who>_<name>.bin has the bones, thirty
// moments a second; how far the skin rises goes back in <who>_<name>.up, in thousandths of a millimetre, how tense the muscles are in .firm,
// and how the flesh above them moves in .flesh
import { readFileSync, writeFileSync } from 'node:fs';
import { Skin } from '../js/skin.js';
import { load, Tissue } from '../js/tissue.js';
import { counted, judge, quickest, timed } from './clock.mjs';

const folder = process.argv[2];
const cut = (name) => ((b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.length))(readFileSync(`${folder}/${name}`));
let wrong = 0;
const check = (what, ok, more = '') => {
  console.log(ok ? '    ok ' : '    NOT', what + (more && `: ${more}`));
  wrong += !ok;
};
const of = (list, part) => list.sort((a, b) => a - b)[Math.min(Math.floor(part * list.length), list.length - 1)];

// how far normals, in degrees, are from those of the file with what has changed since then in those of all faces
const angles = (skin, x, normals) => {
  const n = normals.length / 3;
  const all = { faces: skin.all, turning: Uint32Array.from({ length: n }, (_, i) => i) };
  const [now, made] = [x, skin.points].map((v) => skin.normals(v, { ...all, turned: new Float32Array(3 * n) }));
  return Array.from({ length: n }, (_, i) => {
    const want = [0, 1, 2].map((q) => skin.home[3 * i + q] + now[3 * i + q] - made[3 * i + q]);
    const same = want.reduce((sum, v, q) => sum + v * normals[3 * i + q], 0) / Math.hypot(...want);
    return (Math.acos(Math.min(same, 1)) * 180) / Math.PI;
  });
};

const said = JSON.parse(readFileSync(`${folder}/moves.json`));
for (const [who, names] of Object.entries(said.who)) {
  const { points: n, faces: many } = JSON.parse(readFileSync(`${folder}/${who}.json`));
  const all = cut(`${who}.mesh`);
  const mesh = {
    points: new Float32Array(all, 0, 3 * n),
    normals: new Float32Array(all, 12 * n, 3 * n),
    faces: new Uint32Array(all, 24 * n, 3 * many),
  };
  const file = await load(cut(`${who}.flesh`));
  const skin = new Skin(file, mesh);
  skin.all = mesh.faces;
  const { muscles } = new Skin(file, mesh); // of its own, so that they begin where Python begins
  const size = 12 * skin.names.length;
  const flesh = new Tissue(file);
  for (const name of names) {
    let calm = 0;
    const seen = [];
    const moves = new Float32Array(cut(`${who}_${name}.bin`));
    const up = [];
    const firm = [];
    muscles.clear();
    for (let k = 0; k < moves.length; k += size) {
      up.push(Int16Array.from(muscles.step(moves.subarray(k, k + size), 1 / 30), (v) => Math.round(1e6 * v)));
      firm.push(Float32Array.from(muscles.active));
      if (!k) flesh.clear();
      flesh.tauten(muscles.taut);
      calm = Math.max(calm, ...flesh.pulls);
      const bones = moves.subarray(k, k + size);
      if (name !== 'stand') seen.push(Float32Array.from(flesh.step(bones, 1 / 30)));
    }
    if (name === 'stand') check(`${who}: flesh of somebody who stands relaxed is as firm as ever`, calm === 0);
    for (const [kind, v] of Object.entries({ up, firm, flesh: seen }))
      writeFileSync(`${folder}/${who}_${name}.${kind}`, Buffer.concat(v.map((a) => Buffer.from(a.buffer))));
  }

  // flesh above tensed muscles is firmer, but not what lies above it: fat, and the chest down to the ribs. How far it goes while the body hops
  const { muscle } = flesh.d;
  const chest = new Set(said.chest[who]);
  const stands = new Float32Array(cut(`${who}_stand.bin`)).slice(0, size);
  const ways = [0, 1].map((pull) => {
    flesh.tauten(new Float64Array(muscles.n).fill(pull));
    flesh.clear();
    flesh.step(stands, 1 / 30);
    const still = flesh.u[0].slice();
    const far = [0, 0, 0]; // of flesh that is nearly all muscle, of flesh that is nearly none, and of the front of the chest
    for (let k = 0; k < 45; k++) {
      const up = 0.05 * Math.abs(Math.sin((Math.PI * k) / 10));
      flesh.step(
        stands.map((v, q) => (q % 12 === 7 ? v + up : v)),
        1 / 30,
      );
      flesh.u[0].forEach((v, q) => {
        const part = muscle[Math.floor(q / 3)];
        if (part > 0.8 || part < 0.2) far[part > 0.8 ? 0 : 1] += (v - still[q]) ** 2;
        if (chest.has(Math.floor(q / 3))) far[2] += (v - still[q]) ** 2;
      });
    }
    return far;
  });
  const [meat, soft, front] = [0, 1, 2].map((g) => 1 - Math.sqrt(ways[1][g] / ways[0][g]));
  check(
    `${who}: tensed muscles hold their flesh, hardly what is soft above them`,
    meat > 0.25 && meat < 0.5 && soft < 0.1,
    `${(100 * meat).toFixed(0)} and ${(100 * soft).toFixed(0)} % less way`,
  );
  check(`${who}: the chest stays as soft as it is, however tensed the muscle below`, front < 0.1, `${(100 * front).toFixed(0)} % less way`);

  // what the page is told: muscles that help to breathe, a load that cannot be seen, and that somebody lies on something
  const tensed = (bones, more) => {
    muscles.clear();
    for (let k = 0; k < 60; k++) muscles.step(bones, 1 / 30, more);
    return (part) => Math.max(...muscles.names.map((m, k) => (m.startsWith(part) ? muscles.active[k] : 0)));
  };
  const stand = new Float32Array(cut(`${who}_stand.bin`)).subarray(0, size);
  const sit = new Float32Array(cut(`${who}_sit.bin`)).subarray(0, size);
  const breath = tensed(stand, { helps: said.helps });
  const names_ = Object.keys(said.helps);
  check(
    `${who}: muscles of neck and belly help in a hard breath`,
    names_.length > 5 && names_.every((m) => breath(m) >= 0.95 * said.helps[m]),
    names_.join(', '),
  );
  const push = [null, { upper_arm_l: 1, forearm_l: 1 }].map((effort) => tensed(stand, { effort })('biceps_l'));
  check(`${who}: arms that push are firm, though they do not move`, push[0] < 0.1 && push[1] > 0.3, push.map((v) => v.toFixed(2)).join(', '));
  const seat = [[], null].map((rests) => tensed(sit, { rests })('gluteus maximus'));
  check(`${who}: a seat on a chair is not tensed`, seat[0] > 0.5 && seat[1] < 0.08, seat.map((v) => v.toFixed(2)).join(', '));

  // the whole skin at once: whether it folds, whether its normals belong to it, and what a moment costs
  const zones = skin.d.about.zones.length;
  let turned = 0;
  let bright = 0;
  // faces that look the other way than they were made: skin that folds over itself
  const up = (x, f) => {
    const [a, b, c] = [0, 1, 2].map((q) => 3 * mesh.faces[f + q]);
    const [e, g] = [b, c].map((o) => [0, 1, 2].map((q) => x[o + q] - x[a + q]));
    return [e[1] * g[2] - e[2] * g[1], e[2] * g[0] - e[0] * g[2], e[0] * g[1] - e[1] * g[0]];
  };
  const home = Array.from({ length: many }, (_, f) => up(mesh.points, 3 * f));
  const whole = home.reduce((sum, v) => sum + Math.hypot(...v), 0);
  const folded = [0, 0];
  const part = [0, 0];
  const bare = new Skin(file, mesh); // muscles without flesh
  bare.tissue.step = () => new Float32Array(3 * n);
  for (const name of ['squats', 'jumps', 'arms']) {
    const moves = new Float32Array(cut(`${who}_${name}.bin`));
    (skin.clear(), bare.clear()); // the bones leap from one movement to the next
    for (let k = 0, i = 0; k < moves.length; k += size, i++) {
      const bones = moves.subarray(k, k + size);
      const { normals, offset } = skin.step(bones, 1 / 30, 0.3 + 0.2 * Math.sin(i / 10));
      const alone = bare.step(bones, 1 / 30).offset;
      if (i % 4) continue;
      const x = mesh.points.map((v, q) => v + offset[q]);
      [x, mesh.points.map((v, q) => v + alone[q])].forEach((p, w) => {
        const bad = home.filter((v, f) => up(p, 3 * f).reduce((sum, u, q) => sum + u * v[q], 0) < 0);
        folded[w] = Math.max(folded[w], bad.length);
        part[w] = Math.max(part[w], bad.reduce((sum, v) => sum + Math.hypot(...v), 0) / whole);
      });
      turned = Math.max(turned, of(angles(skin, x, normals), 0.999));
      for (let q = 0; q < normals.length; q += 3) bright = Math.max(bright, Math.abs(1 - Math.hypot(normals[q], normals[q + 1], normals[q + 2])));
    }
  }
  check(`${who}: normals are as long as they should be`, bright < 1e-3);
  ['muscles and flesh', 'muscles alone'].forEach((what, w) =>
    check(
      `${who}: skin does not fold above ${what}`,
      part[w] < [3e-4, 5e-5][w],
      `${folded[w]} of ${many} faces, ${(100 * part[w]).toFixed(4)} % of the skin`,
    ),
  );
  // The same movements three times over, and of each moment the quickest counts: other programs slow down now this one, now that one. Without the
  // first second, in which the browser still makes the code quick
  const costs = [0, 1, 2].map(() => {
    const each = [];
    ['squats', 'jumps', 'arms'].forEach((name) => {
      skin.clear();
      const moves = new Float32Array(cut(`${who}_${name}.bin`));
      for (let k = 0, i = 0; k < moves.length; k += size, i++) {
        const clock = performance.now();
        const [ms, counts] = timed(() => {
          skin.step(moves.subarray(k, k + size), 1 / 30, 0.3 + 0.2 * Math.sin(i / 10));
          if (i % 3 === 0) skin.colour.step({ blood: new Float32Array(zones).fill(0.3 + (i % 2) / 50) }, 0.1);
        });
        each.push([ms, performance.now() - clock, counts]);
      }
    });
    return each.slice(30);
  });
  const least = counted(costs[0].map((_, k) => quickest(costs.map((v) => (v[k][2] ? v[k][0] : null)))).map((v) => [v, v !== null]));
  const [half, slow, most] = [0.5, 0.95, 1].map((p) => (least ? of(least, p) : null));
  const both = (v) => [0.5, 0.95].map((p) => of(v, p).toFixed(1)).join(', 95 of 100 below ');
  const plain = [0, 1].map((w) => both(costs[0].map((v) => v[w])));
  judge(
    check,
    `${who}: flesh, breath, muscles and colour together: 95 of 100 moments below 14 ms`,
    slow,
    14,
    `${half?.toFixed(1)} ms, 95 of 100 below ${slow?.toFixed(1)}, all below ${most?.toFixed(1)}; one plain run: ${plain[0]}, by the clock ${plain[1]}`,
  );
  check(`${who}: normals belong to the skin as it is`, turned < 1, `at 999 of 1000 points they are off by ${turned.toFixed(2)} degrees at most`);

  // switched off they go, and the skin is as if there were none
  const moves = new Float32Array(cut(`${who}_squats.bin`));
  const bones = moves.subarray(30 * size, 31 * size); // deep down
  const none = new Skin(file, mesh);
  none.flexes = none.much = 0;
  skin.clear();
  for (let k = 0; k < 60; k++) skin.step(bones, 1 / 30);
  const with_ = skin.step(bones, 1 / 30).offset;
  skin.flexes = false;
  skin.clear();
  for (let k = 0; k < 90; k++) (skin.step(bones, 1 / 30), none.step(bones, 1 / 30));
  const [a, b] = [skin.step(bones, 1 / 30), none.step(bones, 1 / 30)];
  const off = (p, q) => p.reduce((m, v, k) => Math.max(m, Math.abs(v - q[k])), 0);
  check(
    `${who}: muscles can be switched off`,
    off(a.offset, b.offset) < 1e-6 && off(a.normals, b.normals) < 0.02 && off(with_, b.offset) > 0.002,
    `${(1000 * off(with_, b.offset)).toFixed(1)} mm with them`,
  );
  // and they go and come softly: a slow device switches them off by itself, in the middle of a movement
  skin.flexes = true;
  skin.clear();
  for (let k = 0; k < 60; k++) skin.step(bones, 1 / 30);
  let past = skin.step(bones, 1 / 30).offset;
  let jerk = 0;
  for (let k = 0; k < 120; k++) {
    skin.flexes = k > 60;
    const now = skin.step(bones, 1 / 30).offset;
    jerk = Math.max(jerk, off(now, past));
    past = now;
  }
  check(`${who}: they go and come softly`, jerk < 5e-4 && off(past, with_) < 5e-4, `${(1000 * jerk).toFixed(2)} mm between two moments at most`);
  // a page may ask for more than in life, or for less. That is for what is seen; how firm the flesh is stays the same
  const lifts = (strong, pose) => {
    const one = new Skin(file, mesh);
    one.strong = one.much = strong;
    return [one.pull(pose, 1 / 30).slice(), one.tissue.pulls.slice()];
  };
  const [[once, firm], [twice, still]] = [1, 2].map((v) => lifts(v, bones));
  check(
    `${who}: twice as far when asked for, and still nothing on somebody who stands`,
    off(
      twice,
      once.map((v) => 2 * v),
    ) < 1e-6 &&
      off(firm, still) === 0 &&
      [0.5, 1, 2].every((v) => lifts(v, stand)[0].every((rise) => rise === 0)),
    `${(1000 * Math.max(...once)).toFixed(1)} and ${(1000 * Math.max(...twice)).toFixed(1)} mm`,
  );
}
process.exit(wrong ? 1 : 0);
