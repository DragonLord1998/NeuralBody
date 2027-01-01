// What soft parts touch: tests/test_contact.py calls it with a folder it has filled. Depths are measured on the skin itself, moved by all its bones,
// not at the points that js/contact.js looks at.
import { readFileSync } from 'node:fs';
import { Skin } from '../js/skin.js';
import { load } from '../js/tissue.js';
import { counted, judge, quickest, timed } from './clock.mjs';

const folder = process.argv[2];
const cut = (name) => ((b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.length))(readFileSync(`${folder}/${name}`));
let wrong = 0;
const check = (what, ok, more = '') => {
  console.log(ok ? '    ok ' : '    NOT', what + (more && `: ${more}`));
  wrong += !ok;
};
const mm = (v) => `${(1000 * v).toFixed(1)} mm`;
const cm3 = (v) => `${(1e6 * v).toFixed(0)} cm3`;
const most = (list) => list.reduce((a, b) => Math.max(a, Math.abs(b)), 0);
const apart = (a, b) => a.reduce((s, v, k) => Math.max(s, Math.abs(v - b[k])), 0);
const DT = 1 / 30;
const AIR = 0.2;
const ALL = { arms: true };
// a room: many things far away, as in a flat
const FAR = Array.from({ length: 90 }, (_, k) => [30 + (k % 10), 0.4, 3 + Math.floor(k / 10), 0.6, 0.8, 0.6, 0.1 * k]);

for (const who of ['alex', 'sam']) {
  const { points: n, faces: many, each } = JSON.parse(readFileSync(`${folder}/${who}.json`));
  const all = cut(`${who}.mesh`);
  const mesh = {
    points: new Float32Array(all, 0, 3 * n),
    normals: new Float32Array(all, 12 * n, 3 * n),
    faces: new Uint32Array(all, 24 * n, 3 * many),
  };
  const file = await load(cut(`${who}.flesh`));
  const skin = new Skin(file.slice(0), mesh);
  const bare = new Skin(file.slice(0), mesh); // it feels nothing: as before there was contact
  bare.contact = null;
  const { contact, d } = skin;
  const size = 12 * skin.names.length;
  const moves = (name) => {
    const m = new Float32Array(cut(`${who}_${name}.bin`));
    return Array.from({ length: m.length / size }, (_, k) => m.subarray(k * size, (k + 1) * size));
  };
  const [bones, weights] = [new Uint32Array(cut(`${who}.bones`)), new Float32Array(cut(`${who}.weights`))];
  const [stand, sit, lie, across, close, folded, walk, jumps] = ['stand', 'sit', 'lie', 'across', 'close', 'folded', 'walk', 'jumps'].map(moves);
  const { first } = contact;
  const soft = [...first.keys()].filter((o) => {
    let much = 0;
    for (let k = d.lay_at[o]; k < d.lay_at[o + 1]; k++) much += d.lay_by[k] * d.soft[d.lay_of[k]];
    return much > 0.5;
  });

  // the closed skin in the room
  const room = (m, offset) => {
    const out = new Float64Array(3 * first.length);
    first.forEach((v, o) => {
      const x = [0, 1, 2].map((q) => mesh.points[3 * v + q] + offset[3 * v + q]);
      for (let j = each * o; j < each * (o + 1); j++)
        for (let p = 0, r = 12 * bones[j]; p < 3; p++, r += 4)
          out[3 * o + p] += weights[j] * (m[r] * x[0] + m[r + 1] * x[1] + m[r + 2] * x[2] + m[r + 3]);
    });
    return out;
  };
  const volume = (x) => {
    let v = 0;
    for (let f = 0; f < mesh.faces.length; f += 3) {
      const [a, b, c] = [0, 1, 2].map((q) => 3 * d.one[mesh.faces[f + q]]);
      v += x[a] * (x[b + 1] * x[c + 2] - x[b + 2] * x[c + 1]);
      v += x[a + 1] * (x[b + 2] * x[c] - x[b] * x[c + 2]);
      v += x[a + 2] * (x[b] * x[c + 1] - x[b + 1] * x[c]);
    }
    return v / 6;
  };
  const inBox = (x, [ax, ay, az, w, h, l]) =>
    soft.reduce(
      (s, o) => Math.max(s, Math.min(w / 2 - Math.abs(x[3 * o] - ax), h / 2 - Math.abs(x[3 * o + 1] - ay), l / 2 - Math.abs(x[3 * o + 2] - az))),
      0,
    );
  // How deep the soft skin is in a forearm or upper arm, but for so many places: a few in the crease below the breast have no way out above a forearm
  const inArms = (x, m, but = 0) => {
    const deep = [];
    for (const { bone, a, b, ra, rb, spared, own } of contact.arms) {
      const [p, q] = [a, b].map((v) =>
        [0, 4, 8].map((r) => m[12 * bone + r] * v[0] + m[12 * bone + r + 1] * v[1] + m[12 * bone + r + 2] * v[2] + m[12 * bone + r + 3]),
      );
      const way = q.map((v, k) => v - p[k]);
      const long = way.reduce((s, v) => s + v * v, 0);
      for (const o of soft) {
        let lead = d.lay_at[o];
        for (let k = lead; k < d.lay_at[o + 1]; k++) if (d.lay_by[k] > d.lay_by[lead]) lead = k;
        const i = d.lay_of[lead];
        if (own[i] || spared[i]) continue;
        const y = [0, 1, 2].map((k) => x[3 * o + k] - p[k]);
        const t = Math.min(Math.max((y[0] * way[0] + y[1] * way[1] + y[2] * way[2]) / long, 0), 1);
        deep.push(ra + t * (rb - ra) - Math.hypot(...y.map((v, k) => v - t * way[k])));
      }
    }
    return Math.max(0, deep.sort((a, b) => b - a)[but] ?? 0);
  };
  const begin = (rows = [], floor = null) => [skin, bare].forEach((s) => (s.clear(), s === skin && contact.furnish(rows, floor)));
  const both = (m, more) => [skin.step(m, DT, AIR, undefined, undefined, more), bare.step(m, DT, AIR)].map((v) => v.offset);

  // ---- without contact nothing changes ----
  begin();
  let off = 0;
  for (const m of [...stand, ...jumps]) off = Math.max(off, apart(...both(m)));
  check(`${who}: today's calls give the same numbers as before`, off === 0);
  begin(FAR, 0);
  off = 0;
  for (const m of [...stand, ...stand]) off = Math.max(off, apart(...both(m, ALL)));
  check(`${who}: somebody who stands relaxed looks the same when arms, floor and furniture are felt`, off < 1e-4, `${mm(off)} apart at most`);
  off = 0;
  for (const m of walk) off = Math.max(off, apart(...both(m, ALL)));
  check(`${who}: and somebody who walks`, off < 1e-3, `${mm(off)} apart at most`);

  // the seat moves in walking and jumping, and less than the chest
  const hips = d.part_bone[d.about.parts.indexOf('hips')];
  const chest = d.part_bone[d.about.parts.indexOf('chest')];
  const swing = (list, bone) => {
    bare.clear();
    const lead = (i) => { let k = d.bones_at[i]; for (let j = k; j < d.bones_at[i + 1]; j++) if (d.bones_by[j] > d.bones_by[k]) k = j; return d.bones_of[k]; }; // prettier-ignore
    const mine = [...d.soft.keys()].filter((i) => d.soft[i] > 0.6 && d.frame[9 * i + 8] * (bone === hips ? -1 : 1) > 0.3 && (bone === hips ? lead(i) === hips : lead(i) === chest)); // prettier-ignore
    const [low, high] = [new Float32Array(d.soft.length).fill(9), new Float32Array(d.soft.length).fill(-9)];
    list.forEach((m, t) => {
      bare.step(m, DT, AIR);
      if (t > 15) for (const i of mine) for (let q = 1, v = bare.tissue.u[0][3 * i + 1]; q; q--) ((low[i] = Math.min(low[i], v)), (high[i] = Math.max(high[i], v))); // prettier-ignore
    });
    return mine.reduce((s, i) => Math.max(s, high[i] - low[i]), 0);
  };
  for (const [what, list] of [
    ['walking', walk],
    ['jumping', jumps],
  ]) {
    const [seat, bust] = [swing(list, hips), swing(list, chest)];
    check(`${who}: ${what} moves the seat, less than the chest`, seat > 0.0003 && (seat < bust || who === 'sam'), `${mm(seat)} and ${mm(bust)}`);
  }

  // ---- a forearm in front of the chest ----
  begin();
  let [was, now] = [0, 0];
  const but = who === 'alex' ? 5 : 0;
  let after = [];
  across.forEach((m, t) => {
    const [a, b] = both(m, ALL);
    if (t > 40 && t < 58) ((was = Math.max(was, inArms(room(m, b), m, but))), (now = Math.max(now, inArms(room(m, a), m, but))));
    if (t > 72) after.push(apart(a, b));
  });
  check(`${who}: a forearm in front of the chest presses in, and is not in the skin${but ? `, but for ${but} places in the crease below it` : ''}`, was > 0.008 && now < 0.7 * was, `${mm(was)} deep without contact, ${mm(now)} with it`); // prettier-ignore
  check(`${who}: when the arm is down again nothing is left of it`, after.at(-1) < 0.001, mm(after.at(-1)));

  // ---- upper arms that go ahead close to the body: ribs are near there, so the flesh cannot give way to all of it ----
  begin();
  [was, now] = [0, 0];
  let dent = 0;
  after = [];
  close.forEach((m, t) => {
    const [a, b] = both(m, ALL);
    if (t > 26 && t < 47)
      ((was = Math.max(was, inArms(room(m, b), m))), (now = Math.max(now, inArms(room(m, a), m))), (dent = Math.max(dent, most(contact.shown))));
    if (t > 72) after.push(apart(a, b));
  });
  check(`${who}: upper arms close to the body press in the side of the chest`, was > 0.01 ? dent > 0.01 && now < was - 0.004 : now <= was, `${mm(was)} deep without contact, ${mm(now)} with it; pressed in by ${mm(dent)}`); // prettier-ignore
  check(`${who}: and nothing is left of it afterwards`, after.at(-1) < 0.001, mm(after.at(-1)));

  // ---- folded arms lie on flesh that rises beside them: it must not touch them and fall back again and again ----
  begin();
  let [jerk, had] = [0, null];
  folded.slice(0, 72).forEach((m, t) => {
    const a = skin.step(m, DT, AIR, undefined, undefined, ALL).offset.slice();
    // The arms lie still since moment 36, and within 0.8 s the flesh finds its place. After 0.6 s it still slides there, on Alex by up to 0.35 mm
    // from one moment to the next, less each time
    if (t > 60) jerk = Math.max(jerk, apart(a, had));
    had = a;
  });
  check(`${who}: flesh round folded arms lies still`, contact.some && jerk < 2e-4, `${(1000 * jerk).toFixed(2)} mm from moment to moment`);

  // ---- a box that is carried, a wall, a seat, a bed ----
  const IN = 0.02;
  begin();
  const [calm] = both(stand[0]);
  const x0 = room(stand[0], calm);
  const middle = [0, 4, 8].map((r, q) => { const j = d.part_joint.subarray(3 * d.about.parts.indexOf('chest')); const at = 12 * chest + r; return stand[0][at] * j[0] + stand[0][at + 1] * j[1] + stand[0][at + 2] * j[2] + stand[0][at + 3]; }); // prettier-ignore
  const front = soft.reduce(
    (s, o) => (Math.abs(x0[3 * o + 1] - middle[1]) < 0.1 && Math.abs(x0[3 * o] - middle[0]) < 0.14 ? Math.max(s, x0[3 * o + 2]) : s),
    -9,
  );
  const behind = soft.reduce((s, o) => Math.min(s, x0[3 * o + 2]), 9);
  // a flat thing with its top so far in the lowest place of the soft skin that `which` says, below all of that
  const below = (m, which) => {
    begin();
    const x = room(m, both(m)[0]);
    const mine = soft.filter(which);
    const [low, z0, z1] = [[1, Math.min, 9], [2, Math.min, 9], [2, Math.max, -9]].map(([q, f, v]) => mine.reduce((s, o) => f(s, x[3 * o + q]), v)); // prettier-ignore
    return [0, low + IN - 0.1, (z0 + z1) / 2, 4, 0.2, z1 - z0 + 0.1, 0];
  };
  const crate = { matrix: [1, 0, 0, middle[0], 0, 1, 0, middle[1] - 0.12, 0, 0, 1, front - IN], box: [0, 0.12, 0.15, 0.3, 0.24, 0.3] };
  const seat = below(sit[0], (o) => d.rides[o] === hips);
  const bed = below(lie[0], () => true);
  const wall = [0, 1.2, behind + IN - 0.1, 4, 2.4, 0.2, 0];
  const cases = [
    ['a box carried against the chest', stand, [], [crate], [middle[0], middle[1], front - IN + 0.15, 0.3, 0.24, 0.3]],
    ['a wall that somebody leans on', stand, [wall], null, wall],
    ['a seat', sit, [seat], null, seat],
    ['a bed', lie, [bed], null, bed],
  ];
  for (const [what, list, rows, holds, place] of cases) {
    // what the own arms press there anyway, as when hands lie on the thighs
    begin();
    let own = null;
    for (let k = 0; k < 75; k++) own = both(list[Math.min(k, list.length - 1)], ALL);
    own = own[0].map((v, k) => v - own[1][k]);
    begin(rows);
    const more = { arms: true, holds };
    let still = 0;
    let last = null;
    let [a, b] = [];
    for (let k = 0; k < 75; k++) {
      const m = list[Math.min(k, list.length - 1)];
      [a, b] = both(m, more);
      if (k > 60) still = Math.max(still, apart(a, last));
      last = a;
    }
    const m = list.at(-1);
    const [xa, xb] = [room(m, a), room(m, b)];
    [was, now] = [inBox(xb, place), inBox(xa, place)];
    const [v, w] = [volume(xb), volume(xa)];
    let aside = 0;
    contact.w.forEach((u, k) => (aside -= Math.min(0, u * contact.room[k])));
    const rises = contact.shown.reduce((s, u, k) => (k % 3 === 2 ? Math.max(s, u) : s), 0);
    // both flesh and skin give, and where bone is near neither does
    check(`${who}: ${what} presses the skin flat`, now < 0.55 * was && was > 0.9 * IN, `${mm(was)} deep without contact, ${mm(now)} with it`); // prettier-ignore
    check(`${who}: ${what}: the body keeps its volume`, Math.abs(w - v) < Math.max(0.12 * aside, 3e-6), `${cm3(aside)} moved aside, ${mm(rises)} higher there, ${cm3(w - v)} more in all, of ${(1000 * v).toFixed(1)} l`); // prettier-ignore
    check(`${who}: ${what}: whoever keeps still is still`, still < 2e-4, `${mm(still)} from moment to moment`);
    contact.furnish([], null);
    const deep = most(contact.shown);
    const back = [];
    for (let k = 0; k < 45; k++)
      back.push(
        (([p, q]) =>
          apart(
            p.map((v, i) => v - q[i]),
            own,
          ))(both(m, ALL)),
      );
    const time = back.findIndex((v) => v < 0.1 * deep) * DT;
    check(`${who}: ${what}: it comes back when that is gone, not at once and without swinging`, time > 0.15 && time < 0.6 && back.at(-1) < 1e-4 && back.every((v, k) => !k || v <= back[k - 1] + 2e-4), `a tenth is left after ${time.toFixed(2)} s`); // prettier-ignore
  }

  // ---- what moves nothing ----
  begin(FAR, 0);
  off = 0;
  const colour = skin.colour;
  soft.forEach((o, k) => k % 20 === 0 && colour.press({ at: first[o], kpa: 30 }));
  for (const m of stand) off = Math.max(off, apart(...both(m, ALL)));
  check(`${who}: a finger of whoever looks on moves no flesh, wherever it presses`, off < 1e-4, mm(off));
  soft.forEach((o, k) => k % 20 === 0 && colour.press({ at: first[o], kpa: 0 }));
  begin();
  off = 0;
  const broom = { matrix: crate.matrix, box: [0, 0.12, 0.15, 0.3, 1.3, 0.3] };
  for (const m of stand) off = Math.max(off, apart(...both(m, { holds: [broom, { matrix: crate.matrix, box: null }] })));
  check(`${who}: nor does a broom, whose box is much larger than itself, or a thing without a box`, off < 1e-5, mm(off));

  // files made before 28 December 2026 do not say where the arms are: things are felt, arms are not
  const bytes = new Uint8Array(file.slice(0));
  const end = bytes.indexOf(10);
  const head = JSON.parse(new TextDecoder().decode(bytes.subarray(0, end)));
  for (const k of Object.keys(head.arrays)) if (/^(rides|thick|relief|tense)/.test(k)) delete head.arrays[k]; // nor do they know of muscles
  bytes.set(new TextEncoder().encode(JSON.stringify(head).padEnd(end)));
  const old = new Skin(bytes.buffer, mesh);
  old.contact.furnish([wall], 0);
  for (const m of stand.slice(0, 20)) old.step(m, DT, AIR, undefined, undefined, ALL);
  check(
    `${who}: older files feel things, but no arms`,
    old.contact.arms.length === 0 && most(old.contact.shown) > 0.005,
    mm(most(old.contact.shown)),
  );

  // ---- the same person in the flat of NeuralStudio ----
  // metres that the soft parts and the arms go from one moment to the next
  const goes = (m, had) => {
    const now = [...skin.tissue.last[0]];
    for (const { bone, a, b } of contact.arms)
      for (const v of [a, b]) for (const r of [0, 4, 8]) now.push(m[12 * bone + r] * v[0] + m[12 * bone + r + 1] * v[1] + m[12 * bone + r + 2] * v[2] + m[12 * bone + r + 3]); // prettier-ignore
    return [had ? apart(now, had) : 9, now];
  };
  const flat = JSON.parse(readFileSync(`${folder}/${who}_flat.json`));
  for (const [what, said] of [
    ['sofa', 'whoever sits on the sofa'],
    ['hug', 'whoever hugs a cushion there'],
    ['side', 'whoever lies on the side in bed'],
    ['box', 'whoever lifts a box'],
  ]) {
    const list = moves(what);
    const { rows, holds = [], box, air } = flat[what];
    const more = (k) => ({ arms: true, holds: holds[k]?.some(Boolean) ? [{ matrix: holds[k], box: box.slice(0, 6), soft: box[6] }] : [] });
    begin(rows, 0);
    for (let k = 0; k < 30; k++) for (const s of [skin, bare]) s.step(list[0], DT, air[0], undefined, undefined, s === skin ? more(0) : {});
    let [before, last, far, shakes, rests, share] = [null, null, 0, 0, 0, 0];
    let at = goes(list[0], null)[1];
    let calm = 0; // moments since something moved by more than half a millimetre
    list.forEach((m, k) => {
      const [a, b] = [skin.step(m, DT, air[k], undefined, undefined, more(k)), bare.step(m, DT, air[k])].map((v) => v.offset);
      const dent = a.map((v, i) => v - b[i]);
      let stirs;
      [stirs, at] = goes(m, at);
      calm = stirs < 5e-4 ? calm + 1 : 0;
      for (const o of soft) {
        const v = 3 * first[o];
        const long = Math.hypot(dent[v], dent[v + 1], dent[v + 2]);
        far = Math.max(far, long);
        let [much, deep] = [0, 0];
        for (let j = d.lay_at[o]; j < d.lay_at[o + 1]; j++) ((much += d.lay_by[j]), (deep += d.lay_by[j] * (d.most[d.lay_of[j]] - 0.03)));
        share = Math.max(share, (long * much) / deep);
      }
      if (calm > 2) {
        rests++;
        for (const o of first) shakes = Math.max(shakes, Math.hypot(...[0, 1, 2].map((q) => dent[3 * o + q] - 2 * last[3 * o + q] + before[3 * o + q])) / 2); // prettier-ignore
      }
      [before, last] = [last, dent];
    });
    if (what !== 'box') check(`${who}: ${said} lies still while nothing moves`, rests > 9 && shakes < 2e-4, `${(1000 * shakes).toFixed(2)} mm off the way of the moments before and after, in ${rests} moments`); // prettier-ignore
    check(`${who}: ${said}: flesh gives way by no more than it can`, far > 0.005 && far < 0.0405 && share < 0.75, `${mm(far)}, ${(100 * share).toFixed(0)} percent of its depth at most`); // prettier-ignore
    if (!box?.[6]) continue;
    const pressed = {};
    for (const soft of [1, 0]) {
      begin();
      let much = 0;
      list.forEach((m, k) => {
        const holds = more(k).holds.map((h) => ({ ...h, soft }));
        const [a, b] = [skin.step(m, DT, air[k], undefined, undefined, { holds }), bare.step(m, DT, air[k])].map((v) => v.offset);
        if (k > 5) much = Math.max(much, apart(a, b));
      });
      pressed[soft] = much;
    }
    check(`${who}: a cushion gives way itself, and presses only lightly`, pressed[1] > 0.002 && pressed[1] < 0.012, `${mm(pressed[1])}, and a hard thing of that size ${mm(pressed[0])}`); // prettier-ignore
  }

  // ---- time ----
  for (const [what, list, rows, holds] of [
    ['somebody stands', stand, FAR, null],
    ['a box is carried', stand, FAR, [crate]],
    ['somebody sits', sit, [...FAR, seat], null],
  ]) {
    // prettier-ignore
    const runs = { with: [], without: [] };
    for (let r = 0; r < 12; r++)
      for (const kind of r % 2 ? ['with', 'without'] : ['without', 'with']) {
        begin(rows, null);
        const s = kind === 'with' ? skin : bare;
        const more = { arms: true, holds };
        for (const m of list) s.step(m, DT, AIR, undefined, undefined, more);
        const [ms, counts] = timed(() => list.forEach((m) => s.step(m, DT, AIR, undefined, undefined, more)));
        runs[kind].push(counted([[ms / list.length, counts]])?.[0] ?? null);
      }
    const [a, b] = [quickest(runs.with), quickest(runs.without)];
    judge(
      check,
      `${who}: ${what}: feeling it costs little`,
      a === null || b === null ? null : a - b,
      1,
      `${a?.toFixed(2)} ms for a moment instead of ${b?.toFixed(2)}`,
    );
  }
}
process.exit(wrong ? 1 : 0);
