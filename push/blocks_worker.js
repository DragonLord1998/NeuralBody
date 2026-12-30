// The solid blocks of a body beside the page: loads their file (neuralbody/solid.py) and says which faces are seen when some of them are taken away.
// In:  { t: 'start', file }, { t: 'show', kinds: a bit for each kind, cut: metres }
// Out: { t: 'blocks', about, ... } once; { t: 'faces', faces, many } four numbers a face: its corners, and the block it belongs to (OUTER added on the skin);
//      { t: 'none', text }
import { load, read } from '../js/tissue.js';

const OUTER = 0x80000000;
let T, // four corners of every block
  kind,
  side, // how far to the left of the body the middle of every block lies
  next; // the block behind each of its four faces, or -1
const FACES = [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]; // of a block, looking out; face i is the one without corner i

onmessage = async ({ data: m }) => {
  try {
    if (m.t === 'start') await start(m.file);
    else show(m);
  } catch (e) {
    postMessage({ t: 'none', text: e.message });
  }
};

async function start(file) {
  const d = read(await load(file)),
    many = d.kind.length,
    [first, b, c, e] = [0, 1, 2, 3].map((k) => d.blocks.subarray(k * many, (k + 1) * many));
  T = new Uint32Array(4 * many);
  kind = d.kind;
  side = new Float32Array(many);
  for (let i = 0, at = 0; i < many; i++) {
    at += first[i];
    T.set([at, at + b[i], at + c[i], at + e[i]], 4 * i);
    for (let k = 0; k < 4; k++) side[i] += d.at[3 * T[4 * i + k]] / 4;
  }
  next = neighbours(T, d.at.length / 3);
  const { about, at, bones, weights, three, by, follows, muscle, breast, cables, cable_kind } = d;
  postMessage({ t: 'blocks', about, many, at, bones, weights, three, by, follows, kind, muscle, breast, cables, cable_kind });
}

/** two blocks are neighbours when they share three corners */
function neighbours(T, points) {
  const all = T.length, // as many faces as corners
    size = 1 << Math.ceil(Math.log2(all)),
    table = new Int32Array(size).fill(-1),
    out = new Int32Array(all).fill(-1),
    low = new Uint32Array(all),
    mid = new Uint32Array(all),
    high = new Uint32Array(all);
  for (let f = 0; f < all; f++) {
    const o = f & ~3,
      [i, j, k] = FACES[f & 3],
      [a, b, c] = [T[o + i], T[o + j], T[o + k]],
      lo = Math.min(a, b, c),
      hi = Math.max(a, b, c),
      me = a + b + c - lo - hi;
    ((low[f] = lo), (mid[f] = me), (high[f] = hi));
    let h = (Math.imul(lo, 73856093) ^ Math.imul(me, 19349663) ^ Math.imul(hi, 83492791)) & (size - 1);
    for (; table[h] >= 0; h = (h + 1) & (size - 1)) {
      const g = table[h];
      if (low[g] === lo && mid[g] === me && high[g] === hi) {
        out[f] = g >> 2;
        out[g] = f >> 2;
        break;
      }
    }
    if (out[f] < 0) table[h] = f;
  }
  return out;
}

function show({ kinds, cut }) {
  const there = (b) => (kinds >> kind[b]) & 1 && side[b] < cut;
  let many = 0,
    out = new Uint32Array(1 << 18);
  for (let b = 0; b < kind.length; b++) {
    if (!there(b)) continue;
    for (let k = 0; k < 4; k++) {
      const n = next[4 * b + k];
      if (n >= 0 && there(n)) continue;
      if (4 * many + 4 > out.length) {
        const more = new Uint32Array(2 * out.length);
        more.set(out);
        out = more;
      }
      const f = FACES[k];
      for (let i = 0; i < 3; i++) out[4 * many + i] = T[4 * b + f[i]];
      out[4 * many++ + 3] = (n < 0 ? OUTER : 0) + b;
    }
  }
  const data = out.slice(0, 4 * Math.max(many, 1));
  postMessage({ t: 'faces', faces: data, many }, [data.buffer]);
}
