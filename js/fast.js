// The loops that cost nearly all the time of tissue.js, and the one that costs the page some, as WebAssembly that works on four numbers at once.
// The module is put together here, instruction by instruction, so there is nothing to compile and no file nobody can read.
// The tables of the network are 24 numbers wide (six vectors of four). If the browser cannot do this, fast() gives null and tissue.js uses its own loops.

export const WIDE = 24;
const I32 = 0x7f;
const V128 = 0x7b;

const small = (v) => {
  const out = [];
  do {
    const b = v & 127;
    v >>>= 7;
    out.push(v ? b | 128 : b);
  } while (v);
  return out;
};
const part = (id, bytes) => [id, ...small(bytes.length), ...bytes];
const list = (items) => [...small(items.length), ...items.flat()];
const word = (s) => [...small(s.length), ...[...s].map((c) => c.charCodeAt(0))];

// instructions
const get = (i) => [0x20, ...small(i)];
const set = (i) => [0x21, ...small(i)];
const number = (v) => {
  const out = [0x41]; // signed: one more byte if the last one would look negative
  for (;;) {
    const b = v & 127;
    v >>= 7;
    if (v === 0 && !(b & 64)) return [...out, b];
    out.push(b | 128);
  }
};
const add = [0x6a];
const times = [0x6c];
const same = [0x46];
const read = [0x28, 2, 0];
const spreads = (at) => [0xfd, 0x09, 2, ...small(at)]; // one number into all four places
const spread = spreads(0);
const take = (at) => [0xfd, 0x00, 2, ...small(at)];
const put = (at) => [0xfd, 0x0b, 2, ...small(at)];
const vtimes = [0xfd, 0xe6, 0x01];
const vadd = [0xfd, 0xe4, 0x01];
const vmost = [0xfd, 0xe9, 0x01];
const nothing = [0xfd, 0x0c, ...new Array(16).fill(0)];
const step = (i, by) => [...get(i), ...number(by), ...add, ...set(i)];
/** goes round until the two are the same; looks before the first time */
const until = (a, b, inside) => [0x02, 0x40, 0x03, 0x40, ...get(a), ...get(b), ...same, 0x0d, 1, ...inside, 0x0c, 0, 0x0b, 0x0b];
const each = (f) => [0, 1, 2, 3, 4, 5].flatMap(f);

/** sums (six vectors from `sum` on) += number at `one` x the row at `row` */
const more = (one, v, row, sum) => [
  ...get(one),
  ...spread,
  ...set(v),
  ...each((k) => [...get(sum + k), ...get(v), ...get(row), ...take(16 * k), ...vtimes, ...vadd, ...set(sum + k)]),
];

const code = (params, ints, vectors, body) => {
  const bytes = [
    ...list([
      [...small(ints), I32],
      [...small(vectors), V128],
    ]),
    ...body,
    0x0b,
  ];
  return { params, bytes: [...small(bytes.length), ...bytes] };
};

// at, its end, of, by, table, out: out = thin matrix x table, for tables of so many vectors of four
// prettier-ignore
const sparse = (wide) => {
  const all = (f) => [0, 1, 2, 3, 4, 5].slice(0, wide).flatMap(f);
  return code(6, 3, 1 + wide, until(0, 1, [
    ...all((k) => [...nothing, ...set(10 + k)]),
    ...get(0), ...read, ...number(4), ...times, ...set(6), ...get(0), ...number(4), ...add, ...read, ...number(4), ...times, ...set(7),
    ...until(6, 7, [
      ...get(2), ...get(6), ...add, ...read, ...number(16 * wide), ...times, ...get(4), ...add, ...set(8),
      ...get(3), ...get(6), ...add, ...spread, ...set(9),
      ...all((k) => [...get(10 + k), ...get(9), ...get(8), ...take(16 * k), ...vtimes, ...vadd, ...set(10 + k)]),
      ...step(6, 4),
    ]),
    ...all((k) => [...get(5), ...get(10 + k), ...put(16 * k)]),
    ...step(0, 4), ...step(5, 16 * wide),
  ]));
};

// prettier-ignore
const LOOPS = {
  // table, its end, bytes of one row, weights, out: out += table x weights
  dense: code(5, 2, 7, until(0, 1, [
    ...each((k) => [...get(4), ...take(16 * k), ...set(8 + k)]),
    ...get(3), ...set(5), ...get(0), ...get(2), ...add, ...set(6),
    ...until(0, 6, [...more(0, 7, 5, 8), ...step(0, 4), ...step(5, 4 * WIDE)]),
    ...each((k) => [...get(4), ...get(8 + k), ...put(16 * k)]),
    ...step(4, 4 * WIDE),
  ])),
  thin: sparse(6),
  // the same for a table of four columns: the way of each point, and nothing
  over: sparse(1),
  // out, its end, a, b, two numbers: out = the first number x a + the second x b
  mix: code(5, 0, 2, [
    ...get(4), ...spreads(0), ...set(5), ...get(4), ...spreads(4), ...set(6),
    ...until(0, 1, [
      ...get(0), ...get(5), ...get(2), ...take(0), ...vtimes, ...get(6), ...get(3), ...take(0), ...vtimes, ...vadd, ...put(0),
      ...step(0, 16), ...step(2, 16), ...step(3, 16),
    ]),
  ]),
  // table, its end: nothing below 0
  positive: code(2, 0, 0, until(0, 1, [...get(0), ...get(0), ...take(0), ...nothing, ...vmost, ...put(0), ...step(0, 16)])),
};

/** the module, for tests too */
export function bytes() {
  const all = Object.entries(LOOPS);
  // prettier-ignore
  return new Uint8Array([
    0, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
    ...part(1, list(all.map(([, f]) => [0x60, ...small(f.params), ...new Array(f.params).fill(I32), 0]))),
    ...part(2, list([[...word('js'), ...word('memory'), 2, 0, 1]])),
    ...part(3, list(all.map((_, i) => small(i)))),
    ...part(7, list(all.map(([name], i) => [...word(name), 0, ...small(i)]))),
    ...part(10, list(all.map(([, f]) => f.bytes))),
  ]);
}

/** arrays: {name: typed array}, all that the loops look at -> the same arrays in the memory of the module, and the loops; or null */
export function fast(arrays, wide = WIDE) {
  try {
    if (wide !== WIDE) return null;
    const module = new WebAssembly.Module(bytes());
    let size = 16;
    for (const v of Object.values(arrays)) size += (v.byteLength + 31) & ~15;
    const memory = new WebAssembly.Memory({ initial: Math.ceil(size / 65536) });
    const { dense, thin, over, mix, positive } = new WebAssembly.Instance(module, { js: { memory } }).exports;
    let at = 16;
    const out = {};
    for (const [k, v] of Object.entries(arrays)) {
      out[k] = new v.constructor(memory.buffer, at, v.length);
      out[k].set(v);
      at += (v.byteLength + 31) & ~15;
    }
    const from = (v) => v.byteOffset;
    const end = (v) => v.byteOffset + v.byteLength;
    return {
      arrays: out,
      dense: (table, a, weights, row, _, to) => (dense(from(table), end(table), 4 * a, from(weights) + 4 * WIDE * row, from(to)), to),
      thin: (rows, of, by, table, _, to) => (thin(from(rows), end(rows) - 4, from(of), from(by), from(table), from(to)), to),
      over: (rows, of, by, table, to) => (over(from(rows), end(rows) - 4, from(of), from(by), from(table), from(to)), to),
      mix: (a, b, two, to) => (mix(from(to), (end(to) + 15) & ~15, from(a), from(b), from(two)), to),
      positive: (v) => (positive(from(v), end(v)), v),
    };
  } catch {
    return null; // an old browser, or a page that forbids WebAssembly
  }
}
