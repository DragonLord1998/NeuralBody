// The small network that learned from the slow simulation (train/learn.py): how flesh swings and sags, 60 times a second, from how the bones under it move.
// The chest knows one bone, the rib cage. Belly, seat and thighs know pelvis, spine and thighs, and how hard the muscles pull.
export async function readNet(at) {
  const r = await fetch(at);
  if (!r.ok) throw Error('The network could not be loaded.');
  const data = await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer(),
    end = new Uint8Array(data).indexOf(10) + 1,
    head = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 0, end))),
    { points, shapes: K, big, about, layers, moves, parts = [0], bones: many = 1, groups = 0, places = [], push = 1 } = head;
  let o = end;
  const next = (Kind, n) => ((o += n * Kind.BYTES_PER_ELEMENT), new Kind(data, o - n * Kind.BYTES_PER_ELEMENT, n)),
    size = next(Float32Array, K),
    net = Object.fromEntries(layers.map(([name, rows, across = 1]) => [name, { rows, across, w: next(Float32Array, rows * across) }]));
  for (const m of moves) ((m.bones = next(Float32Array, 12 * many * m.steps)), (m.truth = next(Float32Array, K * m.steps)), (m.pull = next(Float32Array, groups * m.steps)), (m.force = m.touched ? next(Float32Array, 3 * places.length * m.steps) : null), (m.long = (m.steps - 1) / 60));
  const table = next(Int16Array, K * 3 * points);

  const times = ({ rows, across, w }, x, out, add) => {
    for (let i = 0, k = 0; i < rows; i++) {
      let s = add ? add.w[i] : 0;
      for (let j = 0; j < across; j++) s += w[k++] * x[j];
      out[i] = s;
    }
    return out;
  };
  const bend = (x) => { for (let i = 0; i < x.length; i++) if (x[i] < 0) x[i] = Math.exp(x[i]) - 1; return x; },
    { line_weight: line, bent_0_weight: A, bent_0_bias: a, bent_2_weight: B, bent_2_bias: b, bent_4_weight: C, bent_4_bias: c } = net,
    input = new Float32Array(line.across), l0 = new Float32Array(K), l1 = new Float32Array(A.rows), l2 = new Float32Array(B.rows), l3 = new Float32Array(K);
  const place = (m, [x, y, z]) => [0, 4, 8].map((k) => m[k] * x + m[k + 1] * y + m[k + 2] * z + m[k + 3]);
  // how fast the bones turned from one step to the next, in their own axes
  const turns = (m, n) => {
    const W = (i, j) => (m[i] * (m[j] - n[j]) + m[4 + i] * (m[4 + j] - n[4 + j]) + m[8 + i] * (m[8 + j] - n[8 + j])) * 60;
    return [(W(2, 1) - W(1, 2)) / 2, (W(0, 2) - W(2, 0)) / 2, (W(1, 0) - W(0, 1)) / 2];
  };

  const split = (bones) => parts.map((p) => bones.slice(12 * p, 12 * p + 12));

  /** Flesh that moves: begin(bones) where it stands still, then step(bones, pull) 60 times a second. bones: 3 rows of 4 numbers for each;
   *  pull: how hard each group of muscles pulls, where the network knows muscles; force: newtons at each of `places`, or null. now, before: how much of each shape is there */
  function flesh() {
    let z = new Float32Array(K), y = new Float32Array(K), was;
    return {
      begin(bones, amounts) {
        was = split(bones).map((m, j) => ((m = { m, p: place(m, about[j]), w: [0, 0, 0] }), (m.q = m.p), m));
        (z.fill(0), amounts && z.set(amounts), y.set(z));
      },
      step(bones, pull, force) {
        const x = input, now = split(bones);
        x.set(z);
        for (let k = 0; k < K; k++) x[K + k] = z[k] - y[k];
        let n = 2 * K;
        now.forEach((m, j) => {
          const o = was[j], p = place(m, about[j]), w = turns(m, o.m),
            // gravity less the push of the movement
            g = [0, 1, 2].map((k) => (k === 1 ? -9.81 : 0) - (p[k] - 2 * o.p[k] + o.q[k]) * 3600);
          for (let k = 0; k < 3; k++) {
            x[n + k] = (m[k] * g[0] + m[4 + k] * g[1] + m[8 + k] * g[2]) / 9.81 + (k === 1);
            x[n + 3 + k] = w[k] / 4;
            x[n + 6 + k] = w[k] - o.w[k];
          }
          n += 9;
          for (let i = 0; i < 3; i++) for (let l = i; l < 3; l++) x[n++] = (w[i] * w[l]) / 16;
          was[j] = { m, p, q: o.p, w };
        });
        // how each of the others is turned against the first
        const [f, ...others] = now;
        for (const m of others) for (let i = 0; i < 3; i++) for (let l = 0; l < 3; l++) x[n++] = f[i] * m[l] + f[4 + i] * m[4 + l] + f[8 + i] * m[8 + l] - (i === l);
        if (groups) x.set(pull, n);
        n += groups;
        for (let k = 0; k < 3 * places.length; k++) x[n++] = force ? force[k] / push : 0;
        (times(line, x, l0), times(C, bend(times(B, bend(times(A, x, l1, a)), l2, b)), l3, c));
        for (let k = 0; k < K; k++) y[k] = z[k] + l0[k] + l3[k];
        [z, y] = [y, z];
      },
      get now() { return z; },
      get before() { return y; },
    };
  }
  /** amounts of the network -> those that go with `table` */
  const real = (z, y, u, out) => { for (let k = 0; k < K; k++) out[k] = (y[k] + (z[k] - y[k]) * u) * big * size[k]; return out; };
  return { ...head, table, moves, many, groups, places, flesh, real };
}
