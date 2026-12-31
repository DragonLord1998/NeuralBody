// The small network that learned from the slow simulation (train/learn.py): how the chest swings and sags, 60 times a second, from how the rib cage moves.
export async function readNet(at) {
  const r = await fetch(at);
  if (!r.ok) throw Error('The network could not be loaded.');
  const data = await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer(),
    end = new Uint8Array(data).indexOf(10) + 1,
    head = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 0, end))),
    { points, shapes: K, big, about, layers, moves } = head;
  let o = end;
  const next = (Kind, n) => ((o += n * Kind.BYTES_PER_ELEMENT), new Kind(data, o - n * Kind.BYTES_PER_ELEMENT, n)),
    size = next(Float32Array, K),
    net = Object.fromEntries(layers.map(([name, rows, across = 1]) => [name, { rows, across, w: next(Float32Array, rows * across) }]));
  for (const m of moves) ((m.bones = next(Float32Array, 12 * m.steps)), (m.truth = next(Float32Array, K * m.steps)), (m.long = (m.steps - 1) / 60));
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
  const place = (m) => [0, 4, 8].map((k) => m[k] * about[0] + m[k + 1] * about[1] + m[k + 2] * about[2] + m[k + 3]);
  // how fast the bones turned from one step to the next, in their own axes
  const turns = (m, n) => {
    const W = (i, j) => (m[i] * (m[j] - n[j]) + m[4 + i] * (m[4 + j] - n[4 + j]) + m[8 + i] * (m[8 + j] - n[8 + j])) * 60;
    return [(W(2, 1) - W(1, 2)) / 2, (W(0, 2) - W(2, 0)) / 2, (W(1, 0) - W(0, 1)) / 2];
  };

  /** A chest that moves: begin(bones) where it stands still, then step(bones) 60 times a second. now, before: how much of each shape is there */
  function chest() {
    let z = new Float32Array(K), y = new Float32Array(K), m1, p1, p2, w1;
    return {
      begin(bones, amounts) {
        ((m1 = bones), (p1 = p2 = place(bones)), (w1 = [0, 0, 0]));
        (z.fill(0), amounts && z.set(amounts), y.set(z));
      },
      step(bones) {
        const p = place(bones), w = turns(bones, m1), x = input,
          // gravity less the push of the movement
          g = [0, 1, 2].map((k) => (k === 1 ? -9.81 : 0) - (p[k] - 2 * p1[k] + p2[k]) * 3600);
        x.set(z);
        for (let k = 0; k < K; k++) x[K + k] = z[k] - y[k];
        for (let k = 0; k < 3; k++) {
          x[2 * K + k] = (bones[k] * g[0] + bones[4 + k] * g[1] + bones[8 + k] * g[2]) / 9.81 + (k === 1);
          x[2 * K + 3 + k] = w[k] / 4;
          x[2 * K + 6 + k] = (w[k] - w1[k]) * 60 / 60;
        }
        for (let i = 0, n = 2 * K + 9; i < 3; i++) for (let j = i; j < 3; j++) x[n++] = (w[i] * w[j]) / 16;
        (times(line, x, l0), times(C, bend(times(B, bend(times(A, x, l1, a)), l2, b)), l3, c));
        for (let k = 0; k < K; k++) y[k] = z[k] + l0[k] + l3[k];
        [z, y] = [y, z];
        ((m1 = bones), (p2 = p1), (p1 = p), (w1 = w));
      },
      get now() { return z; },
      get before() { return y; },
    };
  }
  /** amounts of the network -> those that go with `table` */
  const real = (z, y, u, out) => { for (let k = 0; k < K; k++) out[k] = (y[k] + (z[k] - y[k]) * u) * big * size[k]; return out; };
  return { ...head, table, moves, chest, real };
}
