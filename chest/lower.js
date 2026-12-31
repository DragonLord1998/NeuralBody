// The file with belly, seat and thighs in simulated movements (train/lower.py page): a mix of shapes, carried by bones that move against each other.
import { ways } from './moves.js';

export async function readLower(at) {
  const r = await fetch(at);
  if (!r.ok) throw Error('The simulated movements could not be loaded.');
  const data = await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer(),
    end = new Uint8Array(data).indexOf(10) + 1,
    head = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 0, end))),
    { points, faces, shapes, bones, moves, hips } = head,
    many = moves.reduce((n, m) => n + m.steps, 0);
  let o = end;
  const next = (Kind, n) => ((o += n * Kind.BYTES_PER_ELEMENT), new Kind(data, o - n * Kind.BYTES_PER_ELEMENT, n)),
    rest = next(Float32Array, 3 * points),
    file = next(Float32Array, 3 * points),
    weights = next(Float32Array, 4 * points),
    who = next(Uint32Array, 4 * points),
    tri = next(Uint32Array, 3 * faces),
    mix = next(Float32Array, many * shapes),
    ways_ = next(Float32Array, many * bones * 12),
    basis = next(Int16Array, shapes * 3 * points),
    own = new Float32Array(3 * points),
    out = new Float32Array(3 * points),
    now = new Float32Array(6 * points),
    M = new Float32Array(12 * bones);
  let from = 0;
  for (const m of moves) ((m.from = from), (from += m.steps), (m.long = (m.steps - 1) * m.dt));

  /** The skin as a mix of shapes, on bones that stand somewhere. table: whole numbers up to 32767, for each shape and corner; amounts: how much of each;
   *  bones: 3 rows of 4 numbers for each. The hips stay over the same spot, unless there is a seat */
  function show(table, amounts, use, M, seat) {
    own.set(file);
    for (let k = 0; k < use; k++) {
      const c = amounts[k] / 32767,
        s = k * 3 * points;
      for (let j = 0; j < own.length; j++) own[j] += c * table[s + j];
    }
    out.fill(0);
    for (let j = 0; j < points; j++) {
      const x = own[3 * j], y = own[3 * j + 1], z = own[3 * j + 2];
      for (let k = 0; k < 4; k++) {
        const w = weights[4 * j + k];
        if (!w) continue;
        const m = 12 * who[4 * j + k];
        for (let d = 0; d < 3; d++) out[3 * j + d] += w * (M[m + 4 * d] * x + M[m + 4 * d + 1] * y + M[m + 4 * d + 2] * z + M[m + 4 * d + 3]);
      }
    }
    if (!seat) {
      const h = 12 * hips, on = (d) => M[h + 4 * d + 1] + M[h + 4 * d + 3]; // where a point one metre up goes
      const [x, z] = [on(0), on(2)];
      for (let j = 0; j < out.length; j += 3) ((out[j] -= x), (out[j + 2] -= z));
    }
    return ways(tri, out, now);
  }
  const amounts = new Float32Array(shapes);
  /** move: one of moves; time: seconds; use: how many shapes */
  function at_(move, time, use = shapes) {
    const f = Math.min(Math.max(time / move.dt, 0), move.steps - 1.001),
      i = Math.floor(f),
      u = f - i,
      a = (move.from + i) * shapes,
      b = (move.from + i) * 12 * bones;
    for (let k = 0; k < use; k++) amounts[k] = mix[a + k] * (1 - u) + mix[a + shapes + k] * u;
    for (let k = 0; k < M.length; k++) M[k] = ways_[b + k] * (1 - u) + ways_[b + M.length + k] * u;
    return show(basis, amounts, use, M, move.seat.length > 0);
  }
  return { ...head, rest, tri, at: at_, show };
}
