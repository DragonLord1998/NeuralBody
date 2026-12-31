// The file with the simulated movements (train/chest.py page): the skin of the trunk as a mix of a few shapes, and where the bones are.
export async function readMoves(at) {
  const r = await fetch(at);
  if (!r.ok) throw Error('The simulated movements could not be loaded.');
  const data = await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer(),
    end = new Uint8Array(data).indexOf(10) + 1,
    head = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 0, end))),
    { points, faces, shapes, moves } = head,
    many = moves.reduce((n, m) => n + m.poses.length, 0);
  let o = end;
  const next = (Kind, n) => ((o += n * Kind.BYTES_PER_ELEMENT), new Kind(data, o - n * Kind.BYTES_PER_ELEMENT, n)),
    rest = next(Float32Array, 3 * points),
    mix = next(Float32Array, many * shapes),
    tri = next(Uint32Array, 3 * faces),
    basis = next(Int16Array, shapes * 3 * points),
    own = new Float32Array(3 * points),
    now = new Float32Array(6 * points),
    way = new Float32Array(3 * points);
  let from = 0;
  for (const m of moves) ((m.from = from), (from += m.poses.length), (m.long = (m.poses.length - 1) * m.dt));

  /** move: one of moves; time: seconds; use: how many shapes. -> x y z and the way the skin looks, for each corner */
  function at_(move, time, use = shapes) {
    const f = Math.min(Math.max(time / move.dt, 0), move.poses.length - 1.001),
      i = Math.floor(f),
      u = f - i,
      a = (move.from + i) * shapes;
    own.set(rest);
    for (let k = 0; k < use; k++) {
      const c = (mix[a + k] * (1 - u) + mix[a + shapes + k] * u) / 32767,
        b = k * 3 * points;
      for (let j = 0; j < own.length; j++) own[j] += c * basis[b + j];
    }
    // the bones: turned at the hip, and moved
    const [x, y, z, lean, twist] = move.poses[i].map((v, k) => v + (move.poses[i + 1][k] - v) * u),
      [cl, sl, ct, st] = [Math.cos(lean), Math.sin(lean), Math.cos(twist), Math.sin(twist)],
      [hx, hy, hz] = head.hip;
    for (let j = 0; j < own.length; j += 3) {
      const p = own[j] - hx,
        q = own[j + 1] - hy,
        r = own[j + 2] - hz,
        s = sl * q + cl * r;
      own[j] = ct * p + st * s + hx + x;
      own[j + 1] = cl * q - sl * r + hy + y;
      own[j + 2] = ct * s - st * p + hz + z;
    }
    way.fill(0);
    for (let t = 0; t < tri.length; t += 3) {
      const [a, b, c] = [3 * tri[t], 3 * tri[t + 1], 3 * tri[t + 2]],
        [ux, uy, uz] = [own[b] - own[a], own[b + 1] - own[a + 1], own[b + 2] - own[a + 2]],
        [vx, vy, vz] = [own[c] - own[a], own[c + 1] - own[a + 1], own[c + 2] - own[a + 2]],
        n = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
      for (const k of [a, b, c]) for (let d = 0; d < 3; d++) way[k + d] += n[d];
    }
    for (let j = 0; j < points; j++) {
      const l = Math.hypot(way[3 * j], way[3 * j + 1], way[3 * j + 2]) || 1;
      for (let d = 0; d < 3; d++) ((now[6 * j + d] = own[3 * j + d]), (now[6 * j + 3 + d] = way[3 * j + d] / l));
    }
    return now;
  }
  /** metres that the arms have come in */
  function arms(move, time) {
    const f = Math.min(Math.max(time / move.dt, 0), move.arms.length - 1.001),
      i = Math.floor(f);
    return move.arms[i] + (move.arms[i + 1] - move.arms[i]) * (f - i);
  }
  return { ...head, rest, tri, at: at_, arms };
}
