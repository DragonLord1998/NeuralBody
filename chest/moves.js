/** the way a skin looks: x y z of each corner -> `now`: those, and the way it looks */
export function ways(tri, own, now) {
  const points = own.length / 3,
    way = new Float32Array(own.length);
  for (let t = 0; t < tri.length; t += 3) {
    const a = 3 * tri[t], b = 3 * tri[t + 1], c = 3 * tri[t + 2],
      ux = own[b] - own[a], uy = own[b + 1] - own[a + 1], uz = own[b + 2] - own[a + 2],
      vx = own[c] - own[a], vy = own[c + 1] - own[a + 1], vz = own[c + 2] - own[a + 2],
      nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    ((way[a] += nx), (way[a + 1] += ny), (way[a + 2] += nz));
    ((way[b] += nx), (way[b + 1] += ny), (way[b + 2] += nz));
    ((way[c] += nx), (way[c + 1] += ny), (way[c + 2] += nz));
  }
  for (let j = 0; j < points; j++) {
    const l = Math.hypot(way[3 * j], way[3 * j + 1], way[3 * j + 2]) || 1;
    for (let d = 0; d < 3; d++) ((now[6 * j + d] = own[3 * j + d]), (now[6 * j + 3 + d] = way[3 * j + d] / l));
  }
  return now;
}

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
    now = new Float32Array(6 * points);
  let from = 0;
  for (const m of moves) ((m.from = from), (from += m.poses.length), (m.long = (m.poses.length - 1) * m.dt));

  /** The skin as a mix of shapes, on bones that stand somewhere. table: whole numbers up to 32767, for each shape and corner; amounts: how much of each;
   *  bones: 3 rows of 4 numbers. -> x y z and the way the skin looks, for each corner */
  function show(table, amounts, use, bones) {
    own.set(rest);
    for (let k = 0; k < use; k++) {
      const c = amounts[k] / 32767,
        b = k * 3 * points;
      if (c) for (let j = 0; j < own.length; j++) own[j] += c * table[b + j];
    }
    const [a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3] = bones;
    for (let j = 0; j < own.length; j += 3) {
      const [p, q, r] = [own[j], own[j + 1], own[j + 2]];
      own[j] = a0 * p + a1 * q + a2 * r + a3;
      own[j + 1] = b0 * p + b1 * q + b2 * r + b3;
      own[j + 2] = c0 * p + c1 * q + c2 * r + c3;
    }
    return ways(tri, own, now);
  }
  /** bones that are turned at the hip, first forward, then round, and moved */
  function placed(x, y, z, lean, twist) {
    const [cl, sl, ct, st] = [Math.cos(lean), Math.sin(lean), Math.cos(twist), Math.sin(twist)],
      [hx, hy, hz] = head.hip,
      R = [ct, st * sl, st * cl, 0, 0, cl, -sl, 0, -st, ct * sl, ct * cl, 0];
    [x, y, z].forEach((v, k) => (R[4 * k + 3] = v + [hx, hy, hz][k] - R[4 * k] * hx - R[4 * k + 1] * hy - R[4 * k + 2] * hz));
    return R;
  }
  const amounts = new Float32Array(shapes);
  /** move: one of moves; time: seconds; use: how many shapes */
  function at_(move, time, use = shapes) {
    const f = Math.min(Math.max(time / move.dt, 0), move.poses.length - 1.001),
      i = Math.floor(f),
      u = f - i,
      a = (move.from + i) * shapes;
    for (let k = 0; k < use; k++) amounts[k] = mix[a + k] * (1 - u) + mix[a + shapes + k] * u;
    return show(basis, amounts, use, placed(...move.poses[i].map((v, k) => v + (move.poses[i + 1][k] - v) * u)));
  }
  /** metres that the arms have come in */
  function arms(move, time) {
    const f = Math.min(Math.max(time / move.dt, 0), move.arms.length - 1.001),
      i = Math.floor(f);
    return move.arms[i] + (move.arms[i + 1] - move.arms[i]) * (f - i);
  }
  return { ...head, rest, tri, at: at_, show, placed, arms };
}
