// What lies under the skin of one character, moment by moment: soft parts that hang and swing (tissue.js), chest and belly that grow with the
// breath, the normals that belong to the skin as it is then, and how red, wet and cold it is (colour.js). It runs anywhere, also without a page; flesh.js runs it in a worker.
import { Colour } from './colour.js';
import { read, Tissue } from './tissue.js';

const CLOSE = 0.0003; // metres: a mesh whose points lie further from those of the file on average is another one

export class Skin {
  // file: what `load` of tissue.js gives. mesh: { points, normals, faces } as they are drawn, in metres and in the order of the .glb
  constructor(file, { points, normals, faces }) {
    const d = (this.d = read(file));
    this.n = d.one.length;
    fits(d, points);
    this.tissue = new Tissue(d);
    this.points = Float32Array.from(points);
    this.home = Float32Array.from(normals);
    this.stirs(faces);
    this.colour = d.zone_many ? new Colour(d, this.points) : null; // files made before 28 December 2026 have no zones
  }

  // The points that can move at all, and the faces round them: the rest of the body keeps its normals.
  stirs(faces) {
    const { d, n } = this,
      { one, lay_at } = d, // one: which point of the closed skin each point is; a mesh repeats those on a seam
      many = lay_at.length - 1,
      moves = new Uint8Array(many),
      turns = new Uint8Array(many); // whose normal can change
    for (let k = 0; k < many; k++) moves[k] = lay_at[k + 1] > lay_at[k];
    for (const i of d.breath_at) moves[one[i]] = 1;
    const corners = (f) => [one[faces[f]], one[faces[f + 1]], one[faces[f + 2]]];
    for (let f = 0; f < faces.length; f += 3) if (corners(f).some((k) => moves[k])) for (const k of corners(f)) turns[k] = 1;
    const round = [];
    for (let f = 0; f < faces.length; f += 3) if (corners(f).some((k) => turns[k])) round.push(faces[f], faces[f + 1], faces[f + 2]);
    const all = Uint32Array.from({ length: n }, (_, i) => i);
    this.faces = Uint32Array.from(round);
    this.turning = all.filter((i) => turns[one[i]]);
    this.moving = all.filter((i) => moves[one[i]]);
    this.sum = new Float32Array(3 * many);
    this.turned = new Float32Array(3 * n);
    this.x = this.points.slice();
    this.flat = this.normals(this.x).slice(); // the normals of a file are smoother than those of its faces: only what changes is added to them
  }

  // normals of the points that can turn, from the faces
  normals(x) {
    const { faces, sum, turning, turned } = this,
      { one } = this.d;
    sum.fill(0);
    for (let f = 0; f < faces.length; f += 3) {
      const a = 3 * faces[f],
        b = 3 * faces[f + 1],
        c = 3 * faces[f + 2],
        ux = x[b] - x[a],
        uy = x[b + 1] - x[a + 1],
        uz = x[b + 2] - x[a + 2],
        vx = x[c] - x[a],
        vy = x[c + 1] - x[a + 1],
        vz = x[c + 2] - x[a + 2],
        nx = uy * vz - uz * vy,
        ny = uz * vx - ux * vz,
        nz = ux * vy - uy * vx;
      for (let k = 0; k < 3; k++) {
        const o = 3 * one[faces[f + k]];
        sum[o] += nx;
        sum[o + 1] += ny;
        sum[o + 2] += nz;
      }
    }
    for (let k = 0; k < turning.length; k++) {
      const i = 3 * turning[k],
        o = 3 * one[turning[k]],
        l = 1 / (Math.sqrt(sum[o] ** 2 + sum[o + 1] ** 2 + sum[o + 2] ** 2) || 1);
      turned[i] = sum[o] * l;
      turned[i + 1] = sum[o + 1] * l;
      turned[i + 2] = sum[o + 2] * l;
    }
    return turned;
  }

  // One moment. bones: J x 12 in the order of `names`, dt: seconds since the last one, air: litres in the lungs on top of a quiet breath out.
  // -> { offset, normals }, three numbers for each point: the offset is added to the points of the file before the bones move them
  step(bones, dt, air = 0, offset = new Float32Array(3 * this.n), normals = new Float32Array(3 * this.n)) {
    const { moving, turning, points, x, flat, home } = this;
    offset.set(this.tissue.step(bones, dt));
    this.breathe(air, offset);
    for (let k = 0; k < moving.length; k++) for (let i = 3 * moving[k], e = i + 3; i < e; i++) x[i] = points[i] + offset[i];
    const turned = this.normals(x);
    normals.set(home);
    for (let k = 0; k < turning.length; k++) {
      const i = 3 * turning[k],
        nx = home[i] + turned[i] - flat[i],
        ny = home[i + 1] + turned[i + 1] - flat[i + 1],
        nz = home[i + 2] + turned[i + 2] - flat[i + 2],
        l = 1 / (Math.sqrt(nx * nx + ny * ny + nz * nz) || 1);
      normals[i] = nx * l;
      normals[i + 1] = ny * l;
      normals[i + 2] = nz * l;
    }
    return { offset, normals };
  }

  // the skin over all depths of breath is a mixture of a few ways to move
  breathe(air, offset) {
    const { breath_at: at, breath: much, breath_by: way, air: steps, shape } = this.d,
      ways = shape.breath[1],
      last = steps.length - 1,
      t = Math.min(Math.max(air / steps[1], 0), last - 1e-6),
      s = Math.floor(t);
    for (let r = 0; r < ways; r++) {
      const v = much[ways * s + r] + (t - s) * (much[ways * (s + 1) + r] - much[ways * s + r]);
      for (let k = 0, o = 3 * r * at.length; k < at.length; k++, o += 3) {
        const i = 3 * at[k];
        offset[i] += v * way[o];
        offset[i + 1] += v * way[o + 1];
        offset[i + 2] += v * way[o + 2];
      }
    }
  }

  get names() {
    return this.d.about.bones;
  }

  clear() {
    this.tissue.clear();
  }
}

// A file made for another character, or for an older version of it, would tear the skin. It has the middles of 256 pieces of the list of points.
function fits({ sum, one }, points) {
  const n = one.length,
    many = sum.length / 3;
  if (points.length !== 3 * n)
    throw new Error(`this file is for a character with ${n} points, not ${points.length / 3}: make it again (python -m neuralbody prepare)`);
  for (let p = 0; p < many; p++) {
    const from = Math.floor((p * n) / many),
      to = Math.floor(((p + 1) * n) / many),
      middle = [0, 0, 0];
    for (let i = from; i < to; i++) for (let q = 0; q < 3; q++) middle[q] += points[3 * i + q] / (to - from);
    const far = Math.hypot(...middle.map((v, q) => v - sum[3 * p + q]));
    if (far > CLOSE)
      throw new Error(
        `this file is for another character or another version of it: points ${from} to ${to - 1} lie ${(1000 * far).toFixed(1)} mm away. Make it again`,
      );
  }
}
