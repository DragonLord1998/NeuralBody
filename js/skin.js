// What lies under the skin of one character, moment by moment: soft parts that hang and swing (tissue.js), chest and belly that grow with the
// breath, muscles that swell (muscles.js), dents where something presses (contact.js), the normals that belong to the skin as it is then, and how red,
// wet and cold it is (colour.js). It runs anywhere, also without a page; flesh.js runs it in a worker.
import { Colour } from './colour.js';
import { Contact } from './contact.js';
import { learnedOf } from './learned.js';
import { Muscles } from './muscles.js';
import { load, read, Tissue } from './tissue.js';

const PIECE = 700; // points of the skin above muscles whose normals are worked out together
const SEEN = 0.005; // a change of the skin below that needs no new normals, as part of the distance to the next point: at most about half a degree
const FINE = 0.0002; // metres: points closer than this count as so far apart
const FULL = 1.5; // the relief grows no further than this, however strong the muscles are made: beyond it skin looks lumpy
const FAINT = 0.03; // of the relief at full pull: a tenth of a millimetre, or half a degree
const COMES = 1.5; // seconds in which the muscles come when they are switched on, and go: under 0.1 mm a picture on somebody who stands ready to jump
const CLOSE = 0.0003; // metres: a mesh whose points lie further from those of the file on average is another one

/** The skin for a mesh from an address or from bytes. When a character is made anew, its next file lies beside the one from before for a while,
 *  alex.other.flesh beside alex.flesh, as a page may still have either of the two characters. It is asked for only if the first does not fit */
export async function skinOf(from, mesh) {
  const file = await load(from);
  const made = (file, at) => Object.assign(new Skin(file, mesh), { from: at });
  try {
    return made(file, from);
  } catch (e) {
    const other = typeof from === 'string' ? from.replace(/(\.[^./?#]+)(?=$|[?#])/, '.other$1') : from;
    if (other === from) throw e;
    const second = await load(other).catch((none) => {
      throw /: 4(?!29)\d\d$/.test(none.message) ? e : none; // there is none; or a server is busy, and then nobody knows
    });
    try {
      return made(second, other);
    } catch {
      throw e;
    }
  }
}

export class Skin {
  // file: what `load` of tissue.js gives. mesh: { points, normals, faces } as they are drawn, in metres and in the order of the .glb
  constructor(file, { points, normals, faces }) {
    const d = (this.d = read(file));
    this.n = d.one.length;
    fits(d, points);
    this.tissue = new Tissue(d);
    this.points = Float32Array.from(points);
    this.home = Float32Array.from(normals);
    this.muscles = d.thick_many ? new Muscles(d) : null; // nor muscles
    this.flexes = Boolean(this.muscles); // switch them off here
    this.strong = 1; // how far they rise: 1 as in life
    this.much = this.flexes ? 1 : 0; // and just now, on the way there
    this.faces_ = faces;
    this.stirs(faces);
    if (this.muscles) this.swells(faces);
    if (d.tense_at) {
      const as = new Int32Array(d.lay_at.length - 1).fill(-1);
      d.tense_at.forEach((o, k) => (as[o] = k));
      this.leans = Uint32Array.from(d.one.keys()).filter((i) => as[d.one[i]] >= 0); // the points of the mesh that have a part in the relief
      this.leanAs = this.leans.map((i) => as[d.one[i]]);
    }
    this.contact = d.lay_at.length > 1 ? new Contact(d, this.points, faces) : null; // null: nothing is touched
    this.colour = d.zone_many ? new Colour(d, this.points) : null; // files made before 28 December 2026 have no zones
  }

  /** the networks that copy the slow simulation, if the file names some: they come in as soon as they are there. A page goes on without them until then */
  async learn() {
    const { learned } = this.d.about;
    if (!learned || !/^\w+:/.test(this.from)) return false; // from bytes nobody knows where the other file lies
    const made = learnedOf(await load(new URL(learned, this.from).href), this.d);
    this.learns(made);
    return true;
  }

  /** from now on the networks that copy the slow simulation move the flesh they know: what `learnedOf` of learned.js gives. null: the springs again */
  learns(learned) {
    if (learned) learned.here = this.tissue.last ? 0 : 1; // whoever is there already gets them little by little
    if (learned) learned.wanted = this.tissue.learned?.wanted ?? true;
    this.tissue.learned = learned;
    if (learned && this.worn) this.wears(this.worn);
    this.stirs(this.faces_);
    if (this.muscles) this.swells(this.faces_);
  }

  /** how hard clothes press on every point of the mesh, N/m2, from now on; null: nothing is worn */
  wears(pressure) {
    this.worn = pressure;
    this.tissue.learned?.wears(this.contact && pressure ? this.newtons(pressure) : null);
  }

  // the same as a force at each place of the closed skin, in the axes of the file: fabric presses straight in
  newtons(pressure) {
    const { born, first } = this.contact;
    return born.map((v, k) => -v * pressure[first[Math.floor(k / 3)]] || 0);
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
    if (this.tissue.learned) for (const o of this.tissue.learned.on) moves[o] = 1;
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

  // The points above muscles, in pieces: most of them are at rest most of the time, and then keep their normals
  swells(faces) {
    const { d, n } = this;
    const { one } = d;
    const many = d.thick_many.length;
    const lifts = Uint8Array.from(d.thick_many, (k, o) => (k || d.round_many?.[o] ? 1 : 0));
    for (const o of d.cord_at) lifts[o] = 1;
    const all = Uint32Array.from({ length: n }, (_, i) => i);
    this.lifted = all.filter((i) => lifts[one[i]]);
    // which way the closed skin rises
    this.out = new Float32Array(3 * many);
    const flat = this.normals(this.points, { faces, turning: all, turned: new Float32Array(3 * n) });
    one.forEach((o, i) => this.out.set(flat.subarray(3 * i, 3 * i + 3), 3 * o));
    // those that turn with them, without those whose normals are new at every moment anyway
    const soft = new Uint8Array(many);
    for (const i of this.turning) soft[one[i]] = 1;
    const near = new Uint8Array(many);
    const next = new Float32Array(many).fill(Infinity); // how far it is to the next point; the mesh is a hundred times finer at the lips than on a thigh
    for (let f = 0; f < faces.length; f += 3) {
      const corners = [one[faces[f]], one[faces[f + 1]], one[faces[f + 2]]];
      if (!corners.some((o) => lifts[o])) continue;
      for (let k = 0; k < 3; k++) {
        const [o, u] = [corners[k], corners[(k + 1) % 3]];
        near[o] = soft[o] ? 0 : 1;
        const [a, b] = [3 * faces[f + k], 3 * faces[f + ((k + 1) % 3)]];
        const long = Math.max(FINE, Math.hypot(...[0, 1, 2].map((q) => this.points[a + q] - this.points[b + q])));
        next[o] = Math.min(next[o], long);
        next[u] = Math.min(next[u], long);
      }
    }
    const list = Array.from(near.keys()).filter((o) => near[o]);
    list.sort((a, b) => d.rides[a] - d.rides[b] || a - b);
    const piece = new Int16Array(many).fill(-1);
    list.forEach((o, k) => (piece[o] = Math.floor(k / PIECE)));
    const parts = Array.from({ length: Math.ceil(list.length / PIECE) }, () => ({ faces: [], turning: [] }));
    for (let f = 0; f < faces.length; f += 3) {
      const three = [faces[f], faces[f + 1], faces[f + 2]];
      for (const k of new Set(three.map((i) => piece[one[i]]))) if (k >= 0) parts[k].faces.push(...three);
    }
    for (const i of all) if (piece[one[i]] >= 0) parts[piece[one[i]]].turning.push(i);
    this.pieces = parts.map((p, k) => {
      const closed = Uint32Array.from(list.slice(k * PIECE, (k + 1) * PIECE));
      const made = { faces: Uint32Array.from(p.faces), turning: Uint32Array.from(p.turning), closed, was: new Float32Array(closed.length) };
      const fine = Float32Array.from(closed, (o) => 1 / next[o]);
      const turned = this.normals(this.points, { ...made, turned: this.turned });
      return {
        ...made,
        fine,
        turned: this.turned,
        flat: Float32Array.from({ length: 3 * p.turning.length }, (_, i) => turned[3 * p.turning[(i / 3) | 0] + (i % 3)]),
      };
    });
    this.calm = this.home.slice(); // the normals of the points above muscles alone, as they were last worked out
  }

  // normals of the points that can turn, from the faces
  normals(x, { faces, turning, turned } = this) {
    const { sum } = this,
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
      for (let k = f; k < f + 3; k++) {
        const o = 3 * one[faces[k]];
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
  // more: what the muscles want to know, see `step` in muscles.js; and arms and holds: what is felt, see flesh.js
  // -> { offset, normals }, three numbers for each point: the offset is added to the points of the file before the bones move them; and tense, one for
  // each of `leans`: how much of the relief of the muscles shows there, or null while nobody pulls
  step(bones, dt, air = 0, offset = new Float32Array(3 * this.n), normals = new Float32Array(3 * this.n), more) {
    const { moving, turning, points, x, flat, home } = this;
    const lift = this.pull(bones, dt, more);
    const { learned } = this.tissue;
    if (learned) {
      learned.step(bones, dt, this.muscles);
      learned.lays(this.tissue.softness, this.tissue.carried);
      // that muscles get thicker is in what the network says already
      if (lift) learned.on.forEach((o, k) => (lift[o] *= 1 - learned.here * Math.min(1, learned.thick[k])));
    }
    offset.set(this.tissue.step(bones, dt, this.contact && (() => this.contact.step(this.tissue, bones, dt, more))));
    this.breathe(air, offset);
    if (lift) this.flex(lift, offset);
    if (this.contact) (this.contact.lifts(this.tissue, offset), this.contact.settles(this.tissue, offset));
    for (let k = 0; k < moving.length; k++) for (let i = 3 * moving[k], e = i + 3; i < e; i++) x[i] = points[i] + offset[i];
    const turned = this.normals(x);
    this.contact?.turns(this.sum);
    normals.set(this.calm ?? home);
    for (let k = 0; k < turning.length; k++) mixed(home, turned, flat, normals, 3 * turning[k], 3 * turning[k]);
    if (learned?.here) this.poses(learned, bones, normals);
    return { offset, normals, tense: this.shows() };
  }

  // Where a hip bends deeply, skin goes as far as the bones fold it, and in the pose of the file it lies inside out. So there the normals are taken from the
  // skin in the room, and turned back, as whoever draws it turns them with the bones
  poses(learned, bones, normals) {
    const { posed, bends, here } = learned;
    const { of, bones: who, much, each } = posed;
    const { x, home, flat } = this;
    const { one } = this.d;
    if (this.posing !== learned) {
      this.posing = learned;
      const slot = new Int32Array(this.d.lay_at.length - 1).fill(-1);
      of.forEach((o, k) => (slot[o] = k));
      this.of = { first: new Int32Array(of.length), faces: [], turning: [], slot: [] };
      one.forEach((o, i) => {
        const k = slot[o];
        if (k < 0) return;
        this.of.first[k] = i;
        if (bends[k]) (this.of.turning.push(i), this.of.slot.push(k));
      });
      const { faces } = this;
      for (let f = 0; f < faces.length; f += 3) {
        const three = [0, 1, 2].map((q) => slot[one[faces[f + q]]]);
        if (three.every((k) => k >= 0)) this.of.faces.push(...three);
      }
      this.of.faces = Uint32Array.from(this.of.faces);
      Object.assign(this.of, { m: new Float64Array(9 * of.length), at: new Float64Array(3 * of.length), sum: new Float64Array(3 * of.length) });
    }
    const { first, faces, turning, slot, m, at, sum } = this.of;
    m.fill(0);
    sum.fill(0);
    for (let k = 0; k < of.length; k++) {
      const [a, b, c] = [x[3 * first[k]], x[3 * first[k] + 1], x[3 * first[k] + 2]];
      for (let r = 0; r < 3; r++) {
        let [u, v, w, t] = [0, 0, 0, 0];
        for (let j = each * k; j < each * k + each; j++) {
          const [s, q] = [much[j], 12 * who[j] + 4 * r];
          ((u += s * bones[q]), (v += s * bones[q + 1]), (w += s * bones[q + 2]), (t += s * bones[q + 3]));
        }
        ((m[9 * k + 3 * r] = u), (m[9 * k + 3 * r + 1] = v), (m[9 * k + 3 * r + 2] = w));
        at[3 * k + r] = u * a + v * b + w * c + t;
      }
    }
    for (let f = 0; f < faces.length; f += 3) {
      const [a, b, c] = [3 * faces[f], 3 * faces[f + 1], 3 * faces[f + 2]];
      const [ux, uy, uz] = [at[b] - at[a], at[b + 1] - at[a + 1], at[b + 2] - at[a + 2]];
      const [vx, vy, vz] = [at[c] - at[a], at[c + 1] - at[a + 1], at[c + 2] - at[a + 2]];
      const [nx, ny, nz] = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
      for (const o of [a, b, c]) ((sum[o] += nx), (sum[o + 1] += ny), (sum[o + 2] += nz));
    }
    for (let j = 0; j < turning.length; j++) {
      const [i, k] = [3 * turning[j], slot[j]];
      const [a, b, c, d, e, f, g, h, l] = m.subarray(9 * k, 9 * k + 9);
      const [p, q, r] = sum.subarray(3 * k, 3 * k + 3);
      // the way back is the inverse of the mixture of the bones, but for its size
      const nx = (e * l - f * h) * p + (c * h - b * l) * q + (b * f - c * e) * r;
      const ny = (f * g - d * l) * p + (a * l - c * g) * q + (c * d - a * f) * r;
      const nz = (d * h - e * g) * p + (b * g - a * h) * q + (a * e - b * d) * r;
      const size = 1 / (Math.hypot(nx, ny, nz) || 1);
      const now = [nx * size, ny * size, nz * size];
      const part = bends[k] * here;
      let long = 0;
      for (let s = 0; s < 3; s++) long += (now[s] += home[i + s] - flat[i + s]) ** 2;
      long = Math.sqrt(long) || 1;
      for (let s = 0; s < 3; s++) normals[i + s] = (1 - part) * normals[i + s] + (part * now[s]) / long;
      const whole = 1 / (Math.hypot(normals[i], normals[i + 1], normals[i + 2]) || 1);
      for (let s = 0; s < 3; s++) normals[i + s] *= whole;
    }
  }

  // how much of the relief is to be seen at each point of `leans`. null: nowhere so much that one would see it, and then drawing it costs nothing
  shows() {
    const { much, muscles, leans } = this;
    if (!leans || !much || muscles.quiet) return null;
    const out = new Float32Array(leans.length);
    let most = 0;
    for (let k = 0; k < leans.length; k++) most = Math.max(most, (out[k] = Math.min(much, FULL) * muscles.shown[this.leanAs[k]]));
    return most < FAINT ? null : out;
  }

  // the muscles pull: the flesh above them gets firmer, and the skin rises by so much
  pull(bones, dt, more) {
    const { muscles, flexes } = this;
    if (!muscles || (!flexes && !this.much && !this.rises)) return null;
    const [to, step] = [flexes ? this.strong : 0, Math.min(dt, 0.1) / COMES];
    this.much += Math.min(Math.max(to - this.much, -step), step);
    const lift = muscles.step(bones, dt, more);
    if (this.much !== 1) for (let o = 0; o < lift.length; o++) lift[o] *= this.much;
    this.tissue.tauten(muscles.taut, Math.min(this.much, 1)); // how firm the flesh is stays as in life
    return lift;
  }

  // the skin above muscles rises along its normals
  flex(lift, offset) {
    const { muscles, points, x } = this;
    const { one } = this.d;
    const { out, lifted } = this;
    const quiet = muscles.quiet || !this.much;
    if (quiet && !this.rises) return;
    for (let k = 0; k < lifted.length; k++) {
      const i = 3 * lifted[k];
      const o = one[lifted[k]];
      const up = lift[o];
      if (up) {
        offset[i] += up * out[3 * o];
        offset[i + 1] += up * out[3 * o + 1];
        offset[i + 2] += up * out[3 * o + 2];
      }
      x[i] = points[i] + offset[i];
      x[i + 1] = points[i + 1] + offset[i + 1];
      x[i + 2] = points[i + 2] + offset[i + 2];
    }
    this.renew(lift, quiet ? 1e-9 : SEEN);
    this.rises = !quiet; // once more after the last one has gone
  }

  // new normals for the pieces whose skin has changed by so much since theirs were worked out
  renew(lift, least) {
    const { pieces, x, home, calm } = this;
    for (const p of pieces) {
      let off = 0;
      for (let k = 0; k < p.closed.length; k++) off = Math.max(off, Math.abs(lift[p.closed[k]] - p.was[k]) * p.fine[k]);
      if (off < least) continue;
      p.closed.forEach((o, k) => (p.was[k] = lift[o]));
      const turned = this.normals(x, p);
      for (let k = 0; k < p.turning.length; k++) mixed(home, turned, p.flat, calm, 3 * p.turning[k], 3 * k);
    }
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
    this.tissue.learned?.clear();
    this.contact?.clear();
    this.muscles?.clear();
  }
}

// the normal of the file, and what has changed since then in that of the faces
function mixed(home, turned, flat, out, i, f) {
  const nx = home[i] + turned[i] - flat[f],
    ny = home[i + 1] + turned[i + 1] - flat[f + 1],
    nz = home[i + 2] + turned[i + 2] - flat[f + 2],
    l = 1 / (Math.sqrt(nx * nx + ny * ny + nz * nz) || 1);
  out[i] = nx * l;
  out[i + 1] = ny * l;
  out[i + 2] = nz * l;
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
