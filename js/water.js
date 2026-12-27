// Water on the skin of a body that moves: what a shower or a tap hits, what lies in the bath, how it runs down from there, what a towel takes away, and
// how warm it is. It works on the closed points of the prepared file, in the room, in g of water per m2.
//
//   const water = new Water(d, points, faces);                    // d: the file as `read` of tissue.js gives it
//   water.step({ streams, still, rubs }, bones, dt);              // about ten times a second; -> has anything changed that can be seen
//   water.pieces(...)                                             // the same a little at a time
//   water.film; water.warm; water.runs                            // for every closed point: g/m2; degrees C it is warmer than skin likes to be;
//                                                                 // 0..1, how much water runs over it just now
//   water.drips                                                   // [{ at: closed point, much: g a second }]: where it falls off, the most first
//
// All places in metres, in the axes of the bones, y up:
//   streams   [{ from: [x, y, z], to: [x, y, z], radius: [begin, end], flow: litres a minute, warmth: degrees C }]
//   still     [{ outline: [[x, z], ...], floor, height, warmth }]     the bath: everything inside and below `height` is under water
//   rubs      [{ at: [x, y, z], reach, dry: 0..1 }]                   a towel, 1 as long as it is dry itself
const STAYS = 35; // g/m2 that cling to the skin before it runs, as in blood.py
export const SHOWS = 60; // that count as 1
const HOLDS = 240; // more than that splashes off
const BEHIND = 0.04; // metres: what lies further behind the first skin in a stream is in its shade
const CELL = 0.025; // metres, the grid over the stream in which that is looked at: wider than the skin's own
const WIDE = 0.025; // metres: a drop lands on skin that lies no further to the side
const HOPS = 3; // points of the skin that water passes in one step; at ten steps a second about 0.3 m/s
const DRIES = 0.03; // g/m2 a second in a room, a third of an hour until wet skin is dry
const [RUNS, DRIPS] = [1, 2];
const LOOKS = 4; // places in one step for which it is found out anew where their drops land
const HOLDS_FOR = 1; // seconds that this is taken as true, as the body moves
const RUBBED = 6; // times a second that a dry towel takes what is there
const LIKES = 36; // degrees C that feel like nothing
const FEELS = 6; // seconds until skin has the warmth of the water on it
const KEEPS = 60; // and until it has lost it again
const RUNNING = 100; // g a second over each metre of width that count as 1: about what a shower sends down a body
const EVENS = 0.3; // seconds over which that is evened out
const FALLS = [20, 0.05]; // places at most where water is said to fall off, and g a second, one drop, at least
const FAINT = 0.005; // g a second: less than a drop in ten seconds is nothing
const SEEN = 0.02; // a change of this part of SHOWS can be seen

export class Water {
  constructor(d, points, faces) {
    const n = (this.n = d.rides.length);
    this.d = d;
    this.home = new Float32Array(3 * n);
    d.one.forEach((o, i) => this.home.set(points.subarray(3 * i, 3 * i + 3), 3 * o));
    this.neighbours(faces);
    for (const k of ['film', 'warm', 'touched', 'told', 'passes', 'flows', 'runs', 'ran']) this[k] = new Float32Array(n);
    this.drips = [];
    this.fine = this.area.map((v) => 1 / (Math.sqrt(v) * RUNNING)); // `runs` of a point for each g a second that passes it
    this.x = new Float32Array(3 * n);
    this.high = new Float32Array(n); // how high every point is
    this.more = new Float32Array(n);
    this.part = new Float32Array(faces.length); // see `leads`
    this.gives = Float32Array.from({ length: faces.length }); // skin of a point for each m2 of the neighbour
    for (let o = 0; o < n; o++) for (let k = this.at[o]; k < this.at[o + 1]; k++) this.gives[k] = this.area[o] / this.area[this.of[k]];
    this.turn = 0;
    this.ways = new Uint8Array(n); // RUNS, DRIPS, or 0 as long as nobody has looked
    ((this.hits = new Uint32Array(n)), (this.cells = new Uint32Array(n)), (this.deep = new Float32Array(2 * n))); // of one stream
    this.wet = false; // is there any water
    this.below = new Map(); // where drops land that fall from a place with nothing lower round it: point -> [point or -1 for the floor, when]
  }

  // which points lie next to each other on the skin, how much skin each has, and where it faces
  neighbours(corners) {
    const { n, home: x } = this;
    const { one } = this.d;
    const area = (this.area = new Float32Array(n).fill(1e-9));
    const faces = (this.faces = new Float32Array(3 * n)); // as it was made
    // the skin is closed: every edge belongs to two faces, one that goes along it and one that comes back
    const at = (this.at = new Uint32Array(n + 1));
    for (let k = 0; k < corners.length; k++) at[one[corners[k]] + 1]++;
    for (let o = 0; o < n; o++) at[o + 1] += at[o];
    const next = at.slice();
    this.of = new Uint32Array(corners.length);
    for (let f = 0; f < corners.length; f += 3) {
      const three = [one[corners[f]], one[corners[f + 1]], one[corners[f + 2]]];
      const [a, b, c] = three;
      ((this.of[next[a]++] = b), (this.of[next[b]++] = c), (this.of[next[c]++] = a));
      const [ux, uy, uz] = [x[3 * b] - x[3 * a], x[3 * b + 1] - x[3 * a + 1], x[3 * b + 2] - x[3 * a + 2]];
      const [vx, vy, vz] = [x[3 * c] - x[3 * a], x[3 * c + 1] - x[3 * a + 1], x[3 * c + 2] - x[3 * a + 2]];
      const [nx, ny, nz] = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
      const size = Math.sqrt(nx * nx + ny * ny + nz * nz) / 6;
      for (const o of three) ((area[o] += size), (faces[3 * o] += nx), (faces[3 * o + 1] += ny), (faces[3 * o + 2] += nz));
    }
    for (let i = 0; i < 3 * n; i += 3) {
      const l = Math.sqrt(faces[i] ** 2 + faces[i + 1] ** 2 + faces[i + 2] ** 2) || 1;
      ((faces[i] /= l), (faces[i + 1] /= l), (faces[i + 2] /= l));
    }
  }

  // where every point is in the room; each goes with the bone that has the most to say about it
  place(bones) {
    const { n, x, high, home } = this;
    const { rides } = this.d;
    for (let o = 0, i = 0; o < n; o++, i += 3) {
      const m = 12 * rides[o];
      const [a, b, c] = [home[i], home[i + 1], home[i + 2]];
      x[i] = bones[m] * a + bones[m + 1] * b + bones[m + 2] * c + bones[m + 3];
      high[o] = x[i + 1] = bones[m + 4] * a + bones[m + 5] * b + bones[m + 6] * c + bones[m + 7];
      x[i + 2] = bones[m + 8] * a + bones[m + 9] * b + bones[m + 10] * c + bones[m + 11];
    }
  }

  // all of it at once -> has anything changed that can be seen
  step(water, bones, dt) {
    const work = this.pieces(water, bones, dt);
    for (;;) {
      const { done, value } = work.next();
      if (done) return value;
    }
  }

  // the same in a few pieces, for a page that has only a few milliseconds each time
  *pieces(water, bones, dt) {
    const { streams = [], still = [], rubs = [] } = water ?? {};
    const comes = streams.length + still.length > 0;
    if (!comes && !this.wet) return false;
    this.place(bones);
    this.touched.fill(NaN);
    this.looks = LOOKS;
    // which way it runs changes only as the body moves: every other point looks anew each time
    for (let o = (this.turn ^= 1); o < this.n; o += 2) this.ways[o] = 0;
    this.time = (this.time ?? 0) + dt;
    for (const s of streams) this.hit(s, bones, dt);
    this.passes.fill(0);
    for (let k = 0; k < HOPS; k++) {
      yield;
      this.run(k === 0);
    }
    for (const s of still) this.cover(s);
    for (const r of rubs) this.rub(r, dt);
    return this.settle(comes, dt);
  }

  hit({ from, to, radius: [r0, r1], flow, warmth = LIKES }, bones, dt) {
    const { n, x, film, touched, faces, hits, deep, cells } = this;
    const { rides } = this.d;
    const [fx, fy, fz] = from;
    const way = to.map((v, k) => v - from[k]);
    const long = Math.hypot(...way) || 1e-9;
    const [ux, uy, uz] = way.map((v) => v / long);
    // two axes across the stream
    const [ax, ay, az] = Math.abs(uy) < 0.9 ? unit([-uz, 0, ux]) : unit([0, uz, -uy]);
    const [bx, by, bz] = [uy * az - uz * ay, uz * ax - ux * az, ux * ay - uy * ax];
    const most = Math.max(r0, r1);
    const wide = Math.ceil((2 * most) / CELL) + 1;
    const first = new Float32Array(wide * wide).fill(Infinity);
    let many = 0;
    for (let o = 0; o < n; o++) {
      const i = 3 * o;
      const px = x[i] - fx;
      const py = x[i + 1] - fy;
      const pz = x[i + 2] - fz;
      const t = px * ux + py * uy + pz * uz;
      if (t < 0 || t > long) continue;
      const a = px * ax + py * ay + pz * az;
      const b = px * bx + py * by + pz * bz;
      const r = r0 + ((r1 - r0) * t) / long;
      if (a * a + b * b > r * r) continue;
      // skin that looks away from the stream is not hit, and less water comes to skin that it only grazes
      const m = 12 * rides[o];
      const p = faces[i];
      const q = faces[i + 1];
      const s = faces[i + 2];
      const nx = bones[m] * p + bones[m + 1] * q + bones[m + 2] * s;
      const ny = bones[m + 4] * p + bones[m + 5] * q + bones[m + 6] * s;
      const nz = bones[m + 8] * p + bones[m + 9] * q + bones[m + 10] * s;
      const meets = -(ux * nx + uy * ny + uz * nz);
      if (meets < 0.02) continue;
      const cell = Math.floor((a + most) / CELL) * wide + Math.floor((b + most) / CELL);
      first[cell] = Math.min(first[cell], t);
      ((hits[many] = o), (cells[many] = cell), (deep[2 * many] = t), (deep[2 * many + 1] = meets / (Math.PI * r * r)), many++);
    }
    const comes = ((1000 * flow) / 60) * dt;
    for (let k = 0; k < many; k++) {
      const o = hits[k];
      if (deep[2 * k] > first[cells[k]] + BEHIND) continue;
      film[o] = Math.min(film[o] + comes * deep[2 * k + 1], Math.max(HOLDS, film[o]));
      touched[o] = warmth;
    }
  }

  cover({ outline, floor, height, warmth = LIKES }) {
    const { n, x, film, touched } = this;
    for (let o = 0; o < n; o++) {
      const y = x[3 * o + 1];
      if (y > height || y < floor || !inside(outline, x[3 * o], x[3 * o + 2])) continue;
      film[o] = Math.max(film[o], SHOWS);
      touched[o] = warmth;
    }
  }

  // what does not cling goes to those round it that lie lower, most to the lowest; where there are none, it drips
  // tells: whether it brings its warmth along, too; once in a step is enough
  run(tells = true) {
    const { n, film, area, at, of, more, part, ways, warm, touched, passes } = this;
    more.fill(0);
    for (let o = 0; o < n; o++) {
      const over = film[o] - STAYS;
      if (over <= 0) continue;
      film[o] = STAYS;
      passes[o] += over;
      const way = ways[o] || (ways[o] = this.leads(o));
      const brings = LIKES + warm[o]; // its warmth
      if (way === DRIPS) {
        const to = this.lands(o);
        if (to < 0) continue;
        more[to] += (over * area[o]) / area[to];
        if (touched[to] !== touched[to]) touched[to] = brings;
        continue;
      }
      const end = at[o + 1];
      // to those that lie higher goes nothing; to ask that of each would take longer than to add it
      for (let k = at[o]; k < end; k++) more[of[k]] += over * part[k];
      if (tells) for (let k = at[o]; k < end; k++) if (part[k] > 0 && touched[of[k]] !== touched[of[k]]) touched[of[k]] = brings;
    }
    for (let o = 0; o < n; o++) film[o] += more[o];
  }

  // which part of the water goes to each of the points round one, in g/m2 there for each one here
  leads(o) {
    const { high, at, of, part, gives } = this;
    const from = at[o];
    const end = at[o + 1];
    const y = high[o];
    let down = 0;
    for (let k = from; k < end; k++) {
      const deep = y - high[of[k]];
      part[k] = deep > 0 ? deep * deep : 0;
      down += part[k];
    }
    if (down < 1e-10) return DRIPS;
    for (let k = from; k < end; k++) part[k] *= gives[k] / down;
    return RUNS;
  }

  // the highest skin right below a place, or -1
  lands(o) {
    const { n, x, below } = this;
    const [known, when] = below.get(o) ?? [-1, -Infinity];
    if (this.time - when < HOLDS_FOR || !this.looks) return known;
    this.looks--;
    const [px, py, pz] = [x[3 * o], x[3 * o + 1] - 0.01, x[3 * o + 2]];
    let found = -1;
    let high = -Infinity;
    for (let k = 0; k < n; k++) {
      const y = x[3 * k + 1];
      if (y < py && y > high && Math.abs(x[3 * k] - px) < WIDE && Math.abs(x[3 * k + 2] - pz) < WIDE) ((high = y), (found = k));
    }
    below.set(o, [found, this.time]);
    return found;
  }

  rub({ at: [ax, ay, az], reach, dry = 1 }, dt) {
    const { n, x, film } = this;
    const left = Math.exp(-RUBBED * dry * dt);
    for (let o = 0; o < n; o++) if ((x[3 * o] - ax) ** 2 + (x[3 * o + 1] - ay) ** 2 + (x[3 * o + 2] - az) ** 2 < reach * reach) film[o] *= left;
  }

  settle(comes, dt) {
    const { n, film, warm, touched, told, runs, ran } = this;
    const gone = DRIES * dt;
    const feel = 1 - Math.exp(-dt / FEELS);
    const keep = Math.exp(-dt / KEEPS);
    let changed = this.passed(dt);
    let any = false;
    for (let o = 0; o < n; o++) {
      const t = touched[o];
      if (t === t) warm[o] += (t - LIKES - warm[o]) * feel;
      else warm[o] *= keep;
      film[o] = Math.max(film[o] - gone, 0);
      if (film[o] > 0 || Math.abs(warm[o]) > 0.5) any = true;
      const looks = Math.min(film[o] / SHOWS, 1) + 0.1 * warm[o];
      if (Math.abs(looks - told[o]) > SEEN) changed = true;
    }
    if (!any) for (const v of [film, warm, this.flows, runs]) v.fill(0);
    this.wet = comes || any;
    if (!changed && this.wet) return false;
    for (let o = 0; o < n; o++) told[o] = Math.min(film[o] / SHOWS, 1) + 0.1 * warm[o];
    ran.set(runs);
    return true;
  }

  // how much water ran over each point, and where it fell off -> has it changed so much that one sees it
  passed(dt) {
    const { n, area, passes, flows, runs, ran, ways, fine, high } = this;
    const even = 1 - Math.exp(-dt / EVENS);
    const falls = [];
    let changed = false;
    for (let o = 0; o < n; o++) {
      if (passes[o] === 0 && flows[o] === 0) continue;
      const flow = flows[o] + even * ((passes[o] * area[o]) / dt - flows[o]); // g a second
      flows[o] = flow < FAINT ? 0 : flow;
      runs[o] = Math.min(flows[o] * fine[o], 1);
      if (Math.abs(runs[o] - ran[o]) > 2 * SEEN || (runs[o] === 0 && ran[o] > 0)) changed = true;
      if (ways[o] === DRIPS && flow > FALLS[1]) falls.push({ at: o, much: flow });
    }
    let low = Infinity;
    for (let o = 0; o < n; o++) if (high[o] < low) low = high[o];
    // not from the soles somebody stands on
    this.drips = falls
      .filter(({ at }) => high[at] > low + 0.01)
      .sort((a, b) => b.much - a.much)
      .slice(0, FALLS[0]);
    return changed;
  }
}

function unit(v) {
  const l = Math.hypot(...v) || 1;
  return v.map((k) => k / l);
}

// is a place on the floor inside the outline
function inside(outline, x, z) {
  let odd = false;
  for (let i = 0, j = outline.length - 1; i < outline.length; j = i++) {
    const [ax, az] = outline[i];
    const [bx, bz] = outline[j];
    if (az > z !== bz > z && x < ((bx - ax) * (z - az)) / (bz - az) + ax) odd = !odd;
  }
  return odd;
}
