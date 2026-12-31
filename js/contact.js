// What soft parts touch: the own arms and hands, something that is carried, furniture, floor and walls. Where one of them would go into the skin, the flesh
// gives way in front of it and moves aside: what is pressed in at one place rises round it, so that it takes as much room as before. When nothing
// presses any more it comes back within half a second, without swinging. How it hangs and swings (tissue.js) goes on underneath and knows nothing of it.
//
//   const contact = new Contact(d, points, faces);     // d: what `read` of tissue.js gives
//   contact.furnish(rows, 0);                          // see flesh.js
//   contact.step(tissue, bones, dt, { arms, holds });  // while tissue.js makes a step: -> how far every point is pushed on top of its own way, or null
//   contact.lifts(tissue, offset);                     // afterwards: what breath and muscles have added,
//   contact.settles(tissue, offset);                   // the skin itself is laid onto what presses,
//   contact.turns(sum);                                // and which way it looks now
//
// It works at the points of the soft layer, 20 mm apart, for any body: how deep flesh is, how soft, and which way is out stand in the file. A pointer or a
// finger of whoever looks on is none of these things and moves nothing here. Where a network knows what a force does (learned.js), it is told how hard things
// press, and the whole breast goes out of the way, not only the place that is touched.

const BACK = 0.13; // seconds in which two thirds of a dent are gone
const GIVES = 0.5; // so much of its depth flesh can be pressed in at most,
const STILL = 0.4; // and the skin between two points this much of it more, until it lies on what presses,
const MOST = 0.04; // but both together never further than this, in metres. What is deeper in it stays there: then the movement has to keep away
const LIGHT = 0.01; // metres that a thing which is soft itself presses flesh in at most: the rest is for the cushion to give way
const YIELDS = 0.03; // metres in which it comes to press two thirds of that
const RISES = 0.6; // and so much of that it can rise beside it
const DEEP = 0.1; // metres: whoever stands deeper in a box than this is not pressed by it, but in the wrong place; from here on it lets go,
const LOST = 0.16; // and here it has
const LONG = 0.9; // metres: a carried thing that is longer, a broom or a vacuum cleaner, fills so little of the box round it that it is left out
const THINGS = 8; // boxes that are looked at in one moment
const CRUMB = 1e-12; // cubic metres: a thousandth of a cubic millimetre is not passed on
const ENOUGH = 1e-9; // where so much comes by, a place takes its full part of what is left over
const SLICES = 16; // moments in which the whole skin is looked at once
const STAYS = 0.35; // seconds that the skin at a place still lies on things after the last touch there: a point that just reaches one does so in one moment
const COMES = 0.1; // and not in the next. And in this time it comes to lie on them, or leaves them
const STEEP = 3; // times as far as it is in the skin of a bar, or beyond the edge of a box, a place goes at most
const OUT = 0.4; // skin that looks out of a side of a box by so much (the cosine) is not pressed by that side,
const ASIDE = 0.2; // and by all of it from here on
const CLOSE = 0.02; // metres: what is not even so near to a thing cannot rise into it
const BELOW = [-Infinity, -Infinity, -Infinity];
const ROUNDS = 3; // steps from point to point that flesh moves aside at most, 20 mm each
const CALM = 0.07; // seconds in which what is seen follows two thirds of the way while nobody moves: there it may not tremble when a point comes to
const NEARLY = 0.002; // touch and the next one leaves. And metres that body or thing move in which it follows so far, so that nothing lags behind them
const CREEPS = 0.004; // and in one moment no further than they have moved in it, and this much on top: nothing goes into flesh faster than it comes
const [BAR, BOX, FLOOR, SOFT] = [0, 1, 2, 3];
const KEEPS = 0.5; // part of what comes past that a free place keeps
const LEAST = 1e-5; // metres: less is no dent
const ARMS = [
  ['upper_arm', 'forearm', 0.35, 1], // nearer to the shoulder arm and chest are one
  ['forearm', 'hand', 0, 1],
];
// How arms hang while somebody stands relaxed, in radians: away from the body, ahead, and how far the elbow is bent. What touches then has always done
// so, and nobody shall look another way for it
const PALM = 3; // bars side by side that make a palm; each piece of a finger is one
const ROLLS = [-Math.PI / 2, 0, Math.PI / 2]; // how the hand at a hanging arm can be turned
const HAND = 0.25; // metres: no part of a hand is farther from the middle of its palm
const FIRM = 5e4; // newtons a cubic metre: how hard a dent presses on what lies below it. 2 cm under a palm are about 8 N
const HANGS = [0.12, 0.2, 0.3].flatMap((out) => [-0.08, 0.08].flatMap((ahead) => [0.1, 0.25].map((bent) => [out, ahead, bent])));
const ROOMY = 0.005; // metres on top, as no two people let them hang alike

export class Contact {
  constructor(d, points, faces) {
    this.d = d;
    const n = (this.n = d.most.length);
    this.w = new Float32Array(3 * n); // the dent: metres in the axes of each point, on top of what tissue.js says
    this.shown = new Float32Array(3 * n); // and as it is seen: it follows, see `follows`
    this.q = new Float64Array(3 * n); // where each point is in the room
    this.out = new Float64Array(3 * n); // the way out there
    for (const k of ['lost', 'kept', 'free', 'owed', 'paid']) this[k] = new Float32Array(n);
    this.now = new Uint32Array(n); // what is touched in this moment: a bit for each thing
    this.seen = new Float32Array(n);
    this.way = [0, 0, 0, 1]; // and how far it counts, see `leaves`
    this.lists = []; // of points, used again in every moment
    this.things = [];
    this.since = new Float32Array(n).fill(9); // seconds since something touched a point or one next to it
    this.cut = 0; // cubic metres that had risen in the last moment and could not stay
    this.rose = new Float32Array(n); // metres that a point has risen in this moment
    this.lies = new Float32Array(n); // how far the skin there lies on what is near: 0..1
    this.more = new Float32Array(3 * n); // by breath and muscles, a moment ago
    this.feels = this.odd = false;
    this.some = false; // is there any dent
    this.moved = 0; // metres that the body or what touches it went in the last moment
    this.left = 0; // metres that something still is in the skin, because flesh does not give way any further
    this.boxes = [];
    this.floor = null;
    this.low = [0, 0, 0]; // of all points in the room
    this.high = [0, 0, 0];
    // what is on its way to the neighbours, and where: twice, as one is read while the other is written
    for (const k of ['pool', 'next']) this[k] = new Float64Array(n);
    for (const k of ['list', 'then']) this[k] = new Uint32Array(8 * n);
    this.part = Float64Array.from({ length: n }, (_, i) => 1 / Math.max(1, d.near_at[3 * i + 1] - d.near_at[3 * i]));
    this.was = new Float64Array(3 * n); // where the bones had carried each point a moment ago,
    this.had = {}; // and where the arms and what is in the hands were
    this.follow = 1; // so much of the way what is seen goes in this moment
    this.measure(points, faces);
    this.limbs(points);
  }

  // what stands around: rows of x, y, z of the middle, width, height, depth, turn. floor: its height, or null
  furnish(rows = [], floor = null) {
    this.boxes = rows.map(([x, y, z, w, h, l, turn = 0]) => {
      const [c, s] = [Math.cos(turn), Math.sin(turn)];
      return box([x, y, z], [c, 0, s, 0, 1, 0, -s, 0, c], [w / 2, h / 2, l / 2]);
    });
    this.floor = floor;
  }

  measure(points, faces) {
    const { d, n } = this;
    const { one, lay_at: at, lay_of: of, lay_by: by, frame, most, soft } = d;
    const many = at.length - 1;
    const first = (this.first = new Int32Array(many).fill(-1)); // a point of the mesh for each of the closed skin
    one.forEach((o, i) => first[o] < 0 && (first[o] = i));
    const area = new Float64Array(3 * many);
    for (let f = 0; f < faces.length; f += 3) {
      const [a, b, c] = [3 * faces[f], 3 * faces[f + 1], 3 * faces[f + 2]];
      const [e, g] = [b, c].map((o) => [0, 1, 2].map((q) => points[o + q] - points[a + q]));
      const flat = [e[1] * g[2] - e[2] * g[1], e[2] * g[0] - e[0] * g[2], e[0] * g[1] - e[1] * g[0]];
      for (let k = f; k < f + 3; k++) for (let q = 0; q < 3; q++) area[3 * one[faces[k]] + q] += flat[q] / 6;
    }
    // room: by how much the body grows when a point goes one metre along each of its axes. above: the point of the mesh that goes with it most
    this.owes = area;
    this.born = Float64Array.from(area);
    const file = new Float64Array(3 * n);
    const best = new Float32Array(n);
    this.above = new Int32Array(n);
    for (let o = 0; o < many; o++)
      for (let k = at[o]; k < at[o + 1]; k++) {
        const i = of[k];
        for (let q = 0; q < 3; q++) file[3 * i + q] += by[k] * area[3 * o + q];
        if (by[k] > best[i]) ((best[i] = by[k]), (this.above[i] = first[o]));
      }
    this.room = Float32Array.from({ length: 3 * n }, (_, k) => {
      const [i, q] = [Math.floor(k / 3), k % 3];
      return frame[9 * i + q] * file[3 * i] + frame[9 * i + 3 + q] * file[3 * i + 1] + frame[9 * i + 6 + q] * file[3 * i + 2];
    });
    this.file = new Float64Array(3 * n);
    this.slice = 0;
    const usual = Float32Array.from({ length: n }, (_, i) => this.room[3 * i + 2]).sort()[n >> 1];
    // how far it can go in and out; at the border of a soft region not at all
    this.gives = Float32Array.from({ length: n }, (_, i) => Math.min(GIVES * (most[i] - 0.03), MOST / (1 + STILL)) * Math.min(1, 2 * soft[i]));
    this.rises = Float32Array.from({ length: n }, (_, i) => (this.room[3 * i + 2] > 0.2 * usual ? this.gives[i] * RISES : 0));
    // The skin between the points: which of them carries each place most, and how far it can still go when they have
    this.points = points;
    this.same_at = new Uint32Array(many + 1); // points of the mesh that lie at one place
    this.same_of = new Uint32Array(one.length);
    one.forEach((o) => this.same_at[o + 1]++);
    for (let o = 0; o < many; o++) this.same_at[o + 1] += this.same_at[o];
    const next = this.same_at.slice();
    one.forEach((o, i) => (this.same_of[next[o]++] = i));
    const skin = Array.from({ length: n }, () => []);
    this.still = new Float32Array(many);
    this.laid = new Float32Array(3 * many); // how far each place of the closed skin is laid on what presses, in the axes of the file,
    this.lay_shown = new Float32Array(3 * many); // and as it is seen
    this.is_laid = new Uint8Array(many);
    this.lays = new Uint32Array(many); // the places where there is any of it
    this.many_laid = 0;
    for (let o = 0; o < many; o++) {
      let k = at[o];
      let whole = 0;
      for (let j = k; j < at[o + 1]; j++) {
        if (by[j] > by[k]) k = j;
        this.still[o] += STILL * by[j] * this.gives[of[j]];
        whole += by[j];
      }
      if (whole > 0.2) skin[of[k]].push(o);
    }
    this.skin = skin.map((some) => Uint32Array.from(some));
    // points that hang on the same bone are looked at together
    const groups = new Map();
    for (let i = 0; i < n; i++) {
      let k = d.bones_at[i];
      for (let j = k; j < d.bones_at[i + 1]; j++) if (d.bones_by[j] > d.bones_by[k]) k = j;
      if (!groups.has(d.bones_of[k])) groups.set(d.bones_of[k], []);
      groups.get(d.bones_of[k]).push(i);
    }
    this.groups = [...groups.values()].map((all) => ({ all: Uint32Array.from(all), low: [0, 0, 0], high: [0, 0, 0] }));
  }

  // the arms as round bars, as thick as this body has them. Files made before 28 December 2026 do not say where they are
  limbs(points) {
    const { d, n, first } = this;
    this.arms = [];
    this.hands = [];
    if (!d.rides) return;
    const out = Float64Array.from({ length: 3 * n }, (_, k) => d.frame[9 * Math.floor(k / 3) + 3 * (k % 3) + 2]);
    // ways as the chest has them, left, up and ahead, in the axes of the file
    const made = d.part_made.subarray(9 * d.about.parts.indexOf('chest'));
    const inFile = (v) => [0, 1, 2].map((q) => made[q] * v[0] + made[3 + q] * v[1] + made[6 + q] * v[2]);
    const joint = (r) => d.part_joint.subarray(3 * r, 3 * r + 3);
    for (const side of 'lr') {
      const pair = [];
      for (const [from, to, begin, end] of ARMS) {
        const [p, q] = [from, to].map((k) => d.about.parts.indexOf(`${k}_${side}`));
        const [a, b] = [joint(p), joint(q)];
        const way = [0, 1, 2].map((k) => b[k] - a[k]);
        const long = way[0] ** 2 + way[1] ** 2 + way[2] ** 2;
        const bone = d.part_bone[p];
        const at = (x) => Math.min(Math.max(((x[0] - a[0]) * way[0] + (x[1] - a[1]) * way[1] + (x[2] - a[2]) * way[2]) / long, 0), 1);
        const off = (x, t) => Math.hypot(...[0, 1, 2].map((k) => x[k] - a[k] - t * way[k]));
        const seen = [];
        d.rides.forEach((r, o) => {
          if (r !== bone || first[o] < 0) return;
          const x = points.subarray(3 * first[o], 3 * first[o] + 3);
          const t = at(x);
          if (t > begin && t < end) seen.push([t, off(x, t)]);
        });
        if (seen.length < 8) continue;
        const thick = (lo, hi) => {
          const some = seen.filter(([t]) => t >= lo && t <= hi).map(([, r]) => r).sort((u, v) => u - v); // prettier-ignore
          return some.length ? some[some.length >> 1] : seen.reduce((s, [, r]) => s + r / seen.length, 0);
        };
        const span = end - begin;
        const [ra, rb] = [thick(begin, begin + 0.3 * span), thick(end - 0.3 * span, end)];
        const arm = {
          bone,
          begin,
          end,
          long: Math.sqrt(long),
          a: [0, 1, 2].map((k) => a[k] + begin * way[k]),
          b: [0, 1, 2].map((k) => a[k] + end * way[k]),
          ra,
          rb,
        };
        // its own flesh, and that of the armpit, does not touch it
        arm.own = Uint8Array.from({ length: n }, (_, i) => {
          const x = d.x.subarray(3 * i, 3 * i + 3);
          return off(x, at(x)) < 1.6 * Math.max(ra, rb) ? 1 : 0;
        });
        pair.push(arm);
      }
      if (pair.length < 2) continue;
      this.arms.push(...pair);
      const [upper, fore] = pair;
      const own = upper.own.map((v, i) => v | fore.own[i]);
      const spared = new Float32Array(n);
      const shoulder = joint(d.about.parts.indexOf(`upper_arm_${side}`));
      const sign = side === 'l' ? 1 : -1;
      const hangs = (aside, ahead) => inFile([sign * Math.sin(aside), -Math.cos(aside) * Math.cos(ahead), Math.cos(aside) * Math.sin(ahead)]);
      const along = (x, v, far) => x.map((q, p) => q + far * v[p]);
      for (const [aside, ahead, bent] of HANGS) {
        const [v, u] = [hangs(aside, ahead), hangs(aside, ahead + bent)];
        const elbow = along([...shoulder], v, upper.long);
        for (const { a, b, ra, rb } of [
          { ...upper, a: along([...shoulder], v, upper.begin * upper.long), b: elbow },
          { ...fore, a: elbow, b: along(elbow, u, fore.long) },
        ]) {
          const thick = bar(a, b, ra + ROOMY, rb + ROOMY);
          for (let i = 0; i < n; i++)
            if (!own[i])
              spared[i] = Math.max(spared[i], inside(thick, i, ...d.x.subarray(3 * i, 3 * i + 3), ...out.subarray(3 * i, 3 * i + 3), this.way));
        }
      }
      for (const arm of pair) Object.assign(arm, { spared, own });
      this.hands.push(this.fingers(points, side, own, out, (hung) => {
        for (const [aside, ahead, bent] of HANGS) {
          const [v, u] = [hangs(aside, ahead), hangs(aside, ahead + bent)];
          const elbow = along([...shoulder], v, upper.long);
          const [from, was] = [joint(d.about.parts.indexOf(`forearm_${side}`)), fore.b.map((q, k) => (q - fore.a[k]) / Math.hypot(...fore.b.map((w, p) => w - fore.a[p])))];
          for (const roll of ROLLS) {
            const t = times(turned(...swings(was, u)), turned(was, roll));
            hung((x) => [0, 1, 2].map((r) => elbow[r] + t[3 * r] * (x[0] - from[0]) + t[3 * r + 1] * (x[1] - from[1]) + t[3 * r + 2] * (x[2] - from[2])));
          }
        }
      }));
    }
  }

  // a hand as round bars: as long and as thick as the skin that goes with each of its bones
  fingers(points, side, own, out, hangs) {
    const { d, n, first } = this;
    const { bones } = d.about;
    const palm = d.part_bone[d.about.parts.indexOf(`hand_${side}`)];
    const bars = [];
    bones.forEach((name, bone) => {
      if (bone !== palm && !name.startsWith(`${bones[palm]}_`)) return;
      const all = [];
      d.rides.forEach((r, o) => r === bone && first[o] >= 0 && all.push(points.subarray(3 * first[o], 3 * first[o] + 3)));
      if (all.length < 12) return;
      const middle = [0, 1, 2].map((q) => all.reduce((s, x) => s + x[q] / all.length, 0));
      const [long, wide, thin] = axes(all, middle);
      const at = (x, v) => (x[0] - middle[0]) * v[0] + (x[1] - middle[1]) * v[1] + (x[2] - middle[2]) * v[2];
      const span = (list, v, part) => { const s = list.map((x) => at(x, v)).sort((a, b) => a - b); return [part, 1 - part].map((p) => s[Math.round(p * (s.length - 1))]); }; // prettier-ignore
      const [left, right] = span(all, wide, 0.03);
      const many = bone === palm ? PALM : 1;
      for (let k = 0; k < many; k++) {
        const [lo, hi] = [k, k + 1].map((v) => left + ((right - left) * v) / many);
        const some = many > 1 ? all.filter((x) => at(x, wide) >= lo && at(x, wide) <= hi) : all;
        if (some.length < 6) continue;
        const [[a, b], [under, over]] = [span(some, long, 0.03), span(some, thin, 0.05)];
        const r = Math.max(0.005, (over - under) / 2);
        const place = (t) => middle.map((v, q) => v + t * long[q] + ((lo + hi) / 2) * wide[q] + ((under + over) / 2) * thin[q]);
        const inset = Math.min(r, (b - a) / 2 - 1e-3); // its ends are round
        bars.push({ bone, a: place(a + inset), b: place(b - inset), ra: r, rb: r, own });
      }
    });
    // no gap at a joint of a finger
    for (const b of bars) {
      const name = bones[b.bone];
      const next = bars.find((o) => bones[o.bone] === name.replace(/\d$/, (v) => +v + 1));
      if (next && next !== b) b.b = next.a.slice();
    }
    const spared = new Float32Array(n);
    const { x } = d;
    hangs((to) => {
      for (const { a, b, ra } of bars) {
        const thick = bar(to(a), to(b), ra + ROOMY, ra + ROOMY);
        for (let i = 0; i < n; i++) {
          if (own[i] || !(x[3 * i] > thick.low[0] && x[3 * i] < thick.high[0] && x[3 * i + 1] > thick.low[1] && x[3 * i + 1] < thick.high[1] && x[3 * i + 2] > thick.low[2] && x[3 * i + 2] < thick.high[2])) continue;
          spared[i] = Math.max(spared[i], inside(thick, i, x[3 * i], x[3 * i + 1], x[3 * i + 2], out[3 * i], out[3 * i + 1], out[3 * i + 2], this.way));
        }
      }
    });
    for (const b of bars) b.spared = spared;
    return { bone: palm, middle: bars.length ? bars[0].a : [0, 0, 0], bars };
  }

  clear() {
    for (const k of ['w', 'shown', 'owed', 'paid', 'laid', 'lay_shown', 'is_laid']) this[k].fill(0);
    this.many_laid = 0;
    this.file.fill(0);
    this.slice = 0;
    this.some = false;
    this.left = 0;
    this.since.fill(9);
    this.lies.fill(0);
    this.cut = 0;
  }

  // One moment. tissue: it knows where its points are by now. arms: are the own ones felt. holds: [{ matrix, box, soft }], what is carried
  // -> the dents, or null if there are none
  step(tissue, bones, dt, { arms = false, holds = null } = {}) {
    const stays = Math.exp(-dt / BACK);
    this.dt = dt;
    if (this.some) this.fades(stays);
    if (this.some) this.pays(stays);
    else this.lost.fill(0);
    this.left = 0;
    this.feels = this.some || arms || holds?.length || this.boxes.length || this.floor !== null;
    this.things = [];
    if (!this.feels) return null;
    this.moved = this.places(tissue);
    const things = (this.things = this.near(bones, arms ? this.touching(bones) : [], holds || []));
    this.follow = 1 - Math.exp(-dt / CALM - this.moved / NEARLY);
    this.now.fill(0);
    if (things.length && (this.press(things, false) || this.some)) {
      this.aside(ROUNDS);
      this.press(things, true); // what rises can touch, too
      for (let i = 0; i < this.n; i++) this.cut += this.lost[i];
    }
    if (!this.some) return null;
    if (things.length && tissue.learned?.feels) this.pushes(tissue.learned, bones);
    const { w, shown, follow } = this;
    const most = this.moved + CREEPS;
    for (let k = 0; k < w.length; k += 3) {
      const x = follow * (w[k] - shown[k]);
      const y = follow * (w[k + 1] - shown[k + 1]);
      const z = follow * (w[k + 2] - shown[k + 2]);
      const far = x * x + y * y + z * z;
      const part = far > most * most ? most / Math.sqrt(far) : 1;
      shown[k] += part * x;
      shown[k + 1] += part * y;
      shown[k + 2] += part * z;
    }
    return shown;
  }

  // Skin that hangs or is pressed flat looks another way than it was made, and then a step takes more or less room. sum: which way every place of the
  // closed skin looks now, as skin.js has it, six times its area. Half of it counts, half of how it was: so a dent and what rises are equal to about a
  // hundredth. A part of the skin at a time
  turns(sum) {
    if (!this.some) return;
    const { d, n, born, owes, file, room } = this;
    const { lay_at: at, lay_of: of, lay_by: by, frame } = d;
    const many = at.length - 1;
    const [from, to] = [this.slice, this.slice + 1].map((k) => Math.floor((k * many) / SLICES));
    for (let o = from; o < to; o++) {
      const end = at[o + 1];
      if (at[o] === end) continue;
      const x = (owes[3 * o] = born[3 * o] / 2 + sum[3 * o] / 12);
      const y = (owes[3 * o + 1] = born[3 * o + 1] / 2 + sum[3 * o + 1] / 12);
      const z = (owes[3 * o + 2] = born[3 * o + 2] / 2 + sum[3 * o + 2] / 12);
      for (let k = at[o]; k < end; k++) {
        const i = 3 * of[k];
        file[i] += by[k] * x;
        file[i + 1] += by[k] * y;
        file[i + 2] += by[k] * z;
      }
    }
    this.slice = (this.slice + 1) % SLICES;
    if (this.slice) return;
    for (let i = 0; i < n; i++)
      for (let q = 0, k = 3 * i, a = 9 * i; q < 3; q++)
        room[k + q] = frame[a + q] * file[k] + frame[a + 3 + q] * file[k + 1] + frame[a + 6 + q] * file[k + 2];
    file.fill(0);
  }

  // what the skin took a moment ago is given back beside it; what was given for it before has faded with the rest. All that rises and all that is
  // pressed in are weighed against each other, too
  pays(stays) {
    const { n, w, room, owed, paid, lost, free: press } = this;
    let more = this.cut; // room that is missing: what sank back a moment ago will do so again, so others have to rise by that much more
    this.cut = 0;
    let whole = 0;
    for (let i = 0, k = 0; i < n; i++, k += 3) {
      lost[i] = owed[i] - stays * paid[i];
      paid[i] = owed[i];
      const v = room[k] * w[k] + room[k + 1] * w[k + 1] + room[k + 2] * w[k + 2];
      more += owed[i] - v - lost[i];
      whole += press[i] = Math.max(-v, 0);
    }
    if (whole > CRUMB) for (let i = 0; i < n; i++) lost[i] += (more * press[i]) / whole;
  }

  // offset: the whole way of every point of the mesh, in the axes of the file, as it is drawn
  lifts({ offset: own, m }, offset) {
    const { n, above, more } = this;
    if (!this.feels || (this.odd = !this.odd)) return; // they are slow: every other moment is enough
    for (let i = 0, k = 0; i < n; i++, k += 3) {
      const v = 3 * above[i];
      const x = offset[v] - own[v];
      const y = offset[v + 1] - own[v + 1];
      const z = offset[v + 2] - own[v + 2];
      for (let p = 0, s = 12 * i; p < 3; p++, s += 4) more[k + p] = m[s] * x + m[s + 1] * y + m[s + 2] * z;
    }
  }

  // What moves the skin evens it out, so a bar would still stick in it by some millimetres. Here every place of the skin near a thing comes to lie on it.
  // The room that this takes is owed to the places beside it
  settles({ m }, offset) {
    const { things, skin, owed, q, out, now, since, lies, dt, way, d } = this;
    owed.fill(0);
    if (!this.some) return;
    for (let j = 0; j < this.many_laid; j++) this.laid.fill(0, 3 * this.lays[j], 3 * this.lays[j] + 3);
    for (let i = 0; i < now.length; i++) since[i] += dt;
    for (let i = 0; i < now.length; i++) {
      if (!now[i]) continue;
      since[i] = 0;
      for (let k = d.near_at[3 * i], end = d.near_at[3 * i + 1]; k < end; k++) since[d.near_of[k]] = 0;
    }
    for (let i = 0; i < now.length; i++) lies[i] = since[i] < STAYS ? Math.min(1, lies[i] + dt / COMES) : Math.max(0, lies[i] - dt / COMES);
    for (let t = 0; t < things.length; t++) {
      const { thing, points, count } = things[t];
      const { own, kind, at } = thing;
      if (kind === SOFT) continue; // that comes to lie on the skin, not the skin on it
      for (let j = 0; j < count; j++) {
        const i = points[j];
        if (!lies[i] || (own !== null && own[i])) continue;
        // Its skin may reach farther than the point itself. So it is laid no further than the point is within CLOSE of the thing, or all of it would come at once
        const most = CLOSE - beside(thing, q[3 * i], q[3 * i + 1], q[3 * i + 2]);
        if (most <= 0) continue;
        if (kind === BAR) {
          this.round(thing, i, skin[i], m, offset, most);
          continue;
        }
        // all the skin of a point leaves a box by the same side
        let side = 0;
        if (kind === BOX) side = leaves(at, q[3 * i], q[3 * i + 1], q[3 * i + 2], out[3 * i], out[3 * i + 1], out[3 * i + 2], way);
        else ((way[0] = 0), (way[1] = 1), (way[2] = 0));
        this.flat(at, side, i, skin[i], m, offset, most);
      }
    }
    this.follows(offset);
  }

  // What is seen of it goes there little by little while nobody moves, like the dents
  follows(offset) {
    const { laid, lay_shown: shown, lays, is_laid, same_at: at, same_of: of, follow } = this;
    const most = STILL * (this.moved + CREEPS);
    let many = 0;
    for (let j = 0; j < this.many_laid; j++) {
      const o = lays[j];
      const dx = follow * (laid[3 * o] - shown[3 * o]);
      const dy = follow * (laid[3 * o + 1] - shown[3 * o + 1]);
      const dz = follow * (laid[3 * o + 2] - shown[3 * o + 2]);
      const far = dx * dx + dy * dy + dz * dz;
      const part = far > most * most ? most / Math.sqrt(far) : 1;
      const x = (shown[3 * o] += part * dx);
      const y = (shown[3 * o + 1] += part * dy);
      const z = (shown[3 * o + 2] += part * dz);
      for (let k = at[o], end = at[o + 1]; k < end; k++) {
        const v = 3 * of[k];
        offset[v] += x;
        offset[v + 1] += y;
        offset[v + 2] += z;
      }
      if (x * x + y * y + z * z > LEAST * LEAST) lays[many++] = o;
      else is_laid[o] = shown[3 * o] = shown[3 * o + 1] = shown[3 * o + 2] = 0;
    }
    this.many_laid = many;
  }

  // the skin of point i leaves a flat side
  flat(at, side, i, near, m, offset, most) {
    const { points, first, way, laid } = this;
    const s = 12 * i;
    const vx = way[0];
    const vy = way[1];
    const vz = way[2];
    const nx = m[s] * vx + m[s + 4] * vy + m[s + 8] * vz;
    const ny = m[s + 1] * vx + m[s + 5] * vy + m[s + 9] * vz;
    const nz = m[s + 2] * vx + m[s + 6] * vy + m[s + 10] * vz;
    // how high the side is, along the way out
    const high = side ? at[0] * vx + at[1] * vy + at[2] * vz + at[11 + Math.abs(side)] : at[0];
    const from = high - (m[s + 3] * vx + m[s + 7] * vy + m[s + 11] * vz);
    for (let l = 0; l < near.length; l++) {
      const o = near[l];
      const v = 3 * first[o];
      const x = points[v] + offset[v] + laid[3 * o];
      const y = points[v + 1] + offset[v + 1] + laid[3 * o + 1];
      const z = points[v + 2] + offset[v + 2] + laid[3 * o + 2];
      let deep = from - nx * x - ny * y - nz * z;
      if (!(deep > 1e-6)) continue;
      const part = side ? grips(deep) * way[3] : 1;
      if (side) {
        const px = m[s] * x + m[s + 1] * y + m[s + 2] * z + m[s + 3] - at[0];
        const py = m[s + 4] * x + m[s + 5] * y + m[s + 6] * z + m[s + 7] - at[1];
        const pz = m[s + 8] * x + m[s + 9] * y + m[s + 10] * z + m[s + 11] - at[2];
        // Skin that slides over the edge of it comes in beside the side it leaves by, and that too not at once
        for (let c = 0; c < 3; c++)
          if (c !== Math.abs(side) - 1) deep = Math.min(deep, STEEP * (at[12 + c] - Math.abs(at[3 + c] * px + at[6 + c] * py + at[9 + c] * pz)));
      }
      deep = part * Math.min(deep, this.goes(o), most);
      if (deep > 0) this.lay(o, i, deep * nx, deep * ny, deep * nz);
    }
  }

  // and an arm
  round(thing, i, near, m, offset, most) {
    const { points, first, way, out, laid } = this;
    const s = 12 * i;
    for (let l = 0; l < near.length; l++) {
      const o = near[l];
      const v = 3 * first[o];
      const x = points[v] + offset[v] + laid[3 * o];
      const y = points[v + 1] + offset[v + 1] + laid[3 * o + 1];
      const z = points[v + 2] + offset[v + 2] + laid[3 * o + 2];
      const px = m[s] * x + m[s + 1] * y + m[s + 2] * z + m[s + 3];
      const py = m[s + 4] * x + m[s + 5] * y + m[s + 6] * z + m[s + 7];
      const pz = m[s + 8] * x + m[s + 9] * y + m[s + 10] * z + m[s + 11];
      const deep = Math.min(inside(thing, i, px, py, pz, out[3 * i], out[3 * i + 1], out[3 * i + 2], way), this.goes(o), most);
      if (!(deep > 1e-6)) continue;
      const dx = deep * (m[s] * way[0] + m[s + 4] * way[1] + m[s + 8] * way[2]);
      const dy = deep * (m[s + 1] * way[0] + m[s + 5] * way[1] + m[s + 9] * way[2]);
      const dz = deep * (m[s + 2] * way[0] + m[s + 6] * way[1] + m[s + 10] * way[2]);
      this.lay(o, i, dx, dy, dz);
    }
  }

  // how far place o can still go: two things that press there share it
  goes(o) {
    const { laid, still } = this;
    return still[o] - Math.sqrt(laid[3 * o] ** 2 + laid[3 * o + 1] ** 2 + laid[3 * o + 2] ** 2);
  }

  lay(o, i, dx, dy, dz) {
    const { laid, is_laid, owes } = this;
    const part = this.lies[i];
    ((dx *= part), (dy *= part), (dz *= part));
    if (!is_laid[o]) ((is_laid[o] = 1), (this.lays[this.many_laid++] = o));
    laid[3 * o] += dx;
    laid[3 * o + 1] += dy;
    laid[3 * o + 2] += dz;
    this.owed[i] -= owes[3 * o] * dx + owes[3 * o + 1] * dy + owes[3 * o + 2] * dz;
  }

  fades(much) {
    const { w, shown } = this;
    let most = 0;
    for (let k = 0; k < w.length; k++) most = Math.max(most, Math.abs((w[k] *= much)), Math.abs(shown[k]));
    if (most < LEAST) this.clear();
  }

  // where every point of the soft layer is, with breath and muscles, which only the skin above it knows -> metres that the bones have moved one at most
  places(tissue) {
    const { n, q, w, out, more, groups, was } = this;
    const u = tissue.hung();
    const [x, axes] = tissue.last;
    this.axes = axes;
    let moved = 0;
    for (let k = 0; k < x.length; k++) ((moved = Math.max(moved, Math.abs(x[k] - was[k]))), (was[k] = x[k]));
    for (let i = 0, k = 0, b = 0; i < n; i++, k += 3, b += 9) {
      const ux = u[k] + w[k];
      const uy = u[k + 1] + w[k + 1];
      const uz = u[k + 2] + w[k + 2];
      q[k] = x[k] + axes[b] * ux + axes[b + 1] * uy + axes[b + 2] * uz + more[k];
      q[k + 1] = x[k + 1] + axes[b + 3] * ux + axes[b + 4] * uy + axes[b + 5] * uz + more[k + 1];
      q[k + 2] = x[k + 2] + axes[b + 6] * ux + axes[b + 7] * uy + axes[b + 8] * uz + more[k + 2];
      out[k] = axes[b + 2];
      out[k + 1] = axes[b + 5];
      out[k + 2] = axes[b + 8];
    }
    this.low.fill(Infinity);
    this.high.fill(-Infinity);
    for (let g = 0; g < groups.length; g++) {
      const { all, low, high } = groups[g];
      for (let p = 0; p < 3; p++) {
        let lo = Infinity;
        let hi = -Infinity;
        for (let j = 0; j < all.length; j++) {
          const v = q[3 * all[j] + p];
          lo = v < lo ? v : lo;
          hi = v > hi ? v : hi;
        }
        low[p] = lo - 0.01;
        high[p] = hi + 0.01;
        this.low[p] = Math.min(this.low[p], low[p]);
        this.high[p] = Math.max(this.high[p], high[p]);
      }
    }
    return moved;
  }

  // the arms, and those hands that are near soft parts at all
  touching(bones) {
    const all = [...this.arms];
    for (const { bone, middle, bars } of this.hands) {
      const x = moved(bones, 12 * bone, middle);
      if (x.every((v, p) => v > this.low[p] - HAND && v < this.high[p] + HAND)) all.push(...bars);
    }
    return all;
  }

  // a dent presses on what lies below it: so hard, at every point that something is in. Whoever knows what a force does moves the flesh by it
  pushes(learned, bones) {
    const { d, n, w, now, room, axes: A, above } = this;
    const m = 12 * d.part_bone[d.about.parts.indexOf('chest')];
    for (let i = 0, k = 0, a = 0; i < n; i++, k += 3, a += 9) {
      if (!now[i] || !(room[k + 2] > 0) || !(w[k + 2] < 0)) continue;
      const much = FIRM * room[k + 2];
      const x = much * (A[a] * w[k] + A[a + 1] * w[k + 1] + A[a + 2] * w[k + 2]);
      const y = much * (A[a + 3] * w[k] + A[a + 4] * w[k + 1] + A[a + 5] * w[k + 2]);
      const z = much * (A[a + 6] * w[k] + A[a + 7] * w[k + 1] + A[a + 8] * w[k + 2]);
      learned.touched(d.one[above[i]], bones[m] * x + bones[m + 4] * y + bones[m + 8] * z, bones[m + 1] * x + bones[m + 5] * y + bones[m + 9] * z, bones[m + 2] * x + bones[m + 6] * y + bones[m + 10] * z);
    }
  }

  // what is close enough to touch, each with the points it can reach
  near(bones, arms, holds) {
    const { floor, boxes, lists } = this;
    const found = [];
    const moves = (key, { low, high }) => {
      const had = this.had[key];
      if (had) for (let p = 0; p < 3; p++) this.moved = Math.max(this.moved, Math.abs(low[p] - had.low[p]), Math.abs(high[p] - had.high[p]));
      this.had[key] = { low, high };
    };
    const reach = (thing) => {
      const points = (lists[found.length] ??= new Uint32Array(this.n));
      const count = this.close(points, thing);
      if (count) found.push({ thing, points, count });
    };
    for (let k = 0; k < arms.length; k++) {
      const arm = arms[k];
      const a = moved(bones, 12 * arm.bone, arm.a);
      const b = moved(bones, 12 * arm.bone, arm.b);
      const thing = bar(a, b, arm.ra, arm.rb, arm.own, arm.spared);
      moves(k, thing);
      if (meet(this, thing)) reach(thing);
    }
    for (let k = 0; k < holds.length; k++) {
      const { matrix: m, box: b, soft = 0 } = holds[k];
      if (!b) continue;
      const long = [0, 1, 2].map((c) => Math.hypot(m[c], m[4 + c], m[8 + c])); // a cushion that is carried can be flatter than it is
      if (long.some((l, c) => l * b[3 + c] > LONG)) continue;
      const turn = Array.from({ length: 9 }, (_, k) => m[4 * Math.floor(k / 3) + (k % 3)] / long[k % 3]);
      const thing = box(moved(m, 0, b), turn, [0, 1, 2].map((c) => (b[3 + c] * long[c]) / 2)); // prettier-ignore
      if (soft >= 0.5) thing.kind = SOFT;
      moves(`held ${k}`, thing);
      if (meet(this, thing)) reach(thing);
    }
    if (floor !== null && this.low[1] < floor) reach(new Thing(FLOOR, [floor], BELOW, [Infinity, floor, Infinity]));
    let close = 0;
    for (let k = 0; k < boxes.length && close < THINGS; k++) if (meet(this, boxes[k])) (close++, reach(boxes[k]));
    return found;
  }

  // the points that are near enough go into `found` -> how many
  close(found, { low, high }) {
    const { q, groups } = this;
    const [x0, y0, z0] = low.map((v) => v - CLOSE);
    const [x1, y1, z1] = high.map((v) => v + CLOSE);
    let count = 0;
    for (let g = 0; g < groups.length; g++) {
      if (!meet(groups[g], { low, high })) continue;
      const { all } = groups[g];
      for (let j = 0; j < all.length; j++) {
        const i = all[j];
        const x = q[3 * i];
        const y = q[3 * i + 1];
        const z = q[3 * i + 2];
        if (x > x0 && x < x1 && y > y0 && y < y1 && z > z0 && z < z1) found[count++] = i;
      }
    }
    return count;
  }

  // Flesh gives way in front of everything that is in it. -> has anything moved? lost: how much room each point lost
  press(things, again) {
    const { q, out, lost, now, way, rose } = this;
    if (again) lost.fill(0);
    this.left = 0;
    let any = false;
    for (let t = 0; t < things.length; t++) {
      const { thing, points, count } = things[t];
      const { own, kind } = thing;
      for (let j = 0; j < count; j++) {
        const i = points[j];
        const k = 3 * i;
        if (own !== null && own[i]) continue;
        const deep = inside(thing, i, q[k], q[k + 1], q[k + 2], out[k], out[k + 1], out[k + 2], way);
        if (deep <= 0) continue;
        if (kind === SOFT) {
          if (this.yields(i, deep)) any = this.some = true;
          continue;
        }
        now[i] |= 1 << t;
        if (again && rose[i] > 0 && this.sinks(thing, i)) continue;
        if (this.give(i, deep, way, kind === BOX)) any = this.some = true;
      }
    }
    return any;
  }

  // Point i is `deep` metres in something that is soft itself, and that presses it straight inwards by no more than LIGHT
  yields(i, deep) {
    const { w, q, out, room, lost, gives } = this;
    const k = 3 * i;
    const dented = Math.max(-w[k + 2], 0);
    const free = Math.sqrt(Math.max(gives[i] ** 2 - w[k] ** 2 - w[k + 1] ** 2, 0)) - dented; // as far as it can, see `give`
    const t = Math.min(LIGHT * (1 - Math.exp(-deep / YIELDS)) - dented, free);
    if (!(t > 1e-7)) return false;
    w[k + 2] -= t;
    for (let p = 0; p < 3; p++) q[k + p] -= t * out[k + p];
    lost[i] += t * room[k + 2];
    return true;
  }

  // What rose into a thing only goes back until it is out of it. Pushed aside like the rest it would be away from there in the next moment, rise once
  // more, and so on: it would tremble. -> false if that is not enough
  sinks(thing, i) {
    const { q, w, out, rose, room, lost, way } = this;
    const k = 3 * i;
    const goes = (t) =>
      inside(thing, i, q[k] - t * out[k], q[k + 1] - t * out[k + 1], q[k + 2] - t * out[k + 2], out[k], out[k + 1], out[k + 2], way);
    let [less, more] = [0, rose[i]];
    if (goes(more) > 0) return false;
    for (let r = 0; r < 6; r++) {
      const t = (less + more) / 2;
      if (goes(t) > 0) less = t;
      else more = t;
    }
    w[k + 2] -= more;
    for (let p = 0; p < 3; p++) q[k + p] -= more * out[k + p];
    rose[i] -= more;
    lost[i] += more * room[k + 2];
    return true;
  }

  // point i goes `deep` metres that way, or as far as it can. ends: does the thing let go of who is much too deep in it
  give(i, deep, way, ends) {
    const { w, q, axes, room, lost } = this;
    const k = 3 * i;
    const a = 9 * i;
    const x = axes[a] * way[0] + axes[a + 3] * way[1] + axes[a + 6] * way[2];
    const y = axes[a + 1] * way[0] + axes[a + 4] * way[1] + axes[a + 7] * way[2];
    const z = axes[a + 2] * way[0] + axes[a + 5] * way[1] + axes[a + 8] * way[2];
    // |w + t (x, y, z)| = most
    const most = this.gives[i];
    const on = w[k] * x + w[k + 1] * y + w[k + 2] * z;
    const has = w[k] ** 2 + w[k + 1] ** 2 + w[k + 2] ** 2;
    const can = Math.max(0, Math.sqrt(Math.max(on * on + most * most - has, 0)) - on);
    const part = ends ? grips(deep + Math.max(on, 0)) : 1; // from where it would be without a dent, or letting go would push it in again
    const t = part < 1 ? Math.max(0, Math.min(deep, can, most * part - on)) : Math.min(deep, can);
    if (this.d.soft[i] > 0.5) this.left = Math.max(this.left, part * (deep - t));
    if (t < 1e-7) return false;
    w[k] += t * x;
    w[k + 1] += t * y;
    w[k + 2] += t * z;
    for (let p = 0; p < 3; p++) q[k + p] += t * way[p];
    lost[i] -= t * (room[k] * x + room[k + 1] * y + room[k + 2] * z);
    return true;
  }

  // The room that was lost goes from point to point until it finds places where nothing presses, and there the skin rises
  aside(rounds) {
    const { n, w, q, out, now, lost, kept, free, seen, rises, rose, room, d, part } = this;
    const { near_at: at, near_of: of } = d;
    let { pool, next, list, then } = this;
    let rest = 0;
    let many = 0;
    seen.fill(0);
    rose.fill(0);
    kept.fill(0);
    for (let i = 0; i < n; i++) {
      free[i] = now[i] ? 0 : Math.max(rises[i] - w[3 * i + 2], 0) * room[3 * i + 2]; // room for more
      if (Math.abs(lost[i]) < CRUMB) continue;
      rest += pool[i] = lost[i];
      list[many++] = i;
    }
    for (let r = 0; r < rounds; r++) {
      let more = 0;
      for (let j = 0; j < many; j++) {
        const i = list[j];
        const much = pool[i] * part[i];
        pool[i] = 0;
        for (let k = at[3 * i], end = at[3 * i + 1]; k < end; k++) {
          const o = of[k];
          if (next[o] === 0) then[more++] = o;
          next[o] += much;
        }
      }
      many = 0;
      for (let j = 0; j < more; j++) {
        const i = then[j];
        const much = next[i];
        const keep = Math.min(KEEPS * much, free[i]);
        if (Math.abs(much) < CRUMB) {
          next[i] = 0;
          continue;
        }
        // how much of it comes by here decides how far this place takes part below: a yes or no would flicker at the edge
        seen[i] = Math.min(1, seen[i] + (Math.abs(much) - CRUMB) / ENOUGH);
        kept[i] += keep;
        free[i] -= keep;
        rest -= keep;
        next[i] = much - keep;
        list[many++] = i;
      }
      const old = pool;
      ((pool = next), (next = old));
    }
    for (let j = 0; j < many; j++) pool[list[j]] = 0;
    // what found no place on the way is shared by all that were on it, as far as they have room
    let has = 0;
    for (let i = 0; i < n; i++) has += seen[i] * free[i];
    const more = has > 0 ? Math.min(Math.max(rest / has, 0), 1) : 0;
    for (let i = 0, k = 0; i < n; i++, k += 3) {
      if (!seen[i] || !room[k + 2]) continue;
      const up = (kept[i] + more * seen[i] * free[i]) / room[k + 2];
      if (!up) continue;
      w[k + 2] += rose[i] = up;
      q[k] += up * out[k];
      q[k + 1] += up * out[k + 1];
      q[k + 2] += up * out[k + 2];
    }
  }
}

// All in one form, so that the loops over them stay fast. at: the numbers of its kind; low, high: the box round it that stands straight in the room.
// own: points that never touch it; spared: metres that it may be in the skin at each point
class Thing {
  constructor(kind, at, low, high, own = null, spared = null) {
    Object.assign(this, { kind, at: new Float64Array(at), low, high, own, spared });
  }
}

/** a round bar from a to b, as thick as ra at one end and rb at the other */
function bar(a, b, ra, rb, own, spared) {
  const way = b.map((v, p) => v - a[p]);
  const thick = Math.max(ra, rb);
  const low = a.map((v, p) => Math.min(v, b[p]) - thick);
  const high = a.map((v, p) => Math.max(v, b[p]) + thick);
  return new Thing(BAR, [...a, ...way, 1 / (way[0] ** 2 + way[1] ** 2 + way[2] ** 2), ra, rb - ra], low, high, own, spared);
}

/** middle, three rows of a turn from its own axes to the room, half of its size */
function box(at, turn, half) {
  const wide = [0, 1, 2].map((p) => [0, 1, 2].reduce((s, c) => s + Math.abs(turn[3 * p + c]) * half[c], 0));
  return new Thing(BOX, [...at, ...turn, ...half], at.map((v, p) => v - wide[p]), at.map((v, p) => v + wide[p])); // prettier-ignore
}

/** do two boxes that stand straight in the room have a place in common */
const meet = (a, b) =>
  a.low[0] < b.high[0] && a.high[0] > b.low[0] && a.low[1] < b.high[1] && a.high[1] > b.low[1] && a.low[2] < b.high[2] && a.high[2] > b.low[2];

/** the way in which some places lie longest, the one across, and the thinnest */
function axes(all, middle) {
  const C = [0, 1, 2].map((p) => [0, 1, 2].map((q) => all.reduce((s, x) => s + (x[p] - middle[p]) * (x[q] - middle[q]), 0)));
  const unit = (v) => v.map((q) => q / (Math.hypot(...v) || 1));
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const most = (from, but) => {
    let v = from;
    for (let k = 0; k < 60; k++) {
      v = C.map((row) => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);
      if (but) { const s = v[0] * but[0] + v[1] * but[1] + v[2] * but[2]; v = v.map((q, p) => q - s * but[p]); } // prettier-ignore
      v = unit(v);
    }
    return v;
  };
  const long = most([1, 0.1, 0.2]);
  const wide = most(unit(cross(long, [0.1, 1, 0.1])), long);
  return [long, wide, cross(long, wide)];
}

/** nine numbers that turn round an axis */
function turned([x, y, z], by) {
  const [c, s] = [Math.cos(by), Math.sin(by)];
  const r = 1 - c;
  return [c + x * x * r, x * y * r - z * s, x * z * r + y * s, y * x * r + z * s, c + y * y * r, y * z * r - x * s, z * x * r - y * s, z * y * r + x * s, c + z * z * r];
}

/** the axis and the angle from one way to another */
function swings(a, b) {
  const v = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const s = Math.hypot(...v);
  return [s > 1e-9 ? v.map((q) => q / s) : [0, 1, 0], Math.atan2(s, a[0] * b[0] + a[1] * b[1] + a[2] * b[2])];
}

const times = (a, b) => Array.from({ length: 9 }, (_, k) => [0, 1, 2].reduce((s, j) => s + a[3 * Math.floor(k / 3) + j] * b[3 * j + (k % 3)], 0));

/** a place, moved by three rows of four that begin at `from` */
const moved = (m, from, x) => [0, 4, 8].map((r) => m[from + r] * x[0] + m[from + r + 1] * x[1] + m[from + r + 2] * x[2] + m[from + r + 3]);

/** how deep the place x, y, z is in a thing, or nothing; way: the shortest one out of it that skin looking along u, v, w can take. i: its point */
function inside(thing, i, x, y, z, u, v, w, way) {
  const { kind, at, spared } = thing;
  if (kind === BAR) {
    const deep = inBar(at, x, y, z, u, v, w, way);
    return spared === null || deep === 0 ? deep : deep - spared[i];
  }
  if (kind === BOX) return inBox(at, x, y, z, u, v, w, way);
  if (kind === SOFT) {
    ((way[0] = -u), (way[1] = -v), (way[2] = -w)); // it gives way itself, so there is no side to leave it by: it presses inwards everywhere
    return within(at, x, y, z);
  }
  ((way[0] = 0), (way[1] = 1), (way[2] = 0));
  return at[0] - y;
}

/** how far outside of a thing a place is; below 0: inside */
function beside({ kind, at }, x, y, z) {
  if (kind === FLOOR) return y - at[0];
  if (kind !== BAR) return -within(at, x, y, z);
  const t = Math.min(Math.max(((x - at[0]) * at[3] + (y - at[1]) * at[4] + (z - at[2]) * at[5]) * at[6], 0), 1);
  return Math.hypot(x - at[0] - t * at[3], y - at[1] - t * at[4], z - at[2] - t * at[5]) - at[7] - t * at[8];
}

/** how much of its force a box still has on what is so deep in it */
const grips = (deep) => (deep <= DEEP ? 1 : deep >= LOST ? 0 : (LOST - deep) / (LOST - DEEP));

/** out of a bar and inwards at once, so that it does not come out at the far side when the middle of the bar is below the skin already */
function inBar(at, x, y, z, u, v, w, way) {
  const wx = at[3];
  const wy = at[4];
  const wz = at[5];
  x -= at[0];
  y -= at[1];
  z -= at[2];
  const t = Math.min(Math.max((x * wx + y * wy + z * wz) * at[6], 0), 1);
  x -= t * wx;
  y -= t * wy;
  z -= t * wz;
  const r = at[7] + t * at[8];
  const far = x * x + y * y + z * z;
  if (far >= r * r) return 0;
  const l = 1 / Math.sqrt(far + 1e-12);
  const more = 1 + Math.max(0, (x * u + y * v + z * w) * l);
  const vx = x * l - more * u;
  const vy = y * l - more * v;
  const vz = z * l - more * w;
  const g = 1 / Math.sqrt(vx * vx + vy * vy + vz * vz + 1e-12);
  way[0] = vx * g;
  way[1] = vy * g;
  way[2] = vz * g;
  const s = (x * vx + y * vy + z * vz) * g;
  // What only just touches the side of a bar would have to go through half of it at once: it goes there little by little, the deeper it is in
  return Math.min(Math.sqrt(s * s + r * r - far) - s, STEEP * (r - far * l));
}

/** out of the side of a box that the skin looks at, if it is not much farther than the nearest one */
function inBox(at, x, y, z, u, v, w, way) {
  x -= at[0];
  y -= at[1];
  z -= at[2];
  const a = at[3] * x + at[6] * y + at[9] * z;
  if (a >= at[12] || a <= -at[12]) return 0;
  const b = at[4] * x + at[7] * y + at[10] * z;
  if (b >= at[13] || b <= -at[13]) return 0;
  const c = at[5] * x + at[8] * y + at[11] * z;
  if (c >= at[14] || c <= -at[14]) return 0;
  const side = leaves(at, x + at[0], y + at[1], z + at[2], u, v, w, way);
  const deep = at[11 + Math.abs(side)] - (side < 0 ? -1 : 1) * (side * side === 1 ? a : side * side === 4 ? b : c);
  return deep >= LOST ? 0 : deep * way[3];
}

/** how far a place in a box is from the nearest side; below 0: outside */
function within(at, x, y, z) {
  let deep = Infinity;
  for (let k = 0; k < 3; k++)
    deep = Math.min(deep, at[12 + k] - Math.abs(at[3 + k] * (x - at[0]) + at[6 + k] * (y - at[1]) + at[9 + k] * (z - at[2])));
  return deep;
}

/** the side by which skin at x, y, z that looks along u, v, w leaves a box: 1 to 3, negative for the one across; way: the way out there, and how far that
 * side counts, 0 to 1: skin does not leave a box by the side that it looks out of, as there it is not what touches */
function leaves(at, x, y, z, u, v, w, way) {
  x -= at[0];
  y -= at[1];
  z -= at[2];
  let best = Infinity;
  let side = 0;
  for (let k = 0; k < 3; k++) {
    const looks = at[3 + k] * u + at[6 + k] * v + at[9 + k] * w;
    const e = at[3 + k] * x + at[6 + k] * y + at[9 + k] * z;
    for (let s = -1; s < 2; s += 2) {
      if (s * looks >= OUT) continue;
      const counts = Math.min(1, (OUT - s * looks) / (OUT - ASIDE));
      const cost = (at[12 + k] - s * e) / ((0.3 + Math.max(0, -s * looks)) * counts);
      if (cost < best) ((best = cost), (side = s * (k + 1)), (way[3] = counts));
    }
  }
  const k = Math.abs(side) - 1;
  const s = side < 0 ? -1 : 1;
  way[0] = s * at[3 + k];
  way[1] = s * at[6 + k];
  way[2] = s * at[9 + k];
  return side;
}
