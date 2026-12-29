// The muscles do the work here. ../js/muscles.js knows where all 132 lie, how each one turns which joint, how strong it is and how the work is shared
// with the least effort; there it reads that from a movement. Here it goes the other way: nerves excite the muscles, and what those pull moves the body.
//
//   const force = new Force(d, model);
//   force.command(torque);      // what the brain wants from every joint (Nm, for each way of moving): -> how much each muscle is excited
//   force.step(dt, out);        // the muscles follow, slowly; out: what they really give
//
// A muscle never gives more than it has: strength from its cross-section, less when it is far from its best length, less the faster it gets shorter, more
// when it is stretched (Hill 1938, with the numbers of Zajac 1989 and Thelen 2003). It takes 15 ms to tense and 50 ms to let go.
import { Muscles } from '../js/muscles.js';

const RISE = 0.015,
  FALL = 0.05, // seconds
  FASTEST = 10, // lengths of its fibres in a second: faster no muscle gets shorter
  CURVE = 0.25,
  STRETCHED = 1.4, // times its strength at rest that it holds at most while it is pulled out
  LEAST = 0.01,
  CAN = 0.75; // so much of it at once: a muscle that turns two joints cannot serve both in full

// Behind a bent hip the straight lines of muscles.js run through the joint, so that nobody could rise from a squat. People are strongest there: hip extension
// gets weaker the straighter the hip is ("Joint moment-angle properties of the hip abductors and hip extensors"). The levers, in metres, are our estimate
const BEHIND = { 'gluteus maximus upper': 0.03, 'gluteus maximus lower': 0.04, 'biceps femoris long': 0.055, semitendinosus: 0.055, semimembranosus: 0.055, 'adductor magnus': 0.05 },
  LONG = 0.6; // and so much of its strength at that length

/** speed as part of the fastest, below 0 while it gets shorter -> how much of its strength is left */
export const atSpeed = (v) => (v <= -1 ? 0 : v < 0 ? (1 + v) / (1 - v / CURVE) : (1 + (STRETCHED * v * (1 + 1 / CURVE)) / (STRETCHED - 1)) / (1 + (v * (1 + 1 / CURVE)) / (STRETCHED - 1)));

export class Force extends Muscles {
  constructor(d, model) {
    // its own copy of what changes; joints turn about the middle of the bones here, as they do for physics
    super({ ...d, strong: Float64Array.from(d.strong), part_aside: new Float32Array(d.part_aside.length) });
    this.model = model;
    this.full = Float64Array.from(d.strong);
    this.excited = new Float64Array(this.n).fill(LEAST);
    this.was = null;
    this.speed = new Float64Array(this.n);
    this.force = new Float64Array(this.n);
    this.made = new Float64Array(this.w);
    this.before = new Float64Array(this.n);
    this.fresh = true;
    this.power = 0; // watts that all muscles give
    this.tired = 1; // 1: as strong as in the table
    this.active.fill(LEAST);
    // which lever of which muscle that is: the one about the way that bends the hip
    this.behind = [];
    this.keeps = new Float64Array(this.n);
    d.about.muscles.forEach((m, i) => {
      const least = BEHIND[(m.name ?? m).replace(/_[lr]$/, '')];
      if (least) (this.behind.push({ i, least }), (this.keeps[i] = LONG));
    });
  }

  /** after somebody was put somewhere else */
  reset() {
    this.clear();
    this.fresh = true;
    this.active.fill(LEAST);
    this.excited.fill(LEAST);
  }

  look(dt) {
    const { model: m, d, n } = this;
    (this.R.set(m.R), this.at.set(m.at));
    this.ways();
    this.levers();
    for (let i = 0; i < n; i++) {
      const v = this.fresh ? 0 : (this.line[i] - this.before[i]) / dt / (FASTEST * d.fibre[i]);
      this.speed[i] += 0.5 * (Math.max(-1, Math.min(1, v)) - this.speed[i]);
      this.before[i] = this.line[i];
      this.good[i] = this.atLength(i);
    }
    for (const { i, least } of this.behind)
      for (let k = this.from[i]; k < this.from[i + 1]; k++) {
        const r = this.rows[k];
        if (d.way_axis[3 * r] < 0.9 || !this.hip(d.way_joint[r] + 1)) continue;
        if (this.lever[k] < least) this.lever[k] = least;
      }
    this.fresh = false;
  }

  atLength(m) {
    return Math.max(super.atLength(m), this.keeps?.[m] || 0);
  }

  hip(part) {
    return this.model.body.parts[part].name.startsWith('thigh');
  }

  /** torque: for each way of moving of the model. ahead: seconds until it is asked again. stiff: 0..1, how much muscles across hold against each other */
  command(torque, ahead, stiff = 0) {
    const { model: m, d, n } = this;
    this.torque.fill(0);
    for (const { part, v, many } of m.order) for (let j = v; j < v + many; j++) for (let i = 0; i < 3; i++) this.torque[3 * part + i] += m.axis[3 * j + i] * torque[j];
    this.needs();
    // a brain knows how fast it moves and what is left of the strength at that speed
    for (let i = 0; i < n; i++) d.strong[i] = this.full[i] * this.tired * Math.max(0.25, atSpeed(this.speed[i]));
    this.share(null, null);
    // to have it in time it calls louder than it has to, and falls silent earlier
    const [up, down] = [RISE, FALL].map((t) => 1 - Math.exp(-ahead / t));
    for (let i = 0; i < n; i++) {
      const goal = Math.max(this.wants[i], stiff),
        more = goal - this.active[i];
      this.excited[i] = Math.max(LEAST, Math.min(1, this.active[i] + more / (more > 0 ? up : down)));
    }
  }

  /** what all muscles together can do in each way of turning at present, for the brain: see `answer` of solver.js */
  limits() {
    const { d, w, n, model: m, axis, rows, from, lever, good, full, speed } = this,
      all = (this.all ??= Array.from({ length: w }, (_, i) => {
        const r = m.row[d.way_joint[i] + 1];
        return { of: Array.from({ length: r.many }, (_, j) => r.v + j), by: new Float64Array(r.many), low: 0, high: 0 };
      }));
    all.forEach((l, i) => {
      (l.low = -2), (l.high = 2);
      l.of.forEach((j, k) => (l.by[k] = axis[3 * i] * m.axis[3 * j] + axis[3 * i + 1] * m.axis[3 * j + 1] + axis[3 * i + 2] * m.axis[3 * j + 2]));
    });
    for (let i = 0; i < n; i++)
      for (let k = from[i]; k < from[i + 1]; k++) {
        const t = CAN * lever[k] * full[i] * this.tired * good[i] * Math.max(0.25, atSpeed(speed[i]));
        if (t > 0) all[rows[k]].high += t;
        else all[rows[k]].low += t;
      }
    return all;
  }

  // how much every way of turning needs, once the torque is known; `levers` has done the rest
  needs() {
    const { d, w, axis, need, torque } = this;
    for (let i = 0; i < w; i++) {
      const j = 3 * (d.way_joint[i] + 1);
      need[i] = axis[3 * i] * torque[j] + axis[3 * i + 1] * torque[j + 1] + axis[3 * i + 2] * torque[j + 2];
    }
  }

  step(dt, out) {
    const { model: m, n, d, active, excited, good, speed, force, full, lever, rows, from, made, axis } = this;
    this.look(dt);
    const [up, down] = [RISE, FALL].map((t) => 1 - Math.exp(-dt / t));
    made.fill(0);
    this.power = 0;
    for (let i = 0; i < n; i++) {
      active[i] += (excited[i] > active[i] ? up : down) * (excited[i] - active[i]);
      force[i] = full[i] * this.tired * active[i] * good[i] * atSpeed(speed[i]);
      this.power -= force[i] * speed[i] * FASTEST * d.fibre[i];
      for (let k = from[i]; k < from[i + 1]; k++) made[rows[k]] += lever[k] * force[i];
    }
    const t = (this.sum ??= new Float64Array(3 * this.p));
    t.fill(0);
    for (let i = 0; i < this.w; i++) for (let q = 0; q < 3; q++) t[3 * (d.way_joint[i] + 1) + q] += axis[3 * i + q] * made[i];
    for (const { part, v, many } of m.order) for (let j = v; j < v + many; j++) out[j] = m.axis[3 * j] * t[3 * part] + m.axis[3 * j + 1] * t[3 * part + 1] + m.axis[3 * j + 2] * t[3 * part + 2];
  }
}
