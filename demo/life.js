// Breath, heart, colour and sweat from one number, how hard the body works: a short form of neuralbody/breath.py and neuralbody/blood.py for this demo.
// Without the debt of oxygen, the temperatures and the drying of sweat; what stays is how fast and how deep somebody breathes, and where they flush and sweat.
const MIDDLE = 'head brow face cheeks nose ears chin neck upper_chest chest belly back seat',
  SIDES = 'armpit upper_arm elbow forearm hand palm knuckles thigh knee shin foot sole';
// for every zone: how much of a flush it shows, what of it is always there, sweat at work against the mean of the body; from the table in blood.py
const TABLE = {
  head: [0.42, 0, 2.17], brow: [0.52, 0, 2.95], face: [0.52, 0, 2.16], cheeks: [1.09, 0.2, 2.23], nose: [0.88, 0.16, 2.24], ears: [0.91, 0.16, 2.16], chin: [0.7, 0, 2.61],
  neck: [0.61, 0, 2.23], upper_chest: [0.56, 0, 1.27], chest: [0.42, 0, 1.22], belly: [0.42, 0, 0.94], back: [0.42, 0, 1.49], seat: [0.42, 0, 0.45], armpit: [0.42, 0, 0.82],
  upper_arm: [0.42, 0, 0.51], elbow: [0.42, 0.12, 0.71], forearm: [0.42, 0, 0.8], hand: [0.42, 0, 1.68], palm: [0.42, 0, 1.25], knuckles: [0.42, 0.17, 1.63], thigh: [0.42, 0, 0.62],
  knee: [0.52, 0.13, 0.67], shin: [0.42, 0, 0.79], foot: [0.42, 0, 0.85], sole: [0.42, 0, 0.36],
}; // prettier-ignore
const ZONES = [...MIDDLE.split(' '), ...SIDES.split(' '), ...SIDES.split(' ')].map((z) => TABLE[z]);
const ramp = (x, a, b) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

export class Life {
  /** quick: so many times faster than in life, where sweat takes minutes to show */
  constructor({ quick = 6 } = {}) {
    Object.assign(this, { quick, effort: 0, beat: 65, flush: 0, film: 0, phase: 0, uneven: 1, time: 0, litres: 0, rate: 14, depth: 0.5 });
  }

  /** work: 0 to 1 of the most somebody can keep up for minutes; dt: seconds */
  step(work, dt) {
    const fast = dt * this.quick,
      goes = (tau) => 1 - Math.exp(-fast / tau);
    this.time += dt;
    this.effort += (work - this.effort) * goes(35);
    this.beat += (65 + 118 * work - this.beat) * goes(work > (this.beat - 65) / 118 ? 22 : 55);
    this.flush += (work ** 1.3 - this.flush) * goes(work > this.flush ? 25 : 70);
    this.film += (ramp(this.effort, 0.15, 0.9) - this.film) * goes(this.effort > this.film ? 90 : 160);
    // litres of air a minute, 25 for one of oxygen; deeper and faster from the start, and once a breath takes half of what fits, only faster
    const oxygen = 0.21 + this.effort * 2.3,
      air = 1.3 + 26 * oxygen * (1 + 0.55 * Math.max(0, this.effort - 0.55) / 0.45);
    let depth = 0.5 * (air / (1.3 + 26 * 0.21)) ** 0.65;
    depth /= (1 + (depth / 2.2) ** 8) ** (1 / 8);
    const k = 1 - Math.exp(-dt / 1.5);
    this.rate += (Math.min(60, Math.max(8, air / depth)) - this.rate) * k;
    this.depth += (depth - this.depth) * k;
    this.phase += ((dt * this.rate) / 60) * this.uneven;
    if (this.phase >= 1) ((this.phase -= 1), (this.uneven = 1 + 0.1 * (Math.random() - 0.5))); // no breath like the last
    const into = 0.4 + 0.08 * this.effort,
      p = this.phase,
      s = p < into ? ramp(p, 0, into) : 1 - ramp(p, into, 1 - 0.1 * (1 - this.effort)) ** (1 - 0.2 * this.effort);
    this.litres = this.depth * s * Math.min(1, this.time);
    return this;
  }

  /** for flesh.moment: a number for every zone of the body */
  get values() {
    return {
      blood: ZONES.map(([shows, always]) => Math.min(1, always + shows * (0.45 * this.flush + 0.4 * this.film))),
      sweat: ZONES.map(([, , wet]) => 1 - Math.exp(-0.9 * wet * this.film)),
    };
  }
}
