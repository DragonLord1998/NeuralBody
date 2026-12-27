// What a device has time for. When moments take too long, first the muscles are left out, and if that is not enough, the network of the soft tissue.
// When there is time again, both come back, the network first. It is slow to decide, and slower each time it was wrong: nobody should see it go to
// and fro. Skin and tissue blend whatever changes over a second or two.

const SLOW = 18; // milliseconds for a moment, of the 33 there are: more is too much
const EASY = 13; // it comes back if a moment would take less than this with it
const SPELL = 30; // moments, about a second; what counts is the middle one, so that single slow ones do not matter
const LOADS = 4; // spells at the start that do not count: a page that is still loading makes everything slow
const LATE = 4; // so many slow spells in a row, and something is left out
const SETTLES = 2; // spells after a change that do not count
const WAITS = 10; // so many easy spells in a row, and it comes back; twice as many each time it had to go again soon after
const LONGEST = 320;
const SOON = 60; // spells
const WORTH = { muscles: 1.35, network: 2 }; // how many times longer a moment takes with it: measured with js/skin.js, and much the same everywhere

export class Pace {
  /** can: what may be left out, the first one first: ['muscles', 'network'] */
  constructor(can) {
    this.waits = WAITS;
    this.costs = [];
    this.rests = LOADS;
    this.begin(can);
  }

  /** the page wants something else. again: try all of it, also what there was no time for */
  begin(can, again = true) {
    const gone = again ? [] : this.can.slice(0, this.out);
    this.can = can;
    this.out = gone.filter((k) => can.includes(k)).length; // so many of them are left out
    this.late = this.easy = 0;
    this.since = Infinity; // spells since something came back
  }

  /** has the device time for it? */
  has(what) {
    const k = this.can.indexOf(what);
    return k < 0 || k >= this.out;
  }

  /** a moment took so many milliseconds -> true if something goes or comes back now */
  took(ms) {
    if (this.costs.push(ms) < SPELL) return false;
    const middle = this.costs.sort((a, b) => a - b)[SPELL >> 1];
    this.costs = [];
    this.since++;
    if (this.rests > 0) return (this.rests--, false);
    this.late = middle > SLOW ? this.late + 1 : 0;
    this.easy = this.out && middle * WORTH[this.can[this.out - 1]] < EASY ? this.easy + 1 : 0;
    if (this.late >= LATE && this.out < this.can.length) {
      if (this.since < SOON) this.waits = Math.min(2 * this.waits, LONGEST);
      return this.go(1);
    }
    if (this.since === 2 * SOON) this.waits = WAITS; // it went well for long
    return this.easy >= this.waits && this.go(-1);
  }

  go(way) {
    this.out += way;
    this.late = this.easy = 0;
    this.rests = SETTLES;
    this.since = way < 0 ? 0 : Infinity;
    return true;
  }
}
