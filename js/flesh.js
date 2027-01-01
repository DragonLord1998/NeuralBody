// Flesh that hangs, swings and breathes, for any page that draws a character. It is worked out in a worker of its own, moment by moment; between
// two moments the skin is blended here, so that a page may draw as often as it likes.
//
//   const flesh = await createFlesh({ character: 'alex.flesh', points, normals, faces });
//   flesh.moment({ time, bones, air });       // some thirty times a second, whenever the bones are known
//   const skin = flesh.at(time);              // for each picture: { offset, normals, values }, or null as long as there is nothing yet
//   flesh.softness = 1.5; flesh.muscles = false;
//
// character   the file of `python -m neuralbody prepare`: an address, or its bytes
// points, normals, faces   the mesh as it is drawn, in metres, in the order of the .glb the file was made from
// names       names of the bones in the order in which the page has them; left out: the order of the file (flesh.names)
// bears       how hard a movement may pull at the flesh at most, in g; only for bones that jump from one moment to the next (see tissue.py)
// carried     how much of the flesh is carried by what somebody wears: 1, a suit or sports underwear, which holds it back the more the farther it swings;
//             0, nothing. Small movements look the same with both
// springs     true: without the network, for half the time; a slow device comes to that by itself, and back when there is time again (pace.js)
// time        seconds; a moment that lies before the last one begins anew
// bones       bones x 12, rows of 3 x 4: from the file into the room, without the offset
// air         litres in the lungs on top of a quiet breath out, 0 to about 3; not the cubic metres of `air` in breath.py
// values      in a moment: { blood, sweat, wet, cold }, a number for each zone as `values` of neuralbody/blood.py has them, or one number for all.
//             In a skin: those of the four that have changed since the last picture, with a number for every point, as NeuralShaders takes it; or null.
//             With water there are two more. runs: 0..1 for every point, how much of it runs over the skin there, 1 from 100 g a second for each metre
//             of width. drips: [{ at, much }], the numbers of the points where it falls off and how many g a second, the most first, at most 20. When
//             it is over, both come once more, all 0 and []; so they do at the start, before any water
//             And the grooves of muscles that pull, for what draws the skin: relief, once, with the first pull: { size, data, mirrored }, see README.md;
//             tense, for every picture as long as somebody pulls: how much of it shows at every point, 0 to 1.5. null, once, when nobody does any more
// water       what is there now, whenever it changes: { streams: [{ from: [x, y, z], to: [x, y, z], radius: [begin, end], flow, warmth }], still:
//             [{ outline: [[x, z], ...], floor, height, warmth }], rubs: [{ at: [x, y, z], reach, dry }] }. In the axes of the bones, metres, litres a
//             minute, degrees C. A shower or a tap, a bath, a towel; see water.js. Empty lists when it is turned off: the skin stays wet and dries
// effort      { role: 0..1 }, how hard an engine says the joints work; muscles then tighten also where the movement does not show it
// active      how tense every muscle is, 0..1, 132 numbers in the order of the file, where the page knows it, as push/ does: then nothing is guessed
// rests       names of the parts of the body that lie on something, as in dynamics.py; left out, it is found out
// helps       { muscle: 0..1 }, muscles that help to breathe, as `helpers()` of breath.py gives them
// muscles     false: none show; true: as in life; a number up to 2: so many times as far, for a slider. How firm the flesh is stays as in life.
//             flesh.muscles = ... changes it later. A device that is too slow leaves them out by itself, for as long as it is
// offset      metres, three for each point, to be added to the points of the file before the bones move them
// holds       in a moment: what is carried, [{ matrix, box, soft }], as `home.inHands` of NeuralHome gives it: 12 numbers, three rows from its own frame
//             to the room, and in that frame x, y, z of its middle, width, height and depth. Flesh gives way where it leans against the body. soft: 1 for a
//             cushion, a pillow, a towel or clothes, which press only lightly, as they give way themselves; 0 or nothing for what is hard
// furnish     flesh.furnish(rows, { floor: 0 }): what stands in the room, once and whenever it changes: rows of x, y, z of the middle, width, height,
//             depth, turn, as `home.surfaces` of NeuralHome gives them, and how high the floor is. Flesh is pressed flat where somebody sits, lies or
//             leans on it, and takes as much room as before; see contact.js. Until it is called, nothing in the room is felt
// arms        in a moment: true when the own arms are felt, too, from the shoulder to the fingertips. Leave it out while somebody else moves them, as a
//             visitor who leads the character by the hand: flesh gives way to the own body and to things, never to whoever looks on
// wears       flesh.wears(pressure): how hard clothes press on every point of the character, N/m2, as `wardrobe.presses()` of NeuralCloth gives it, some
//             times a second; null: they are off. flesh.felt says where that moves the flesh, for `wardrobe.gives`. Flesh that a network moves is pressed flat by what is tight, and hangs free under what is loose
// press       flesh.press({ at, size, kpa }): something presses there from now on, until it is called with kpa: 0. The skin pales, and stays
//             where it is: a finger on the picture moves no flesh. at: number of a point
//
// Draw a little more than one moment behind the newest one, so that the skin is there in time.

import { fast } from './fast.js';

const SOFTLY = 1.2; // seconds in which it comes, as somebody is in the picture already
const FULL = 10; // litres: more fits into no lungs
const FAINT = 0.01; // litres: breaths that all stay below were meant in cubic metres
const NOTHING = 0.0002; // litres: less is no breath at all, as when a page lets nobody breathe. A quiet one is 0.5 litres, or 0.0005 cubic metres
const BREATHS = 3; // so many are looked at
const HELD = ['offset', 'normals'];
const WORKER = './flesh_worker.js';
const AGAIN = [0.5, 1.5, 4]; // seconds after which a worker whose files did not come is tried once more; as for the file itself in tissue.js
const MOMENTS = 4; // that may wait for the worker; when it is too slow, the oldest one is left out

/** -> Flesh, as soon as it is ready. Throws if there is no such file, or if it is for another character */
export async function createFlesh({ character, points, normals, faces, names = null, softness = 1, bears = 0, carried = 1, springs = false, muscles = true }) {
  const from = typeof character === 'string' || character instanceof URL ? new URL(character, globalThis.document?.baseURI).href : character;
  const mesh = { points: Float32Array.from(points), normals: Float32Array.from(normals), faces: Uint32Array.from(faces) };
  const flesh = new Flesh(mesh.normals, softness, springs, muscles);
  try {
    await flesh.begin({ t: 'start', from, mesh, names, softness, bears, carried, springs, muscles });
  } catch (e) {
    flesh.end();
    throw e;
  }
  return flesh;
}

/** is there surely no such file? No answer, or a server that is busy, says nothing about that */
const gone = (file) => fetch(new URL(file, import.meta.url), { method: 'HEAD' }).then(({ status }) => status >= 400 && status < 500 && status !== 429, () => false); // prettier-ignore

// plain lists, as a page may use its own again before the worker has them
const carried = (holds) =>
  holds?.flatMap(({ matrix, box, soft = 0 }) => (box ? [{ matrix: Array.from(matrix), box: Array.from(box), soft }] : [])) ?? null; // of what has no box nobody knows how large it is

// A page may only start workers of its own address. One that comes from elsewhere is brought in by a line that belongs to the page.
function beside(file) {
  const url = new URL(file, import.meta.url);
  if (url.origin === globalThis.location?.origin) return new Worker(url, { type: 'module' });
  const line = URL.createObjectURL(new Blob([`import ${JSON.stringify(url.href)};`], { type: 'text/javascript' }));
  return new Worker(line, { type: 'module' });
}

class Flesh {
  #worker = beside(WORKER);
  #ended = false;
  #waiting = [];
  #skins = [];
  #spare = [];
  #busy = false;
  #held;
  #run = 0; // counts how often the world began anew
  #last = -Infinity;
  #begun = null; // time of the world at which the first skin was there
  #shown = null;
  #tense = null;
  #air = { many: 0, out: true }; // breaths so far, and whether the last one is out again
  #values = null; // how the skin looks, if that is newer than the last picture
  #home;
  #quick; // two skins and what is between them, in the memory of the loops that mix them; null if the browser cannot do that
  #many;
  #softness;
  #muscles;

  constructor(normals, softness, springs, muscles) {
    this.#home = normals;
    const room = Object.fromEntries(['offset', 'normals', 'offset0', 'normals0', 'offset1', 'normals1'].map((k) => [k, normals]));
    this.#quick = fast({ ...room, two: new Float32Array(4) });
    this.#held = [null, null];
    this.#softness = softness;
    this.names = null; // of the bones, as the file has them
    this.#muscles = muscles;
    this.felt = null; // for every point, 0 to 1, how much of what clothes press with moves the flesh there; null: nowhere
    this.springs = springs; // true: without the network, asked for or because the device is too slow for it
    this.ms = 0; // what the last moment took in the worker
  }

  begin(start, tried = 0) {
    return new Promise((good, bad) => {
      this.#worker.onerror = async (e) => {
        e.preventDefault?.();
        const text = e.message || 'the worker for the flesh could not be loaded';
        // a mistake has words; without them it, or a file it imports, did not come
        if (e.message || tried === AGAIN.length || (await gone(WORKER))) return bad(new Error(text));
        await new Promise((go) => setTimeout(go, 1000 * AGAIN[tried]));
        if (this.#ended) return bad(new Error(text));
        this.#worker.terminate();
        this.#worker = beside(WORKER);
        this.begin(start, tried + 1).then(good, bad);
      };
      this.#worker.onmessage = ({ data: m }) => {
        if (m.t === 'here')
          this.#worker.postMessage(start); // said earlier, it could be lost
        else if (m.t === 'none') bad(new Error(m.text));
        else if (m.t === 'ready')
          ((this.names = m.names), (this.relief = m.relief ?? null), (this.#many = 12 * (start.names ?? m.names).length), good());
        else this.#hear(m);
      };
    });
  }

  #hear(m) {
    this.#busy = false;
    this.ms = m.ms;
    this.springs = m.springs;
    if (m.felt !== undefined) this.felt = m.felt;
    this.#muscles = m.muscles;
    if (m.values) this.#values = { ...this.#values, ...m.values };
    if (m.run === this.#run) this.#skins.push(m);
    else this.#spare.push(m);
    if (this.#skins.length > MOMENTS) this.#spare.push(this.#skins.shift());
    this.#next();
  }

  #next() {
    if (this.#busy || !this.#waiting.length) return;
    const { offset, normals } = this.#spare.pop() ?? {};
    const m = this.#waiting.shift();
    this.#busy = true;
    this.#worker.postMessage({ t: 'moment', ...m, offset, normals }, [m.bones.buffer, ...(offset ? [offset.buffer, normals.buffer] : [])]);
  }

  /** true when the worker has worked out all it was told */
  get idle() {
    return !this.#busy && !this.#waiting.length;
  }

  /** 1 as this body is, 2 twice as soft, 0.5 half */
  get softness() {
    return this.#softness;
  }

  set softness(softness) {
    this.#softness = softness;
    this.#worker.postMessage({ t: 'soften', softness });
  }

  /** true or a number: how far muscles show; false: not at all. It is false by itself while a device is too slow, and always if the file has none */
  get muscles() {
    return this.#muscles;
  }

  set muscles(muscles) {
    this.#muscles = muscles;
    this.#worker.postMessage({ t: 'flex', muscles });
  }

  press({ at, size, kpa }) {
    this.#worker.postMessage({ t: 'press', at, size, kpa });
  }

  wears(pressure) {
    this.#worker.postMessage({ t: 'wear', pressure: pressure && Float32Array.from(pressure) });
  }

  furnish(rows, { floor = null } = {}) {
    this.#worker.postMessage({ t: 'furnish', rows: Array.from(rows, (row) => Array.from(row)), floor });
  }

  moment({ time, bones, air = 0, values = null, water = null, effort = null, rests = null, helps = null, active = null, arms = false, holds = null }) {
    if (bones.length !== this.#many) throw new Error(`${this.#many} numbers, 12 for each bone, not ${bones.length}`);
    if (!(Math.abs(air) <= FULL)) throw new Error(`no lungs hold ${air} litres: air is what is in them on top of a quiet breath out, in litres`);
    if (time < this.#last) {
      this.#run++;
      this.#spare.push(...this.#skins);
      this.#skins = [];
      if (this.#shown) this.#begun = -Infinity; // it is there already and need not come a second time
    }
    this.#last = time;
    this.#litres(air);
    this.#waiting.push({
      run: this.#run,
      time,
      bones: Float32Array.from(bones),
      air,
      values,
      water,
      effort,
      rests,
      helps,
      active: active && Float32Array.from(active),
      arms,
      holds: carried(holds),
    });
    while (this.#waiting.length > MOMENTS || this.#waiting[0].run !== this.#run) this.#skip();
    this.#next();
  }

  // leave the oldest moment out, but not what it said about colour and water: a shower that is turned off would go on for ever
  #skip() {
    const { values, water } = this.#waiting.shift();
    const next = this.#waiting[0];
    if (values) next.values = { ...values, ...next.values };
    next.water ??= water;
  }

  // Cubic metres instead of litres would look as if nobody breathed, and no one would find out why
  #litres(air) {
    const a = this.#air;
    if (a.many === BREATHS) return; // it is right, or it has been said
    if (air > FAINT) a.many = BREATHS;
    else if (air < NOTHING / 2) a.out = true;
    else if (air > NOTHING && a.out) {
      a.out = false;
      if (++a.many < BREATHS) return;
      console.warn(
        `${BREATHS} breaths of less than ${FAINT} litres. air is in litres, as Life.tell() and Breath.litres give it, not in cubic metres`,
      );
    }
  }

  /** the skin at this time: the same arrays each time, to be used at once; `values` only when they are new */
  at(time) {
    const skins = this.#skins;
    const home = this.#home;
    while (skins.length > 2 && skins[1].time <= time) this.#spare.push(skins.shift());
    if (!skins.length) {
      if (this.#shown) this.#shown.values = null;
      return this.#shown; // nothing yet, or just begun anew: then it stays as it was for a moment
    }
    const [a, b = a] = skins;
    this.#begun ??= time;
    const come = Math.min(1, (time - this.#begun) / SOFTLY);
    const much = come * come * (3 - 2 * come);
    const u = b.time > a.time ? Math.max(0, Math.min(1, (time - a.time) / (b.time - a.time))) : 1;
    const p = (1 - u) * much;
    const q = u * much;
    const { offset, normals } = (this.#shown ??= this.#empty());
    if (much < 1 || !this.#quick)
      for (let i = 0; i < home.length; i++) {
        offset[i] = p * a.offset[i] + q * b.offset[i];
        normals[i] = (1 - much) * home[i] + p * a.normals[i] + q * b.normals[i];
      }
    else this.#mix(a, b, p, q);
    this.#shown.values = this.#values;
    this.#values = null;
    if (a.tense || b.tense || this.#tense?.shown) this.#shown.values = { ...this.#shown.values, ...this.#tensed(a.tense, b.tense, p, q) };
    return this.#shown;
  }

  #empty() {
    const { offset, normals } = this.#quick?.arrays ?? { offset: new Float32Array(this.#home.length), normals: new Float32Array(this.#home.length) };
    return { offset, normals, values: null };
  }

  // How much of the relief of the muscles shows at every point, for what draws the skin: for every picture as long as somebody pulls, then `null` once.
  // The relief itself comes along the first time
  #tensed(a, b, p, q) {
    const { at, ...relief } = this.relief;
    const first = !this.#tense;
    const known = (this.#tense ??= { much: new Float32Array(this.#home.length / 3), shown: false });
    known.shown = Boolean(a || b);
    if (known.shown) for (let k = 0; k < at.length; k++) known.much[at[k]] = (a ? p * a[k] : 0) + (b ? q * b[k] : 0);
    const tense = known.shown ? known.much : null;
    return first ? { relief, tense } : { tense };
  }

  // the same quickly, once the skin is there in full. A skin is brought into the memory of the loop once, and is the later and then the earlier of two
  #mix(a, b, p, q) {
    const { arrays, mix } = this.#quick;
    const held = this.#held;
    const place = (skin, other) => {
      let k = held.indexOf(skin);
      if (k < 0) {
        k = held[0] === other ? 1 : 0;
        held[k] = skin;
        for (const what of HELD) arrays[what + k].set(skin[what]);
      }
      return k;
    };
    const i = place(a, b);
    const j = place(b, a);
    arrays.two.set([p, q]);
    for (const what of HELD) mix(arrays[what + i], arrays[what + j], arrays.two, arrays[what]);
  }

  end() {
    this.#ended = true;
    this.#worker.terminate();
  }
}
