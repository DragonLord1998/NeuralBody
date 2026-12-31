// A strap that whoever looks on pulls at Alex's chest with, or a ball that presses in. It gives the network a force in newtons at the 32 places of the skin
// that train/forces.py taught it: hands are nothing else to it, and neither are clothes.
//
//   const strap = await createStrap(show, { rest, places });   // rest: x y z of each corner of the skin as it stands; places: the middles, for each side
//   strap.follow(now, bones);                                  // each picture: the skin as it is drawn, and where the rib cage is
//   strap.force();                                             // -> newtons at each place, in the axes of the rib cage; null while nobody pulls
//   strap.shows(force)                                         // a pull that is played back
import { shader } from '../../NeuralShaders/src/stage.js';

const PULLS = 170; // newtons a metre between ball and skin
const MOST = { pull: 18, press: 13 }; // newtons: as far as the network was taught
const WIDE = { pull: 0.05, press: 0.045 }; // metres round the place that go along
const DEEP = 0.075; // metres that the ball would go in if nothing were there
const SIZE = 0.017; // of the ball
const REACH = 0.05; // metres from a place: further out there is no soft skin
const [U, V] = [GPUBufferUsage, GPUShaderStage];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const less = (a, b) => a.map((v, i) => v - b[i]);

const code = /* wgsl */ `
struct Frame { view: mat4x4f, eye: vec4f, sun: vec4f, colour: vec4f, around: vec4f, from_: vec4f, to: vec4f }
@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var<uniform> light: mat4x4f;
struct Out { @builtin(position) clip: vec4f, @location(0) at: vec3f, @location(1) away: vec3f, @location(2) colour: vec3f }
fn corner(v: u32) -> array<vec3f, 3> {
  let to = normalize(frame.eye.xyz - frame.to.xyz);
  if (v < 6) {                                                                    // the strap, flat towards whoever looks on
    let c = array(vec2f(0, -1), vec2f(1, -1), vec2f(1, 1), vec2f(0, -1), vec2f(1, 1), vec2f(0, 1))[v];
    let along = frame.to.xyz - frame.from_.xyz; let side = normalize(cross(along, to) + vec3f(1e-6, 0, 0));
    return array(frame.from_.xyz + along * c.x + side * c.y * frame.from_.w, normalize(cross(side, along) + to * 0.01), vec3f(0.05, 0.055, 0.07));
  }
  let quad = (v - 6) / 6; let c = array(vec2u(0, 0), vec2u(1, 0), vec2u(1, 1), vec2u(0, 0), vec2u(1, 1), vec2u(0, 1))[(v - 6) % 6];
  let a = f32(quad % 24 + c.y) / 24 * 6.2831853; let s = f32(quad / 24 + c.x) / 12 * 3.14159265;
  let n = vec3f(sin(s) * cos(a), -cos(s), sin(s) * sin(a));
  return array(frame.to.xyz + n * frame.to.w, n, vec3f(0.62, 0.07, 0.05));
}
@vertex fn shape(@builtin(vertex_index) v: u32) -> Out { let c = corner(v); return Out(frame.view * vec4f(c[0], 1), c[0], c[1], c[2]); }
@vertex fn dark(@builtin(vertex_index) v: u32) -> @builtin(position) vec4f { return light * vec4f(corner(v)[0], 1); }
@fragment fn seen(i: Out) -> @location(0) vec4f {
  let to = normalize(frame.eye.xyz - i.at); var n = normalize(i.away); if (dot(n, to) < 0) { n = -n; }
  let sun = max(dot(n, frame.sun.xyz), 0.0); let shine = pow(max(dot(n, normalize(to + frame.sun.xyz)), 0.0), 60) * 0.35;
  let c = i.colour * (sun * frame.colour.xyz * 0.62 + frame.around.xyz * 1.5 * mix(0.45, 1.15, n.y * 0.5 + 0.5)) + shine;
  return vec4f(pow(clamp(c, vec3f(0), vec3f(1)), vec3f(1 / 2.2)), 1);
}`;
const CORNERS = 6 + 6 * 24 * 12;

export async function createStrap(show, { rest, places }) {
  const { stage, canvas } = show;
  const { device } = stage;
  const { format, depth, samples } = stage.options;
  const module = await shader(device, code, 'strap');
  const own = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: V.VERTEX | V.FRAGMENT, buffer: {} }] });
  const lit = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: V.VERTEX, buffer: { hasDynamicOffset: true, minBindingSize: 64 } }] });
  const [seen, casts] = await Promise.all([
    device.createRenderPipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [own] }),
      vertex: { module, entryPoint: 'shape' },
      fragment: { module, entryPoint: 'seen', targets: [{ format }] },
      depthStencil: { format: depth, depthWriteEnabled: true, depthCompare: 'less' },
      multisample: { count: samples },
    }),
    device.createRenderPipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [own, lit] }),
      vertex: { module, entryPoint: 'dark' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    }),
  ]);
  const frames = device.createBuffer({ size: 160, usage: U.UNIFORM | U.COPY_DST });
  const lights = device.createBuffer({ size: 16 * 256, usage: U.UNIFORM | U.COPY_DST });
  const group = device.createBindGroup({ layout: own, entries: [{ binding: 0, resource: { buffer: frames } }] });
  const lightGroup = device.createBindGroup({ layout: lit, entries: [{ binding: 0, resource: { buffer: lights, size: 64 } }] });
  let turn = 0;

  const many = rest.length / 3;
  const home = (i) => [rest[3 * i], rest[3 * i + 1], rest[3 * i + 2]];
  const soft = Uint8Array.from({ length: many }, (_, i) => (places.some((p) => Math.hypot(...less(p, home(i))) < REACH) ? 1 : 0)); // where it can be held
  const pull = { on: false, how: 'pull', finger: null, corner: -1, share: null, ball: [0, 0, 0], grip: [0, 0, 0], out: [0, 0, 1], newtons: 0 };
  let now = null;
  let bones = null;

  // a point of the room -> pixels of the picture; as in push/main.js
  const pixels = (p) => {
    const v = stage.last;
    const r = less(p, v.eye);
    const far = dot(r, v.ahead);
    const [W, H] = [canvas.clientWidth, canvas.clientHeight];
    return { x: ((dot(r, v.right) / (far * v.t * v.wide) + v.cx + 1) / 2) * W, y: ((1 - dot(r, v.up) / (far * v.t) - v.cy) / 2) * H, far, pixel: (2 * far * v.t) / H };
  };
  const corner = (i, o = 0) => [now[6 * i + o], now[6 * i + o + 1], now[6 * i + o + 2]];
  // the soft place under the pointer
  const under = (x, y) => {
    let [best, least] = [-1, Infinity];
    for (let i = 0; i < many; i++) {
      const p = corner(i);
      if (dot(corner(i, 3), less(stage.last.eye, p)) <= 0) continue; // it looks away
      const s = pixels(p);
      const off = Math.hypot(s.x - x, s.y - y) * s.pixel;
      if (off < 0.012 && off + s.far < least) ((best = i), (least = off + s.far)); // the nearest to the eye: nobody reaches through
    }
    return best >= 0 && soft[best] ? best : -1;
  };
  // how a force at a corner is shared out: to the places round it, on its own side
  const shares = (i) => {
    const p = home(i);
    const by = places.map((c) => (c[0] * p[0] > 0 ? Math.exp(-0.5 * (Math.hypot(...less(c, p)) / WIDE[pull.how]) ** 2) : 0));
    const all = by.reduce((s, v) => s + v, 0) || 1;
    return by.map((v) => v / all);
  };
  const grab = (i) => Object.assign(pull, { corner: i, share: shares(i), ball: corner(i), grip: corner(i) });

  const old = { down: canvas.onpointerdown, move: canvas.onpointermove, up: canvas.onpointerup };
  canvas.onpointerdown = (e) => {
    if (pull.on && pull.finger === null && now && stage.last && e.button !== 2 && !e.shiftKey) {
      const b = canvas.getBoundingClientRect();
      const i = under(e.clientX - b.left, e.clientY - b.top);
      if (i >= 0) {
        canvas.setPointerCapture(e.pointerId);
        grab(i);
        canvas.style.cursor = 'grabbing';
        return void (pull.finger = { id: e.pointerId, x: e.clientX, y: e.clientY });
      }
    }
    old.down(e);
  };
  canvas.onpointermove = (e) => {
    const { finger } = pull;
    if (finger?.id !== e.pointerId) return old.move(e);
    const { pixel } = pixels(pull.ball);
    const [dx, dy] = [(e.clientX - finger.x) * pixel, (finger.y - e.clientY) * pixel];
    const { right, up } = stage.last;
    pull.ball = pull.ball.map((v, k) => v + right[k] * dx + up[k] * dy);
    ((finger.x = e.clientX), (finger.y = e.clientY));
  };
  canvas.onpointerup = canvas.onpointercancel = (e) => {
    if (pull.finger?.id !== e.pointerId) return old.up(e);
    api.lets();
  };

  const api = {
    pull,
    grab,
    under,
    pixels,
    lets() {
      Object.assign(pull, { finger: null, corner: -1, newtons: 0 });
      canvas.style.cursor = '';
    },
    follow(corners, m) {
      ((now = corners), (bones = m));
      if (pull.corner >= 0) ((pull.grip = corner(pull.corner)), (pull.out = corner(pull.corner, 3)));
    },
    force() {
      if (pull.corner < 0 || !bones) return null;
      const ahead = stage.last?.ahead ?? [0, 0, -1];
      const F = pull.ball.map((v, k) => (v - pull.grip[k] + (pull.how === 'press' ? DEEP * ahead[k] : 0)) * PULLS);
      const long = Math.hypot(...F) || 1;
      const strong = (pull.newtons = Math.min(long, MOST[pull.how]));
      const own = [0, 1, 2].map((c) => ((bones[c] * F[0] + bones[4 + c] * F[1] + bones[8 + c] * F[2]) * strong) / long); // in the axes of the rib cage
      return Float32Array.from({ length: 3 * places.length }, (_, k) => pull.share[Math.floor(k / 3)] * own[k % 3]);
    },
    /** a pull that is played back: three numbers for each place, in the axes of the rib cage. null: none */
    shows(F) {
      const by = F && places.map((_, k) => Math.hypot(F[3 * k], F[3 * k + 1], F[3 * k + 2]));
      const all = [0, 1, 2].map((q) => (F ? places.reduce((s, _, k) => s + F[3 * k + q], 0) : 0));
      const strong = Math.hypot(...all);
      if (strong < 0.3) return api.lets();
      const [x, y, z] = places[by.indexOf(Math.max(...by))];
      let [best, least] = [0, Infinity];
      for (let i = 0; i < many; i++) {
        const far = (rest[3 * i] - x) ** 2 + (rest[3 * i + 1] - y) ** 2 + (rest[3 * i + 2] - z) ** 2;
        if (far < least) ((best = i), (least = far));
      }
      grab(best);
      const room = [0, 1, 2].map((r) => bones[4 * r] * all[0] + bones[4 * r + 1] * all[1] + bones[4 * r + 2] * all[2]);
      Object.assign(pull, { newtons: strong, ball: pull.grip.map((v, k) => v + (room[k] / strong) * (0.04 + strong / PULLS)) });
    },
    thing: {
      prepare(_, f) {
        const press = pull.how === 'press' && pull.finger;
        const at = press ? pull.grip.map((v, k) => v + pull.out[k] * SIZE) : pull.ball;
        device.queue.writeBuffer(frames, 0, new Float32Array([...f.view, ...f.eye, 1, ...f.light.to, 0, ...f.light.colour, 0, ...f.light.around, 0, ...pull.grip, press ? 0 : 0.008, ...at, SIZE]));
      },
      cast(pass, given) {
        if (pull.corner < 0) return;
        const slot = (turn++ % 16) * 256;
        device.queue.writeBuffer(lights, slot, Float32Array.from(given.matrix || given));
        pass.setPipeline(casts);
        pass.setBindGroup(0, group);
        pass.setBindGroup(1, lightGroup, [slot]);
        pass.draw(CORNERS);
      },
      draw(pass) {
        if (pull.corner < 0) return;
        pass.setPipeline(seen);
        pass.setBindGroup(0, group);
        pass.draw(CORNERS);
      },
    },
  };
  return api;
}
