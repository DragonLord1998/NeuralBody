// The cube, and the muscles as they fire. Both are drawn as characters are: prepare, cast, draw.
import { filled, shader } from '../../NeuralShaders/src/stage.js';

const FRAME = /* wgsl */ `
struct Frame { view: mat4x4f, eye: vec4f, sun: vec4f, colour: vec4f, around: vec4f }
@group(0) @binding(0) var<uniform> frame: Frame;`;
const frameOf = (f) => new Float32Array([...f.view, ...f.eye, 1, ...f.light.to, 0, ...f.light.colour, 0, ...f.light.around, 0]);
const U = globalThis.GPUBufferUsage;

// ---- the cube: 6 sides with rounded edges ----
const cubeCode = /* wgsl */ `
struct Cube { a: vec4f, b: vec4f, c: vec4f, look: vec4f }   // three rows from the cube to the room; look: metres of an edge, 0..1 how hard it presses, held
@group(0) @binding(1) var<uniform> cube: Cube;
@group(1) @binding(0) var<uniform> light: mat4x4f;
struct Out { @builtin(position) clip: vec4f, @location(0) at: vec3f, @location(1) own: vec3f, @location(2) flat_: vec3f }
fn corner(v: u32) -> array<vec3f, 2> {
  let side = v / 6; let axis = side / 2; let s = f32(side % 2) * 2 - 1;
  var uv = array(vec2f(-1, -1), vec2f(1, -1), vec2f(1, 1), vec2f(-1, -1), vec2f(1, 1), vec2f(-1, 1))[v % 6]; uv.x *= s;
  if (axis == 0) { return array(vec3f(s, uv.x, uv.y), vec3f(s, 0, 0)); }
  if (axis == 1) { return array(vec3f(uv.y, s, uv.x), vec3f(0, s, 0)); }
  return array(vec3f(uv.x, uv.y, s), vec3f(0, 0, s));
}
fn there(p: vec3f, one: f32) -> vec3f { let q = vec4f(p, one); return vec3f(dot(cube.a, q), dot(cube.b, q), dot(cube.c, q)); }
@vertex fn shape(@builtin(vertex_index) v: u32) -> Out {
  let c = corner(v); let at = there(c[0] * cube.look.x / 2, 1);
  return Out(frame.view * vec4f(at, 1), at, c[0], c[1]);
}
@vertex fn dark(@builtin(vertex_index) v: u32) -> @builtin(position) vec4f { return light * vec4f(there(corner(v)[0] * cube.look.x / 2, 1), 1); }
@fragment fn seen(i: Out) -> @location(0) vec4f {
  // the edges are round: 6 % of the cube
  let round_ = 0.06; let p = i.own; let inner = clamp(p, vec3f(-1 + 2 * round_), vec3f(1 - 2 * round_));
  let n = normalize(there(normalize(mix(i.flat_ * round_, p - inner, 0.9) + i.flat_ * 0.02), 0));
  let to = normalize(frame.eye.xyz - i.at); let sun = max(dot(n, frame.sun.xyz), 0.0);
  let half_ = normalize(to + frame.sun.xyz); let shine = pow(max(dot(n, half_), 0.0), 60) * 0.35 + pow(1 - max(dot(n, to), 0.0), 4) * 0.12;
  let base = mix(vec3f(0.028, 0.075, 0.42), vec3f(0.16, 0.50, 1.0), cube.look.y);
  let sky = mix(vec3f(0.55), vec3f(1.15), n.y * 0.5 + 0.5);
  let c = base * (sun * frame.colour.xyz * 0.95 + frame.around.xyz * 2.2 * sky) + shine;
  return vec4f(pow(clamp(c, vec3f(0), vec3f(1)), vec3f(1 / 2.2)), 1);
}`;

export async function createCube(device, { format, depth, samples }) {
  const code = await shader(device, FRAME + cubeCode, 'cube'),
    V = GPUShaderStage.VERTEX,
    F = GPUShaderStage.FRAGMENT,
    own = device.createBindGroupLayout({ entries: [0, 1].map((binding) => ({ binding, visibility: V | F, buffer: {} })) }),
    lit = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: V, buffer: { hasDynamicOffset: true, minBindingSize: 64 } }] }),
    frames = filled(device, new Float32Array(32), U.UNIFORM),
    place = filled(device, new Float32Array(16), U.UNIFORM),
    lights = device.createBuffer({ size: 16 * 256, usage: U.UNIFORM | U.COPY_DST }),
    group = device.createBindGroup({ layout: own, entries: [frames, place].map((buffer, binding) => ({ binding, resource: { buffer } })) }),
    lightGroup = device.createBindGroup({ layout: lit, entries: [{ binding: 0, resource: { buffer: lights, size: 64 } }] }),
    [seen, casts] = await Promise.all([
      device.createRenderPipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [own] }),
        vertex: { module: code, entryPoint: 'shape' },
        fragment: { module: code, entryPoint: 'seen', targets: [{ format }] },
        primitive: { cullMode: 'none' },
        depthStencil: { format: depth, depthWriteEnabled: true, depthCompare: 'less' },
        multisample: { count: samples },
      }),
      device.createRenderPipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [own, lit] }),
        vertex: { module: code, entryPoint: 'dark' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
      }),
    ]);
  let turn = 0;
  return {
    buffer: place,
    /** rows: 12 numbers, from the cube to the room; size: metres of an edge; hot: 0..1 */
    place(rows, size, hot) {
      device.queue.writeBuffer(place, 0, new Float32Array([...rows, size, hot, 0, 0]));
    },
    prepare(_, frame) {
      device.queue.writeBuffer(frames, 0, frameOf(frame));
    },
    cast(pass, given) {
      const slot = (turn++ % 16) * 256;
      device.queue.writeBuffer(lights, slot, Float32Array.from(given.matrix || given));
      pass.setPipeline(casts);
      pass.setBindGroup(0, group);
      pass.setBindGroup(1, lightGroup, [slot]);
      pass.draw(36);
    },
    draw(pass) {
      pass.setPipeline(seen);
      pass.setBindGroup(0, group);
      pass.draw(36);
    },
  };
}

// ---- the muscles: each a spindle along its way, seen through the skin. Dark red at rest, and the harder it is excited, the brighter ----
const RINGS = 12,
  SIDES = 7;
const muscleCode = /* wgsl */ `
struct Muscle { first: u32, many: u32, thick: f32, pulls: f32, belly: vec2f, long: f32, none: f32 }
@group(0) @binding(1) var<storage, read> muscles: array<Muscle>;
@group(0) @binding(2) var<storage, read> holds: array<vec4f>;
struct Cube { a: vec4f, b: vec4f, c: vec4f, look: vec4f }
@group(0) @binding(3) var<uniform> cube: Cube;
// does the cube lie between the eye and this place
fn hidden(p: vec3f) -> bool {
  let d = mat3x3f(cube.a.xyz, cube.b.xyz, cube.c.xyz); let mid = vec3f(cube.a.w, cube.b.w, cube.c.w);
  let o = d * (frame.eye.xyz - mid); let w = d * (p - frame.eye.xyz); let h = cube.look.x / 2;
  let u = (-sign(w) * h - o) / w; let v = (sign(w) * h - o) / w; let near = max(u.x, max(u.y, u.z));
  return near < min(v.x, min(v.y, v.z)) && near > 0 && near < 1;
}
struct Out { @builtin(position) clip: vec4f, @location(0) at: vec3f, @location(1) away: vec3f, @location(2) pulls: f32, @location(3) meat: f32 }
struct On { at: vec3f, way: vec3f }
fn along(m: Muscle, s: f32) -> On {   // s: 0 to 1 of its whole length
  var left = s * m.long; var k = m.first; let last = m.first + m.many - 2;
  for (; k < last; k++) { let d = distance(holds[k].xyz, holds[k + 1].xyz); if (left <= d) { break; } left -= d; }
  let a = holds[k].xyz; let b = holds[k + 1].xyz; let d = max(distance(a, b), 1e-5); let u = clamp(left / d, 0, 1);
  return On(mix(a, b, u), (b - a) / d);
}
@vertex fn shape(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Out {
  let m = muscles[i]; let quad = v / 6; let ring = quad / ${SIDES}u; let side = quad % ${SIDES}u;
  let c = array(vec2u(0, 0), vec2u(1, 0), vec2u(1, 1), vec2u(0, 0), vec2u(1, 1), vec2u(0, 1))[v % 6];
  let s = f32(ring + c.x) / ${RINGS}.0; let angle = f32(side + c.y) / ${SIDES}.0 * 6.2831853;
  let soft = 0.5 / ${RINGS}.0;
  let a = along(m, max(s - soft, 0)); let b = along(m, min(s + soft, 1)); let at = (a.at + b.at) / 2; let way = normalize(a.way + b.way + vec3f(1e-6));
  let x = normalize(cross(way, select(vec3f(0, 1, 0), vec3f(1, 0, 0), abs(way.y) > 0.9))); let y = cross(way, x);
  let out = x * cos(angle) + y * sin(angle);
  let t = clamp((s - m.belly.x) / (m.belly.y - m.belly.x), 0, 1); let meat = pow(sin(t * 3.14159), 0.7);
  let r = max(0.0016, m.thick * meat * (1 + 0.12 * m.pulls));
  let p = at + out * r;
  var clip = frame.view * vec4f(p, 1); clip.z = clip.z * 0.002;   // in front of the skin, and still in the right order among themselves
  return Out(clip, p, out, m.pulls, meat);
}
@fragment fn seen(i: Out) -> @location(0) vec4f {
  if (hidden(i.at)) { discard; }
  let n = normalize(i.away); let to = normalize(frame.eye.xyz - i.at); let face = abs(dot(n, to));
  let a = smoothstep(0.02, 0.75, i.pulls);
  let tendon = vec3f(0.80, 0.76, 0.66); let rest = vec3f(0.36, 0.05, 0.05); let half_ = vec3f(0.95, 0.22, 0.05); let full = vec3f(1.0, 0.86, 0.30);
  var c = mix(mix(rest, half_, smoothstep(0.0, 0.45, a)), full, smoothstep(0.45, 1.0, a));
  c = mix(tendon * 0.8, c, smoothstep(0.05, 0.3, i.meat));
  c *= 0.45 + 0.55 * face + 0.25 * max(dot(n, frame.sun.xyz), 0.0);
  let clear = mix(0.5, 0.97, a) * smoothstep(0.0, 0.35, face);
  return vec4f(c * clear, clear);
}`;

/** place: where the cube is, as createCube has it: what lies behind it is not seen */
export async function createMuscles(device, { format, depth, samples }, d, { buffer: place }) {
  const code = await shader(device, FRAME + muscleCode, 'muscles'),
    n = d.strong.length,
    start = new Uint32Array(n + 1);
  for (const m of d.hold_of) start[m + 1]++;
  for (let m = 0; m < n; m++) start[m + 1] += start[m];
  const rows = new ArrayBuffer(32 * n),
    [whole, real] = [new Uint32Array(rows), new Float32Array(rows)],
    paths = new Float32Array(4 * d.hold_of.length),
    ST = U.STORAGE,
    buffers = [filled(device, new Float32Array(32), U.UNIFORM), filled(device, real, ST), filled(device, paths, ST), place],
    kinds = ['uniform', 'read-only-storage', 'read-only-storage', 'uniform'],
    V = GPUShaderStage.VERTEX,
    layout = device.createBindGroupLayout({
      entries: buffers.map((_, binding) => ({ binding, visibility: binding % 3 ? V : V | GPUShaderStage.FRAGMENT, buffer: { type: kinds[binding] } })),
    }),
    group = device.createBindGroup({ layout, entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) }),
    pipe = await device.createRenderPipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      vertex: { module: code, entryPoint: 'shape' },
      fragment: {
        module: code,
        entryPoint: 'seen',
        targets: [{ format, blend: { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } } }],
      },
      primitive: { cullMode: 'none' },
      depthStencil: { format: depth, depthWriteEnabled: true, depthCompare: 'less' },
      multisample: { count: samples },
    });
  let there = false;
  return {
    /** ways: three numbers for each hold; active: 0..1 for each muscle */
    set(ways, active) {
      there = Boolean(ways);
      if (!there) return;
      for (let i = 0; i < d.hold_of.length; i++) for (let k = 0; k < 3; k++) paths[4 * i + k] = ways[3 * i + k];
      for (let m = 0; m < n; m++) {
        let long = 0;
        for (let i = start[m]; i < start[m + 1] - 1; i++) long += Math.hypot(...[0, 1, 2].map((k) => ways[3 * i + 3 + k] - ways[3 * i + k]));
        const meat = Math.min(0.96, Math.max(0.12, (d.meat_long[m] || long * 0.8) / Math.max(d.line[m], 1e-3))),
          thick = Math.sqrt(d.volume[m] / (Math.PI * 0.55 * Math.max(0.03, long * meat)));
        whole.set([start[m], start[m + 1] - start[m]], 8 * m);
        real.set([Math.min(0.04, thick), active[m], 0.5 - meat / 2, 0.5 + meat / 2, long, 0], 8 * m + 2);
      }
      device.queue.writeBuffer(buffers[1], 0, rows);
      device.queue.writeBuffer(buffers[2], 0, paths);
    },
    prepare(_, frame) {
      device.queue.writeBuffer(buffers[0], 0, frameOf(frame));
    },
    cast() {},
    draw(pass) {
      if (!there) return;
      pass.setPipeline(pipe);
      pass.setBindGroup(0, group);
      pass.draw(6 * RINGS * SIDES, n);
    },
  };
}
