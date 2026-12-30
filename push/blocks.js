// Alex as solid blocks: what the slow simulation will bend, to look at. Every corner goes with the bones, and with the flesh above it as far as it lies from bone.
// They are drawn as characters are: prepare, cast, draw.
//
//   const blocks = await createBlocks(device, options, { file, joints, points });   // joints: names of the bones; points: how many points the skin has
//   blocks.show({ kinds: { fat: false }, cut: 0.08 });     // what is taken away: kinds, and all that lies further to the left of the body than so many metres
//   blocks.pose(bones, offset, active);                    // as the skin has them; active: 0..1 for each muscle
import { filled, shader } from '../../NeuralShaders/src/stage.js';

const U = globalThis.GPUBufferUsage;
/** how each stuff looks, and what it is called here. Colours as they are lit, 0 to 1 */
export const LOOKS = {
  fat: ['Fat', [0.93, 0.7, 0.24]],
  gland: ['Gland', [0.9, 0.36, 0.42]],
  ligaments: ['Ligaments', [0.86, 0.95, 1]],
  muscle: ['Muscle', [0.46, 0.055, 0.05]],
  bone: ['Bone', [0.86, 0.8, 0.66]],
  organs: ['Organs', [0.3, 0.33, 0.52]],
};
const SKIN = [0.62, 0.64, 0.64]; // plain grey: this is a model of her, not her skin

const code = /* wgsl */ `
struct Frame { view: mat4x4f, eye: vec4f, sun: vec4f, colour: vec4f, around: vec4f }
struct Corner { at: vec3f, bones: u32, three: vec3u, weights: u32, by: u32, a: u32, b: u32, c: u32 }
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> places: array<vec4f>;
@group(0) @binding(2) var<storage, read> faces: array<vec4u>;
@group(0) @binding(3) var<storage, read> stuff: array<u32>;      // of each block: kind, muscle, breast
@group(0) @binding(4) var<storage, read> pulls: array<f32>;
@group(0) @binding(5) var<storage, read> cables: array<vec2u>;
@group(1) @binding(0) var<uniform> light: mat4x4f;
struct Out { @builtin(position) clip: vec4f, @location(0) at: vec3f, @location(1) edge: vec3f, @location(2) @interpolate(flat) away: vec3f, @location(3) @interpolate(flat) base: vec3f, @location(4) @interpolate(flat) glow: f32 }
const LOOKS = array<vec3f, 6>(${['bone', 'bone', 'muscle', 'fat', 'gland', 'organs'].map((k) => `vec3f(${LOOKS[k][1]})`).join(', ')});
@vertex fn shape(@builtin(vertex_index) v: u32) -> Out {
  let f = faces[v / 3]; let k = v % 3; let p = array(places[f.x].xyz, places[f.y].xyz, places[f.z].xyz);
  let b = f.w & 0x7fffffffu; let s = stuff[b]; let kind = s & 7u; let muscle = (s >> 8) & 255u;
  var base = LOOKS[kind]; var glow = 0.0;
  if (kind == 1u) { base = vec3f(0.95, 0.92, 0.84); }
  if (kind == 2u) {   // each muscle a little different, and the harder it pulls, the brighter
    base *= 0.8 + 0.5 * fract(f32(muscle) * 0.618);
    if (muscle < 255u) { glow = smoothstep(0.02, 0.75, pulls[muscle]); }
  }
  base *= 0.94 + 0.12 * fract(f32(b) * 0.7548777);
  if (f.w >= 0x80000000u) { base = vec3f(${SKIN}); glow = 0; }
  let n = normalize(cross(p[1] - p[0], p[2] - p[0]) + vec3f(0, 1e-12, 0));
  return Out(frame.view * vec4f(p[k], 1), p[k], vec3f(vec3u(0, 1, 2) == vec3u(k)), n, base, glow);
}
@vertex fn dark(@builtin(vertex_index) v: u32) -> @builtin(position) vec4f { let f = faces[v / 3]; return light * vec4f(places[f[v % 3]].xyz, 1); }
@fragment fn seen(i: Out) -> @location(0) vec4f {
  let to = normalize(frame.eye.xyz - i.at); let n = i.away; let sun = max(dot(n, frame.sun.xyz), 0.0);
  let sky = mix(0.55, 1.15, n.y * 0.5 + 0.5);
  var c = i.base;
  c = mix(c, mix(vec3f(0.95, 0.22, 0.05), vec3f(1.0, 0.86, 0.30), smoothstep(0.4, 1.0, i.glow)), i.glow);
  c = c * (sun * frame.colour.xyz * 0.55 + frame.around.xyz * 1.5 * sky + 0.10 * max(dot(n, to), 0.0));
  // the edges of the blocks, as wide as a line; from afar they would be all there is, so they fade
  let wide = fwidth(i.edge); let d = i.edge / max(wide, vec3f(1e-5)); let line = 1 - smoothstep(0.3, 1.3, min(d.x, min(d.y, d.z)));
  let far = max(wide.x, max(wide.y, wide.z));
  c *= 1 - 0.55 * line * (1 - smoothstep(0.08, 0.75, far));
  return vec4f(pow(clamp(c, vec3f(0), vec3f(1)), vec3f(1 / 2.2)), 1);
}
struct Rope { @builtin(position) clip: vec4f, @location(0) side: f32 }
@vertex fn rope(@builtin(vertex_index) v: u32) -> Rope {
  let c = cables[v / 6]; let a = places[c.x].xyz; let b = places[c.y].xyz;
  let k = array(vec2f(0, -1), vec2f(1, -1), vec2f(1, 1), vec2f(0, -1), vec2f(1, 1), vec2f(0, 1))[v % 6];
  let p = mix(a, b, k.x); let to = normalize(frame.eye.xyz - p); let side = normalize(cross(b - a, to) + vec3f(1e-9, 0, 0));
  return Rope(frame.view * vec4f(p + side * k.y * 0.0009 + to * 0.0015, 1), k.y);
}
@fragment fn white(i: Rope) -> @location(0) vec4f { return vec4f(vec3f(${LOOKS.ligaments[1]}) * (0.95 - 0.35 * i.side * i.side), 1); }`;

const moves = /* wgsl */ `
struct Corner { at: vec3f, bones: u32, three: vec3u, weights: u32, by: u32, a: u32, b: u32, c: u32 }
@group(0) @binding(0) var<storage, read> corners: array<Corner>;
@group(0) @binding(1) var<storage, read> bones: array<vec4f>;
@group(0) @binding(2) var<storage, read> offset: array<f32>;
@group(0) @binding(3) var<storage, read_write> places: array<vec4f>;
fn way(i: u32) -> vec3f { return vec3f(offset[3 * i], offset[3 * i + 1], offset[3 * i + 2]); }
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&corners)) { return; }
  let c = corners[id.x]; let by = unpack4x8unorm(c.by); let w = unpack4x8unorm(c.weights); let j = unpack4xU8(c.bones);
  let p = vec4f(c.at + by.w * (by.x * way(c.three.x) + by.y * way(c.three.y) + by.z * way(c.three.z)) / max(by.x + by.y + by.z, 1e-3), 1);
  var at = vec3f(0);
  for (var k = 0; k < 4; k++) { let b = 3 * j[k]; at += w[k] * vec3f(dot(bones[b], p), dot(bones[b + 1], p), dot(bones[b + 2], p)); }
  places[id.x] = vec4f(at / max(w.x + w.y + w.z + w.w, 1e-3), 1);
}`;

export async function createBlocks(device, { format, depth, samples }, { file, joints, points }) {
  const worker = new Worker(new URL('blocks_worker.js', import.meta.url), { type: 'module' }),
    d = await new Promise((good, bad) => {
      worker.onerror = (e) => bad(Error(e.message || 'The blocks could not be loaded.'));
      worker.onmessage = ({ data }) => (data.t === 'none' ? bad(Error(data.text)) : good(data));
      worker.postMessage({ t: 'start', file });
    });
  if (d.about.points !== points) throw Error('These blocks were made for another shape of this character: make them again.');
  const n = d.at.length / 3,
    // bones as this page counts them
    as = d.about.bones.map((name) => joints.indexOf(name)),
    data = new ArrayBuffer(48 * n),
    [real, whole, bytes] = [new Float32Array(data), new Uint32Array(data), new Uint8Array(data)];
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 3; k++) {
      real[12 * i + k] = d.at[3 * i + k];
      whole[12 * i + 4 + k] = d.three[k * n + i];
      bytes[48 * i + 32 + k] = d.by[3 * i + k];
    }
    bytes[48 * i + 35] = d.follows[i];
    for (let k = 0; k < 4; k++) {
      bytes[48 * i + 12 + k] = Math.max(0, as[d.bones[4 * i + k]]);
      bytes[48 * i + 28 + k] = d.weights[4 * i + k];
    }
  }
  const stuff = Uint32Array.from(d.kind, (k, i) => k | (d.muscle[i] << 8) | (d.breast[i] << 16)),
    side = Float32Array.from({ length: d.cables.length / 2 }, (_, i) => (d.at[3 * d.cables[2 * i]] + d.at[3 * d.cables[2 * i + 1]]) / 2),
    ST = U.STORAGE,
    V = GPUShaderStage.VERTEX,
    F = GPUShaderStage.FRAGMENT,
    C = GPUShaderStage.COMPUTE,
    empty = (size, usage) => device.createBuffer({ size, usage: usage | U.COPY_DST }),
    buffers = {
      frame: empty(128, U.UNIFORM),
      corners: filled(device, new Uint8Array(data), ST),
      bones: empty(48 * joints.length, ST),
      offset: empty(12 * points, ST),
      places: empty(16 * n, ST),
      faces: empty(64, ST),
      stuff: filled(device, stuff, ST),
      active: empty(4 * 256, ST),
      cables: empty(4 * d.cables.length + 8, ST),
      light: empty(16 * 256, U.UNIFORM),
    },
    [drawn, moved] = await Promise.all([shader(device, code, 'blocks'), shader(device, moves, 'blocks move')]),
    kinds = ['uniform', ...Array(5).fill('read-only-storage')],
    own = device.createBindGroupLayout({ entries: kinds.map((type, binding) => ({ binding, visibility: binding ? V : V | F, buffer: { type } })) }),
    lit = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: V, buffer: { hasDynamicOffset: true, minBindingSize: 64 } }] }),
    goes = device.createBindGroupLayout({ entries: [0, 1, 2, 3].map((binding) => ({ binding, visibility: C, buffer: { type: binding === 3 ? 'storage' : 'read-only-storage' } })) }),
    bind = (layout, ...all) => device.createBindGroup({ layout, entries: all.map((buffer, binding) => ({ binding, resource: { buffer } })) }),
    lightGroup = device.createBindGroup({ layout: lit, entries: [{ binding: 0, resource: { buffer: buffers.light, size: 64 } }] }),
    goGroup = bind(goes, buffers.corners, buffers.bones, buffers.offset, buffers.places),
    picture = (vertex, fragment) =>
      device.createRenderPipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [own] }),
        vertex: { module: drawn, entryPoint: vertex },
        fragment: { module: drawn, entryPoint: fragment, targets: [{ format }] },
        primitive: { cullMode: 'none' },
        depthStencil: { format: depth, depthWriteEnabled: true, depthCompare: 'less' },
        multisample: { count: samples },
      }),
    [seen, rope, casts, go] = await Promise.all([
      picture('shape', 'seen'),
      picture('rope', 'white'),
      device.createRenderPipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [own, lit] }),
        vertex: { module: drawn, entryPoint: 'dark' },
        primitive: { cullMode: 'none' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
      }),
      device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [goes] }), compute: { module: moved, entryPoint: 'main' } }),
    ]);
  let group = bind(own, buffers.frame, buffers.places, buffers.faces, buffers.stuff, buffers.active, buffers.cables),
    many = 0,
    ropes = 0,
    turn = 0,
    asked = null, // what is shown next, while the worker still looks for what was asked before
    busy = false;
  const waiting = [];
  const ask = () => {
    if (busy || !asked) return;
    busy = true;
    const { kinds: some, cut } = asked;
    asked = null;
    const on = (k) => some[k] !== false;
    let bits = 0;
    d.about.kinds.forEach((k, i) => (bits |= on(k === 'rib' ? 'bone' : k) << i));
    const lines = on('ligaments') ? [...side.keys()].filter((i) => side[i] < cut).flatMap((i) => [d.cables[2 * i], d.cables[2 * i + 1]]) : [];
    worker.postMessage({ t: 'show', kinds: bits, cut });
    worker.onmessage = ({ data: m }) => {
      busy = false;
      if (m.t !== 'faces') return console.error(m.text);
      if (m.faces.byteLength > buffers.faces.size) {
        buffers.faces.destroy();
        buffers.faces = empty(Math.ceil(m.faces.byteLength * 1.25 / 16) * 16, ST);
        group = bind(own, buffers.frame, buffers.places, buffers.faces, buffers.stuff, buffers.active, buffers.cables);
      }
      device.queue.writeBuffer(buffers.faces, 0, m.faces);
      if (lines.length) device.queue.writeBuffer(buffers.cables, 0, Uint32Array.from(lines));
      many = m.many;
      ropes = lines.length / 2;
      if (asked) ask();
      else for (const done of waiting.splice(0)) done();
    };
  };
  return {
    about: d.about,
    many: d.many,
    get faces() {
      return many;
    },
    get ropes() {
      return ropes;
    },
    /** -> a promise: it can be seen from the next picture on */
    show(what) {
      asked = what;
      return new Promise((good) => (waiting.push(good), ask()));
    },
    pose(bones, offset, active) {
      device.queue.writeBuffer(buffers.bones, 0, Float32Array.from(bones));
      if (offset) device.queue.writeBuffer(buffers.offset, 0, offset, 0, 3 * points);
      device.queue.writeBuffer(buffers.active, 0, Float32Array.from(active));
    },
    prepare(encoder, f) {
      device.queue.writeBuffer(buffers.frame, 0, new Float32Array([...f.view, ...f.eye, 1, ...f.light.to, 0, ...f.light.colour, 0, ...f.light.around, 0]));
      const pass = encoder.beginComputePass();
      pass.setPipeline(go);
      pass.setBindGroup(0, goGroup);
      pass.dispatchWorkgroups(Math.ceil(n / 64));
      pass.end();
    },
    cast(pass, given) {
      if (!many) return;
      const slot = (turn++ % 16) * 256;
      device.queue.writeBuffer(buffers.light, slot, Float32Array.from(given.matrix || given));
      pass.setPipeline(casts);
      pass.setBindGroup(0, group);
      pass.setBindGroup(1, lightGroup, [slot]);
      pass.draw(3 * many);
    },
    draw(pass) {
      if (many) {
        pass.setPipeline(seen);
        pass.setBindGroup(0, group);
        pass.draw(3 * many);
      }
      if (ropes) {
        pass.setPipeline(rope);
        pass.setBindGroup(0, group);
        pass.draw(6 * ropes);
      }
    },
  };
}
