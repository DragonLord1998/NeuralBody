// A grey trunk with a checked pattern that is painted on the skin, so that one sees where it stretches; a pane of glass, and two sticks for arms. Drawn as characters are: prepare, cast, draw.
import { filled, shader } from '../../NeuralShaders/src/stage.js';

const U = globalThis.GPUBufferUsage;
const ARM = 6 * 28 * 13; // corners of one
const code = (legs) => /* wgsl */ `
struct Frame { view: mat4x4f, eye: vec4f, sun: vec4f, colour: vec4f, around: vec4f, glass: vec4f }
@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var<uniform> light: mat4x4f;
struct Out { @builtin(position) clip: vec4f, @location(0) at: vec3f, @location(1) away: vec3f, @location(2) rest: vec3f }
@vertex fn shape(@location(0) at: vec3f, @location(1) away: vec3f, @location(2) rest: vec3f) -> Out { return Out(frame.view * vec4f(at, 1), at, away, rest); }
@vertex fn dark(@location(0) at: vec3f) -> @builtin(position) vec4f { return light * vec4f(at, 1); }
@fragment fn seen(i: Out, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  ${legs ? 'if (i.rest.y > 1.13 || i.rest.y < 0.44) { discard; }' : 'if (i.rest.y > 1.448 || i.rest.y < 1.004 || abs(i.rest.x) > 0.284) { discard; }'}   // the edges of the cut are ragged
  var n = normalize(i.away); let to = normalize(frame.eye.xyz - i.at);
  // squares of 15 mm, round the body and up
  ${legs ? 'let leg = i.rest.y < 0.8; let uv = vec2f(atan2(i.rest.x - select(0.0, sign(i.rest.x) * 0.085, leg), i.rest.z) * select(0.143, 0.0764, leg), i.rest.y) / 0.03;' : 'let uv = vec2f(atan2(i.rest.x, i.rest.z + 0.02) * 0.19, i.rest.y) / 0.03;'} let wide = max(fwidth(uv), vec2f(1e-4));
  let f = (abs(fract(uv) - 0.5) - 0.25) / wide; let s = clamp(f, vec2f(-0.5), vec2f(0.5)) * 2;
  let check = mix(0.5 + 0.5 * s.x * s.y, 0.5, smoothstep(0.4, 0.9, max(wide.x, wide.y)));
  var base = mix(vec3f(0.21, 0.255, 0.29), vec3f(0.60, 0.57, 0.52), check);
  if (dot(n, to) < 0 && !front) { n = -n; base = vec3f(0.10, 0.11, 0.12); }
  let sun = max(dot(n, frame.sun.xyz), 0.0); let sky = mix(0.45, 1.15, n.y * 0.5 + 0.5);
  let shine = pow(max(dot(n, normalize(to + frame.sun.xyz)), 0.0), 30) * 0.10;
  let c = base * (sun * frame.colour.xyz * 0.62 + frame.around.xyz * 1.5 * sky) + shine;
  return vec4f(pow(clamp(c, vec3f(0), vec3f(1)), vec3f(1 / 2.2)), 1);
}
struct Pane { @builtin(position) clip: vec4f, @location(0) at: vec3f, @location(1) uv: vec2f }
@vertex fn pane(@builtin(vertex_index) v: u32) -> Pane {
  let uv = array(vec2f(-1, -1), vec2f(1, -1), vec2f(1, 1), vec2f(-1, -1), vec2f(1, 1), vec2f(-1, 1))[v];
  let p = vec3f(uv.x * 0.30, 1.24 + uv.y * 0.22, frame.glass.x); return Pane(frame.view * vec4f(p, 1), p, uv);
}
// upper arms: as train/chest.py has them
struct Stick { @builtin(position) clip: vec4f, @location(0) at: vec3f, @location(1) away: vec3f }
fn stick(v: u32, k: u32) -> array<vec3f, 2> {
  let quad = v / 6; let c = array(vec2u(0, 0), vec2u(1, 0), vec2u(1, 1), vec2u(0, 0), vec2u(1, 1), vec2u(0, 1))[v % 6];
  let ring = quad / 28 + c.x; let a = f32(quad % 28 + c.y) / 28 * 6.2831853;   // rings 0 to 6 are the lower end, 7 to 13 the upper one
  let s = f32(select(ring - 1, ring, ring < 7)) / 12 * 3.14159265; let side = 1 - 2 * f32(k);
  let n = vec3f(sin(s) * cos(a), -cos(s), sin(s) * sin(a));
  return array(n * 0.045 + vec3f(side * (0.232 - frame.glass.w), select(1.36, 1.08, ring < 7), 0.16), n);
}
@vertex fn arm(@builtin(vertex_index) v: u32, @builtin(instance_index) k: u32) -> Stick { let p = stick(v, k); return Stick(frame.view * vec4f(p[0], 1), p[0], p[1]); }
@vertex fn arm_dark(@builtin(vertex_index) v: u32, @builtin(instance_index) k: u32) -> @builtin(position) vec4f { return light * vec4f(stick(v, k)[0], 1); }
@fragment fn arm_seen(i: Stick) -> @location(0) vec4f {
  let n = normalize(i.away); let sun = max(dot(n, frame.sun.xyz), 0.0); let sky = mix(0.45, 1.15, n.y * 0.5 + 0.5);
  return vec4f(pow(clamp(vec3f(0.10, 0.22, 0.42) * (sun * frame.colour.xyz * 0.62 + frame.around.xyz * 1.5 * sky), vec3f(0), vec3f(1)), vec3f(1 / 2.2)), 1);
}
@fragment fn clear_(i: Pane) -> @location(0) vec4f {
  let rim = max(smoothstep(0.985, 0.99, abs(i.uv.x)), smoothstep(0.98, 0.987, abs(i.uv.y)));
  let to = normalize(frame.eye.xyz - i.at); let slant = pow(1 - abs(to.z), 3); let a = mix(0.10 + 0.35 * slant, 0.75, rim) * frame.glass.y;
  return vec4f(vec3f(0.62, 0.86, 0.86) * a, a);
}`;

export async function createTrunk(device, { format, depth, samples }, { rest, faces, glass = 0, legs = false }) {
  const module = await shader(device, code(legs), 'trunk'),
    V = GPUShaderStage.VERTEX,
    F = GPUShaderStage.FRAGMENT,
    own = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: V | F, buffer: {} }] }),
    lit = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: V, buffer: { hasDynamicOffset: true, minBindingSize: 64 } }] }),
    three = (shaderLocation, offset = 0) => ({ shaderLocation, offset, format: 'float32x3' }),
    moving = { arrayStride: 24, attributes: [three(0), three(1, 12)] },
    still = { arrayStride: 12, attributes: [three(2)] },
    layout = device.createPipelineLayout({ bindGroupLayouts: [own] }),
    multisample = { count: samples },
    [seen, casts, pane, sticks, stickCasts] = await Promise.all([
      device.createRenderPipelineAsync({
        layout,
        vertex: { module, entryPoint: 'shape', buffers: [moving, still] },
        fragment: { module, entryPoint: 'seen', targets: [{ format }] },
        depthStencil: { format: depth, depthWriteEnabled: true, depthCompare: 'less' },
        multisample,
      }),
      device.createRenderPipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [own, lit] }),
        vertex: { module, entryPoint: 'dark', buffers: [{ arrayStride: 24, attributes: [three(0)] }] },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
      }),
      device.createRenderPipelineAsync({
        layout,
        vertex: { module, entryPoint: 'pane' },
        fragment: { module, entryPoint: 'clear_', targets: [{ format, blend: { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } } }] },
        depthStencil: { format: depth, depthWriteEnabled: false, depthCompare: 'less' },
        multisample,
      }),
      device.createRenderPipelineAsync({
        layout,
        vertex: { module, entryPoint: 'arm' },
        fragment: { module, entryPoint: 'arm_seen', targets: [{ format }] },
        depthStencil: { format: depth, depthWriteEnabled: true, depthCompare: 'less' },
        multisample,
      }),
      device.createRenderPipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [own, lit] }),
        vertex: { module, entryPoint: 'arm_dark' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
      }),
    ]),
    corners = device.createBuffer({ size: rest.length * 8, usage: U.VERTEX | U.COPY_DST }),
    [first, index] = [filled(device, rest, U.VERTEX), filled(device, faces, U.INDEX)],
    frames = device.createBuffer({ size: 144, usage: U.UNIFORM | U.COPY_DST }),
    lights = device.createBuffer({ size: 16 * 256, usage: U.UNIFORM | U.COPY_DST }),
    group = device.createBindGroup({ layout: own, entries: [{ binding: 0, resource: { buffer: frames } }] }),
    lightGroup = device.createBindGroup({ layout: lit, entries: [{ binding: 0, resource: { buffer: lights, size: 64 } }] });
  let turn = 0,
    shows = 0,
    arms = null;
  return {
    /** corners: x y z and the way the skin looks, for each corner; pane: 0..1, how much of the glass is there; arms_: metres that the arms have come in, or null */
    set(now, pane_, arms_ = null) {
      arms = arms_;
      device.queue.writeBuffer(corners, 0, now);
      shows = pane_;
    },
    prepare(_, f) {
      device.queue.writeBuffer(frames, 0, new Float32Array([...f.view, ...f.eye, 1, ...f.light.to, 0, ...f.light.colour, 0, ...f.light.around, 0, glass, shows, 0, arms ?? 0]));
    },
    cast(pass, given) {
      const slot = (turn++ % 16) * 256;
      device.queue.writeBuffer(lights, slot, Float32Array.from(given.matrix || given));
      pass.setPipeline(casts);
      pass.setBindGroup(0, group);
      pass.setBindGroup(1, lightGroup, [slot]);
      pass.setVertexBuffer(0, corners);
      pass.setIndexBuffer(index, 'uint32');
      pass.drawIndexed(faces.length);
      if (arms !== null) (pass.setPipeline(stickCasts), pass.draw(ARM, 2));
    },
    draw(pass) {
      pass.setBindGroup(0, group);
      pass.setPipeline(seen);
      pass.setVertexBuffer(0, corners);
      pass.setVertexBuffer(1, first);
      pass.setIndexBuffer(index, 'uint32');
      pass.drawIndexed(faces.length);
      if (arms !== null) (pass.setPipeline(sticks), pass.draw(ARM, 2));
      if (shows > 0.01) (pass.setPipeline(pane), pass.draw(6));
    },
  };
}
