// The body as physics sees it: 17 parts with their weight, the joints between them, what may touch the floor, and the skin that a thing can press.
// Everything is measured on the character that is loaded, so it goes along with every change of them. Metres, kilograms, y up, the face towards +z.
//
//   const body = bodyOf(d, mesh, rig);     // d: the file of the flesh as `read` of ../js/tissue.js gives it; rig: Rig of NeuralMotion
//   body.parts                             // [{ name, up, at, mass, middle, inertia, ways }], each after the one it hangs on; `at`: its joint, upright, arms level
//   body.skin                              // places all over the skin: { part, at, out, area, deep }
//   worldOf(body)                          // the same as a model for MuJoCo, with the cube

const less = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const side = (name) => (/_[lr]$/.test(name) ? name.slice(-1) : '');
export const kind = (name) => name.replace(/_[lr]$/, '');

// How far joints turn, in radians, and how much what is round them holds against any movement, in Nms. Ball joints: the largest angle from upright with
// level arms; hinges: from, to. The rest (muscles, skin, ligaments well before the end) is not in here
export const JOINTS = {
  spine: { ball: 0.75, damp: 3 },
  chest: { ball: 0.6, damp: 3, holds: 60 }, // holds: Nm/rad, the rib cage. T1 to T12 with ribs bent the easier way give about 1 Nm a degree (PMC6016553, table 2, its three thirds one after the other)
  neck: { ball: 0.9, damp: 0.6 },
  upper_arm: { ball: 2.3, damp: 0.5 },
  thigh: { ball: 2.25, damp: 1.5 },
  forearm: { hinges: [[0, 2.5]], damp: 0.25 },
  hand: { hinges: [[-1.5, 1.2], [-0.45, 0.45]], damp: 0.06 },
  shin: { hinges: [[0, 2.55]], damp: 0.9 },
  foot: { hinges: [[-0.75, 0.85], [-0.4, 0.4]], damp: 0.4 },
};
const APART = 0.021; // metres between the places on the skin
const THIN = 0.007; // metres that skin gives way where the file knows of no soft layer: scalp, shin, hand, foot
const SOFT = [30e3, 62e3]; // N/m2 to press flesh by all it has, if it went on as it began: fat, and what is near to bone

/** every point of the skin in the common pose, upright with level arms, and the part it belongs to */
function upright(mesh, rig, parts) {
  const { points, normals, bones, weights, joints, up } = mesh,
    n = points.length / 3,
    at = new Float32Array(3 * n),
    out = new Float32Array(3 * n),
    part = new Uint8Array(n),
    belongs = joints.map((_, j) => {
      for (; j >= 0; j = up[j]) {
        const k = parts.findIndex((name) => rig.roles[name] === j);
        if (k >= 0) return k;
      }
      return 0;
    }),
    move = rig.joints.map((v, j) => {
      const m = rig.made[j],
        p = rig.places[j];
      return v.map((q, i) => q - (m[3 * i] * p[0] + m[3 * i + 1] * p[1] + m[3 * i + 2] * p[2]));
    });
  for (let i = 0; i < n; i++) {
    let all = 0;
    const share = new Float32Array(parts.length);
    for (let k = 4 * i; k < 4 * i + 4; k++) {
      const w = weights[k],
        m = rig.made[bones[k]],
        t = move[bones[k]];
      if (!w) continue;
      for (let a = 0; a < 3; a++) {
        at[3 * i + a] += w * (m[3 * a] * points[3 * i] + m[3 * a + 1] * points[3 * i + 1] + m[3 * a + 2] * points[3 * i + 2] + t[a]);
        out[3 * i + a] += w * (m[3 * a] * normals[3 * i] + m[3 * a + 1] * normals[3 * i + 1] + m[3 * a + 2] * normals[3 * i + 2]);
      }
      share[belongs[bones[k]]] += w;
      all += w;
    }
    for (let a = 0; a < 3; a++) at[3 * i + a] /= all;
    part[i] = share.indexOf(Math.max(...share));
  }
  return { at, out, part };
}

export function bodyOf(d, mesh, rig) {
  const names = d.about.parts,
    joint = names.map((name) => rig.joints[rig.roles[name]]);
  // ---- weight ----
  const parts = names.map((name, k) => {
    const s = side(name),
      other = s ? names.indexOf(`${kind(name)}_${s === 'l' ? 'r' : 'l'}`) : k,
      mean = (list, i) => (list[i(k)] + list[i(other)]) / 2, // the columns a body is weighed in do not fall alike on both sides
      ways = [];
    for (let w = 0; w < d.way_joint.length; w++) if (d.way_joint[w] + 1 === k) ways.push(w);
    const mirror = s ? [-1, 1, 1] : [1, 1, 1];
    return {
      name,
      up: d.part_up[k] === 255 ? -1 : d.part_up[k],
      at: [...joint[k]],
      mass: mean(d.part_mass, (q) => q),
      middle: [0, 1, 2].map((a) => (d.part_middle[3 * k + a] + (s ? mirror[a] : a ? 1 : -1) * d.part_middle[3 * other + a]) / 2),
      inertia: [0, 4, 8].map((a) => mean(d.part_inertia, (q) => 9 * q + a)),
      ways,
      axes: ways.map((w) => [...d.way_axis.subarray(3 * w, 3 * w + 3)]),
      ...JOINTS[kind(name)],
    };
  });
  // ---- skin ----
  const { at, out, part } = upright(mesh, rig, names),
    n = part.length,
    area = new Float32Array(n),
    { faces } = mesh;
  // eyes and lashes are not pressed. Parts: rows of name, from, to, in faces or in corners
  const [solid] = [mesh.parts?.filter(([name]) => /eye|lash/.test(name)) || []],
    skip = (f) => solid.some(([, a, b]) => (mesh.parts.at(-1)[2] > faces.length / 3 ? f >= a && f < b : f / 3 >= a && f / 3 < b));
  for (let f = 0; f < faces.length; f += 3) {
    if (skip(f)) continue;
    const [a, b, c] = [3 * faces[f], 3 * faces[f + 1], 3 * faces[f + 2]],
      [e, g] = [b, c].map((o) => [0, 1, 2].map((q) => at[o + q] - at[a + q])),
      big = Math.hypot(e[1] * g[2] - e[2] * g[1], e[2] * g[0] - e[0] * g[2], e[0] * g[1] - e[1] * g[0]) / 2;
    // large faces are given to more than their corners: a fifth to each corner, the rest to the middle, which is added below
    for (const o of [a, b, c]) area[o / 3] += big / 3;
  }
  const deepAt = new Float32Array(n);
  if (d.lay_at)
    for (let i = 0; i < n; i++) {
      const o = d.one[i];
      let sum = 0;
      for (let k = d.lay_at[o]; k < d.lay_at[o + 1]; k++) sum += d.lay_by[k] * d.most[d.lay_of[k]];
      deepAt[i] = sum;
    }
  // places at least APART from each other; each takes the skin that is nearest to it
  const chosen = [],
    grid = new Map(),
    key = (p) => p.map((v) => Math.floor(v / APART)).join(),
    order = Array.from({ length: n }, (_, i) => i).filter((i) => area[i] > 0);
  const near = (p, q) => {
    const c = p.map((v) => Math.floor(v / APART));
    let best = null,
      least = APART;
    for (let x = -1; x < 2; x++)
      for (let y = -1; y < 2; y++)
        for (let z = -1; z < 2; z++)
          for (const o of grid.get([c[0] + x, c[1] + y, c[2] + z].join()) || []) {
            const far = Math.hypot(...less(chosen[o].at, p));
            if (far < least && (q === undefined || chosen[o].part === q)) ((least = far), (best = o));
          }
    return best;
  };
  for (const i of order) {
    const p = [at[3 * i], at[3 * i + 1], at[3 * i + 2]];
    if (near(p) !== null) continue;
    const k = key(p);
    if (!grid.has(k)) grid.set(k, []);
    grid.get(k).push(chosen.length);
    chosen.push({ part: part[i], at: p, out: [0, 0, 0], area: 0, deep: 0 });
  }
  for (const i of order) {
    const p = [at[3 * i], at[3 * i + 1], at[3 * i + 2]],
      c = chosen[near(p)];
    if (!c) continue;
    c.area += area[i];
    c.deep += area[i] * deepAt[i];
    for (let a = 0; a < 3; a++) c.out[a] += area[i] * out[3 * i + a];
  }
  const m = chosen.length,
    skin = { many: m, part: new Uint8Array(m), at: new Float32Array(3 * m), out: new Float32Array(3 * m), area: new Float32Array(m), deep: new Float32Array(m), firm: new Float32Array(m) };
  chosen.forEach((c, i) => {
    const l = Math.hypot(...c.out) || 1,
      deep = Math.max(THIN, c.deep / Math.max(c.area, 1e-12));
    skin.part[i] = c.part;
    skin.area[i] = c.area;
    skin.deep[i] = deep;
    skin.firm[i] = SOFT[1] + (SOFT[0] - SOFT[1]) * Math.min(1, Math.max(0, (deep - 0.01) / 0.03));
    skin.at.set(less(c.at, joint[c.part]), 3 * i);
    skin.out.set(c.out.map((v) => v / l), 3 * i);
  });
  // ---- how large each part is, for what touches the floor and the other parts ----
  const size = names.map((name, k) => {
    const all = [[], [], []];
    for (let i = 0; i < n; i++) if (part[i] === k && area[i] > 0) for (let a = 0; a < 3; a++) all[a].push(at[3 * i + a] - joint[k][a]);
    return all.map((v) => (v.sort((x, y) => x - y), [v[0], v[Math.floor(0.05 * v.length)], v[v.length >> 1], v[Math.floor(0.95 * v.length)], v.at(-1)]));
  });
  return { parts, skin, size, height: rig.height, tall: rig.tall, weight: parts.reduce((a, p) => a + p.mass, 0) };
}

/** the corners of a sole, from the ankle: heel and ball, inside and outside */
export function solesOf(body) {
  return ['foot_l', 'foot_r'].map((name) => {
    const k = body.parts.findIndex((p) => p.name === name),
      [x, y, z] = body.size[k],
      m = name.endsWith('l') ? 1 : -1,
      [a, b] = m > 0 ? [x[0], x[4]] : [x[4], x[0]],
      at = (u, v) => [a + (b - a) * u, y[0], z[0] + (z[4] - z[0]) * v];
    return { part: k, corners: [at(0.22, 0.04), at(0.72, 0.04), at(0.12, 0.97), at(0.94, 0.92)] };
  });
}

// ---- for MuJoCo ----
const f = (...v) => v.flat().map((x) => +x.toFixed(5)).join(' ');
const SOFTLY = '0.025 1';

// bars and balls that stand for each part. They lie a little below the skin, as flesh gives way
function shapes({ parts, size }) {
  const all = Object.fromEntries(parts.map((p) => [p.name, []])),
    by = (name) => size[parts.findIndex((p) => p.name === name)],
    where = (name) => parts.find((p) => p.name === name).at,
    bar = (name, a, b, r, more = SOFTLY) => all[name].push(`<geom type="capsule" fromto="${f(a, b)}" size="${f(r)}" solref="${more}" solimp="0.6 0.95 0.03"/>`),
    ball = (name, a, r, more = SOFTLY) => all[name].push(`<geom type="sphere" pos="${f(a)}" size="${f(r)}" solref="${more}" solimp="0.6 0.95 0.03"/>`);
  const hips = by('hips'),
    spine = by('spine'),
    chest = by('chest'),
    head = by('head'),
    wide = hips[0][4],
    r = 0.075;
  for (const m of [1, -1]) {
    ball('hips', [m * wide * 0.45, -0.02 - 0.035, hips[2][0] + 0.088], 0.084); // the seat
    ball('hips', [m * (wide - 0.075), 0.0, 0.01], 0.07);
    bar('spine', [m * 0.075, 0.02, -0.005], [m * 0.085, 0.16, -0.0], r - 0.004);
    ball('spine', [m * 0.075, spine[1][2], spine[2][4] - 0.066], 0.06, '0.05 1');
    bar('chest', [m * 0.06, 0.03, -0.01], [m * 0.1, 0.075, -0.012], 0.066);
  }
  ball('head', [0, (head[1][4] + 0.02) / 2 + 0.022, (head[2][0] + head[2][4]) / 2 - 0.004], (head[2][4] - head[2][0]) / 2 - 0.007, '0.012 1');
  bar('head', [0, 0.02, 0.045], [0, 0.05, 0.05], 0.045, '0.012 1');
  for (const s of 'lr') {
    const m = s === 'l' ? 1 : -1,
      to = (a, b) => less(where(`${b}_${s}`), where(`${a}_${s}`)),
      along = (v, u, extra = [0, 0, 0]) => v.map((q, i) => q * u + extra[i]);
    bar(`upper_arm_${s}`, [m * 0.03, 0, 0], along(to('upper_arm', 'forearm'), 0.95), 0.036);
    bar(`forearm_${s}`, [0, 0, 0], along(to('forearm', 'hand'), 0.95), 0.029);
    bar(`hand_${s}`, [m * 0.035, -0.006, 0.012], [m * 0.09, -0.008, 0.012], 0.017, '0.012 1');
    bar(`hand_${s}`, [m * 0.035, -0.006, -0.018], [m * 0.09, -0.008, -0.018], 0.017, '0.012 1');
    const leg = to('thigh', 'shin'),
      shin = to('shin', 'foot');
    bar(`thigh_${s}`, along(leg, 0.12, [-m * 0.01, 0, -0.01]), along(leg, 0.9), 0.066);
    bar(`shin_${s}`, [-0.03, 0, 0.004], [0.03, 0, 0.004], 0.05, '0.012 1'); // a knee rests on a patch, not on a point
    bar(`shin_${s}`, along(shin, 0.12, [0, 0, -0.012]), along(shin, 0.9, [0, 0, -0.012]), 0.041);
  }
  for (const { part, corners } of solesOf({ parts, size })) {
    const [x, y, z] = [0, 1, 2].map((a) => corners.map((c) => c[a])),
      [lx, hx, lz, hz] = [Math.min(...x), Math.max(...x), Math.min(...z), Math.max(...z)];
    all[parts[part].name].push(
      `<geom name="${parts[part].name}" type="box" pos="${f((lx + hx) / 2, y[0] + 0.022, (lz + hz) / 2)}" size="${f((hx - lx) / 2, 0.022, (hz - lz) / 2)}" solref="0.008 1" solimp="0.9 0.98 0.002" friction="0.9"/>`,
    );
  }
  return all;
}

export function worldOf(body, { step = 0.002 } = {}) {
  const { parts } = body,
    form = shapes(body),
    write = (k) => {
      const p = parts[k],
        joints =
          p.up < 0
            ? '<freejoint name="hips"/>'
            : p.ball
              ? `<joint name="${p.name}" type="ball" range="0 ${p.ball}" damping="${p.damp}" stiffness="${p.holds || 0}" armature="0.004" solreflimit="0.03 1"/>`
              : (p.hinges || []).map((r, i) => `<joint name="${p.name}${i || ''}" type="hinge" axis="${f(p.axes[i])}" range="${f(r)}" damping="${p.damp}" armature="0.003" solreflimit="0.03 1"/>`).join('');
      return `<body name="${p.name}" pos="${f(p.up < 0 ? p.at : less(p.at, parts[p.up].at))}">${joints}<inertial pos="${f(p.middle)}" mass="${f(p.mass)}" diaginertia="${f(p.inertia)}"/>${form[p.name].join('')}${parts.map((q, i) => (q.up === k ? write(i) : '')).join('')}</body>`;
    },
    touching = [
      ['spine', 'thigh_l'], ['spine', 'thigh_r'], ['chest', 'forearm_l'], ['chest', 'forearm_r'], ['hips', 'shin_l'], ['hips', 'shin_r'],
      ['spine', 'upper_arm_l'], ['spine', 'upper_arm_r'], ['hips', 'chest'], ['neck', 'upper_arm_l'], ['neck', 'upper_arm_r'], ['head', 'upper_arm_l'], ['head', 'upper_arm_r'], ['head', 'chest'], ['thigh_l', 'thigh_r'],
    ]; // prettier-ignore
  return `<mujoco><compiler angle="radian" autolimits="true" balanceinertia="true"/><option timestep="${step}" gravity="0 -9.81 0" integrator="implicitfast" iterations="12" ls_iterations="8" cone="elliptic" impratio="10"/>
<size memory="24M"/><default><geom contype="1" conaffinity="1" friction="0.75" condim="3"/></default>
<worldbody><geom name="floor" type="plane" size="0 0 1" quat="0.70710678 -0.70710678 0 0" contype="3" conaffinity="3"/>${write(0)}
<body name="cube" pos="1 1 0" gravcomp="1"><freejoint name="cube"/><geom name="cube" type="box" size="0.1 0.1 0.1" mass="5" contype="2" conaffinity="2" solref="0.01 1" friction="0.5"/></body></worldbody>
<contact>${touching.map(([a, b]) => `<exclude body1="${a}" body2="${b}"/>`).join('')}</contact></mujoco>`;
}
