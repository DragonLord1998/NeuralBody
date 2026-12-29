// One world: Alex, the floor and the cube. Bones, joints and what touches are worked out by MuJoCo (lib/), 500 times a second; the muscles (force.js) pull,
// the brain (brain.js) says 125 times a second what they should do, and the cube presses the flesh as deep as the flesh is soft there.
//
//   const world = await createWorld({ d, body });
//   world.hand = { at: [x, y, z], force: 150 };      // where the hand that leads the cube wants it, and how hard it can push at most (N); null: nobody holds it
//   world.cube({ size: 0.2, mass: 5 });
//   world.step(1 / 60); world.q, world.force.active, world.touch
import loadMujoco from './lib/mujoco.js';
import { solesOf, worldOf } from './body.js';
import { Brain } from './brain.js';
import { Force } from './force.js';
import { cross, Model } from './model.js';

const STEP = 0.002,
  PULL = 2, // steps from one look at the muscles to the next
  THINK = 4, // and of the brain
  FULL = 0.72, // part of its depth that flesh can be pressed in, then there is bone
  SLOWS = 2.5, // s/m: flesh that is pressed fast holds against it
  RUB = 0.55,
  FAST = 9; // m/s: faster nobody throws it here

async function fetched(url) {
  const answer = await fetch(url);
  if (!answer.ok) throw Error(`${url}: ${answer.status}`);
  return answer.arrayBuffer();
}

export async function createWorld({ d, body, wasm, habits, up }) {
  const mj = await loadMujoco(wasm ? { wasmBinary: await fetched(wasm) } : {});
  return new World(mj, d, body, habits, up);
}

export class World {
  constructor(mj, d, body, habits, up) {
    this.mj = mj;
    this.body = body;
    this.model = new Model(body);
    this.m = mj.MjModel.from_xml_string(worldOf(body, { step: STEP }));
    this.data = new mj.MjData(this.m);
    this.nv = this.model.nv;
    this.nq = this.model.nq;
    this.force = new Force(d, this.model);
    this.torque = new Float64Array(this.nv);
    this.shove = new Float64Array(this.nv); // Ns since the brain has looked last
    [this.J, this.T] = [0, 1].map(() => new Float64Array(3 * this.nv));
    this.rows = this.model.order.map((r) => r.part); // body 1 + i of MuJoCo is this part
    this.id = new Int32Array(this.rows.length);
    this.rows.forEach((p, i) => (this.id[p] = i + 1));
    this.box = this.rows.length + 1;
    this.brain = new Brain(body, solesOf(body), habits, up, (q) => this.settle(q));
    this.hand = null;
    this.push = null;
    this.size = 0.2;
    this.mass = 5;
    this.many = 0;
    this.time = 0;
    this.flies = 0; // seconds that a thrown cube is still left alone
    this.touch = { force: 0, part: -1, deep: 0, at: [0, 0, 0] };
    this.reach = body.parts.map((_, k) => {
      let far = 0;
      for (let i = 0; i < body.skin.many; i++) if (body.skin.part[i] === k) far = Math.max(far, Math.hypot(...body.skin.at.subarray(3 * i, 3 * i + 3)));
      return far;
    });
    this.reset();
  }

  /** standing, at rest; or as q says */
  reset(q = this.brain.standing()) {
    const { mj, m, data } = this;
    mj.mj_resetData(m, data);
    data.qpos.set(q.subarray(0, this.nq), 0);
    data.qpos.set([0.75, 1.15, 0, 1, 0, 0, 0], this.nq);
    data.qvel.fill(0);
    this.cube({});
    mj.mj_forward(m, data);
    this.force.reset();
    this.brain.reset();
    this.shove.fill(0);
    this.many = 0;
    this.flies = 0;
  }

  /** size: metres of an edge; mass: kg */
  cube({ size = this.size, mass = this.mass }) {
    Object.assign(this, { size, mass });
    const { m, box } = this,
      g = m.ngeom - 1,
      I = (mass * size * size) / 6;
    m.geom_size.set([size / 2, size / 2, size / 2], 3 * g);
    m.geom_rbound[g] = (size / 2) * Math.sqrt(3);
    m.geom_aabb.set([0, 0, 0, size / 2, size / 2, size / 2], 6 * g);
    m.body_mass[box] = mass;
    m.body_inertia.set([I, I, I], 3 * box);
    this.mj.mj_setConst(m, this.spare ??= new this.mj.MjData(m));
  }

  /** thrown at the chest from where it is, as fast as this force gets it over half a metre */
  toss(force) {
    const { data, nq, nv, model, brain, mass } = this,
      to = model.at.subarray(3 * brain.index.chest, 3 * brain.index.chest + 3),
      way = [0, 1, 2].map((i) => to[i] - data.qpos[nq + i] + (i === 1 ? 0.03 : 0)),
      l = Math.hypot(...way) || 1,
      v = Math.min(FAST, Math.sqrt((2 * force * 0.5) / mass));
    data.qvel.set(way.map((w) => (w / l) * v), nv);
    this.flies = Math.min(1.2, l / v + 0.25);
  }

  get q() {
    return this.data.qpos;
  }

  step(seconds) {
    const { mj, m, data, model, force, brain, torque } = this;
    for (let left = Math.round(seconds / STEP); left > 0; left--) {
      if (this.many % PULL === 0) {
        model.set(data.qpos, data.qvel);
        force.step(PULL * STEP, torque);
        if (this.many % THINK === 0) {
          const want = brain.think(THINK * STEP, data.qpos, data.qvel, this.shove, force.limits(), this.floor());
          this.shove.fill(0);
          force.command(want, THINK * STEP, brain.stiff);
        }
      }
      const applied = data.qfrc_applied;
      for (let i = 6; i < this.nv; i++) applied[i] = torque[i];
      this.press();
      mj.mj_step(m, data);
      this.many++;
      this.time += STEP;
    }
  }

  // The cube in the hand, and the cube in the flesh
  press() {
    const { data, body, id, box, nq, nv, hand, mass, model } = this,
      { skin } = body,
      { xpos, xmat, xipos, xfrc_applied: out, qpos, qvel } = data,
      half = this.size / 2,
      c = [qpos[nq], qpos[nq + 1], qpos[nq + 2]],
      vel = [qvel[nv], qvel[nv + 1], qvel[nv + 2]],
      B = xmat.slice(9 * box, 9 * box + 9),
      w = [0, 1, 2].map((i) => B[3 * i] * qvel[nv + 3] + B[3 * i + 1] * qvel[nv + 4] + B[3 * i + 2] * qvel[nv + 5]),
      F = [0, 0, 0],
      T = [0, 0, 0];
    out.fill(0);
    if (this.push) {
      const { part, force: f } = this.push; // N on the middle of a part, for tests
      out.set([...f, 0, 0, 0], 6 * id[part]);
      this.shoved(part, f, [0, 0, 0]);
    }
    if (this.flies > 0) this.flies -= STEP;
    else if (hand) {
      const k = Math.max(mass * 180, hand.force / 0.2),
        e = [0, 1, 2].map((i) => k * (hand.at[i] - c[i]) - 1.8 * Math.sqrt(k * mass) * (vel[i] - (hand.speed?.[i] || 0))),
        l = Math.hypot(...e),
        s = Math.min(1, hand.force / Math.max(l, 1e-9));
      for (let i = 0; i < 3; i++) F[i] += s * e[i];
      // it holds the cube upright, but not firmly
      const I = (mass * this.size ** 2) / 6;
      const lean = [0, 0, 0];
      for (let a = 0; a < 3; a++) {
        const x = cross([B[a], B[3 + a], B[6 + a]], [+(a === 0), +(a === 1), +(a === 2)]);
        for (let i = 0; i < 3; i++) lean[i] += x[i];
      }
      for (let i = 0; i < 3; i++) T[i] += I * (120 * lean[i] - 14 * w[i]);
    }
    let [all, deepest, where, most] = [0, 0, -1, 0];
    const spot = [0, 0, 0],
      far = half * Math.sqrt(3);
    for (let k = 0; k < id.length; k++) {
      const b = id[k];
      if (Math.hypot(xpos[3 * b] - c[0], xpos[3 * b + 1] - c[1], xpos[3 * b + 2] - c[2]) > this.reach[k] + far) continue;
      const R = xmat.subarray(9 * b, 9 * b + 9),
        f = [0, 0, 0],
        t = [0, 0, 0],
        vk = [model.vj[3 * k], model.vj[3 * k + 1], model.vj[3 * k + 2]],
        wk = [model.w[3 * k], model.w[3 * k + 1], model.w[3 * k + 2]];
      let on = 0;
      for (let i = 0; i < skin.many; i++) {
        if (skin.part[i] !== k) continue;
        const [a0, a1, a2] = [skin.at[3 * i], skin.at[3 * i + 1], skin.at[3 * i + 2]],
          rx = R[0] * a0 + R[1] * a1 + R[2] * a2,
          ry = R[3] * a0 + R[4] * a1 + R[5] * a2,
          rz = R[6] * a0 + R[7] * a1 + R[8] * a2,
          x = xpos[3 * b] + rx - c[0],
          y = xpos[3 * b + 1] + ry - c[1],
          z = xpos[3 * b + 2] + rz - c[2],
          l0 = B[0] * x + B[3] * y + B[6] * z,
          l1 = B[1] * x + B[4] * y + B[7] * z,
          l2 = B[2] * x + B[5] * y + B[8] * z;
        if (Math.abs(l0) >= half || Math.abs(l1) >= half || Math.abs(l2) >= half) continue;
        // out of which side of the cube: the nearest one that the skin looks at
        const n = [0, 1, 2].map((q) => R[3 * q] * skin.out[3 * i] + R[3 * q + 1] * skin.out[3 * i + 1] + R[3 * q + 2] * skin.out[3 * i + 2]);
        let [axis, sign, deep, faces] = [-1, 0, Infinity, 0];
        const l = [l0, l1, l2];
        for (let q = 0; q < 3; q++)
          for (const s of [1, -1]) {
            const cos = -s * (B[q] * n[0] + B[3 + q] * n[1] + B[6 + q] * n[2]),
              away = half - s * l[q];
            if (cos > 0.15 && away / Math.min(1, cos + 0.3) < deep) ((deep = away / Math.min(1, cos + 0.3)), (axis = q), (sign = s), (faces = cos));
          }
        if (axis < 0) continue;
        deep = half - sign * l[axis];
        const u = [sign * B[axis], sign * B[3 + axis], sign * B[6 + axis]],
          thick = skin.deep[i],
          e = deep / thick,
          s = e < FULL * 0.9 ? e / (1 - e / FULL) : 9 * FULL + 100 * (e - FULL * 0.9), // softly at first, then bone comes near
          va = [vk[0] + wk[1] * rz - wk[2] * ry, vk[1] + wk[2] * rx - wk[0] * rz, vk[2] + wk[0] * ry - wk[1] * rx],
          vb = [vel[0] + w[1] * z - w[2] * y, vel[1] + w[2] * x - w[0] * z, vel[2] + w[0] * y - w[1] * x],
          rel = [vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]],
          fast = rel[0] * u[0] + rel[1] * u[1] + rel[2] * u[2],
          p = skin.firm[i] * s * skin.area[i] * faces * Math.max(0, Math.min(3, 1 + SLOWS * fast));
        const slip = rel.map((v, q) => v - fast * u[q]),
          slides = Math.hypot(...slip),
          rub = (RUB * p) / Math.max(slides, 0.05),
          g = [0, 1, 2].map((q) => p * u[q] + rub * slip[q]);
        for (let q = 0; q < 3; q++) ((f[q] += g[q]), (F[q] -= g[q]), (spot[q] += p * (c[q] + [x, y, z][q])));
        const m = cross([xpos[3 * b] + rx - xipos[3 * b], xpos[3 * b + 1] + ry - xipos[3 * b + 1], xpos[3 * b + 2] + rz - xipos[3 * b + 2]], g),
          o = cross([x, y, z], g);
        for (let q = 0; q < 3; q++) ((t[q] += m[q]), (T[q] -= o[q]));
        on += p;
        deepest = Math.max(deepest, deep);
      }
      if (!on) continue;
      for (let q = 0; q < 3; q++) ((out[6 * b + q] += f[q]), (out[6 * b + 3 + q] += t[q]));
      this.shoved(k, f, t);
      all += on;
      if (on > most) ((most = on), (where = k));
    }
    out.set([...F, ...T], 6 * box);
    this.touch.force += 0.2 * (all - this.touch.force);
    this.touch.deep = deepest;
    this.touch.part = where;
    if (all) this.touch.at = spot.map((v) => v / all);
  }

  // what a force and a turn on the middle of a part do to every way of moving
  shoved(k, f, t) {
    const { model, J, T, nv, shove, data, id } = this,
      b = 3 * id[k];
    model.jac(k, [data.xipos[b], data.xipos[b + 1], data.xipos[b + 2]], J, T);
    for (let i = 0; i < nv; i++) shove[i] += STEP * (J[i] * f[0] + J[nv + i] * f[1] + J[2 * nv + i] * f[2] + T[i] * t[0] + T[nv + i] * t[1] + T[2 * nv + i] * t[2]);
  }

  /** where the body touches the floor: [{ part, at }] */
  floor(near = 0.003) {
    const { data, m, rows } = this,
      on = [],
      all = data.contact;
    for (let i = 0; i < data.ncon; i++) {
      const c = all.get(i),
        k = m.geom_bodyid[c.geom1 || c.geom2] - 1;
      if ((c.geom1 === 0 || c.geom2 === 0) && k >= 0 && k < rows.length && c.dist < near) on.push({ part: rows[k], at: [...c.pos], deep: -c.dist });
      c.delete?.();
    }
    all.delete?.();
    return on;
  }

  // a pose, moved up or down until it just lies on the floor
  settle(q) {
    const { mj, m, data } = this;
    data.qpos.set(q, 0);
    data.qpos.set([9, 9, 9, 1, 0, 0, 0], this.nq);
    data.qpos[1] -= 0.12;
    mj.mj_forward(m, data);
    q[1] += Math.max(0, ...this.floor().map((c) => c.deep)) - 0.12 - 0.006;
    return q;
  }
}
