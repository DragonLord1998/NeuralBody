"""Joint torques against MuJoCo, muscles that reproduce them, lever arms, constant volume, and what the skin does."""

import mujoco
import nce
import numpy as np
from scipy.spatial.transform import Rotation

from neuralbody import movements
from neuralbody.dynamics import JOINTS, Dynamics
from neuralbody.muscle_table import THICK
from neuralbody.muscles import SLACK, Muscles
from neuralbody.shape import ABOVE, SEGMENTS, measure, volume
from people import alex, frames, heavy, run, sam, who


def chain(s):
    """the same 17 parts as a MuJoCo model with ball joints"""

    def body(k):
        i = SEGMENTS.index(k)
        at = s.joint[k] - (s.joint[ABOVE[k]] if k in ABOVE else 0)
        m, I = s.middle[i] - s.joint[k], s.inertia[i]
        joint = '<joint type="ball"/>' if k in ABOVE else "<freejoint/>"
        full = " ".join(f"{v:.9g}" for v in (I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]))
        inside = "".join(body(c) for c in SEGMENTS if ABOVE.get(c) == k)
        t = lambda v: " ".join(f"{x:.9g}" for x in v)
        return f'<body name="{k}" pos="{t(at)}">{joint}<inertial pos="{t(m)}" mass="{s.mass[i]:.9g}" fullinertia="{full}"/>{inside}</body>'

    x = f'<mujoco><compiler balanceinertia="true"/><option gravity="0 -9.81 0"/><worldbody>{body("hips")}</worldbody></mujoco>'
    return mujoco.MjModel.from_xml_string(x)


def test_torques_like_mujoco():
    c = sam()
    m = chain(measure(c))
    d, dice = mujoco.MjData(m), np.random.default_rng(3)
    size, pace, phase = dice.normal(0, 0.5, m.nv), dice.uniform(2, 7, m.nv), dice.uniform(0, 6, m.nv)

    def put(t):
        q = d.qpos.copy()
        q[:] = m.qpos0
        q[1] += 1.5  # far above the floor
        mujoco.mj_integratePos(m, q, size * np.sin(pace * t + phase), 1.0)
        return q

    own, h = Dynamics(c, soft=0), 2e-4
    own.aside[:] = 0  # turn about the bones themselves, as MuJoCo does here
    ids = [m.body(k).id for k in SEGMENTS]
    for t in (0.3, 1.1):
        own.clear()
        q = [put(t + k * h) for k in (-2, -1, 0, 1)]
        turns, places = np.tile(np.eye(3), (len(c.parent), 1, 1)), np.zeros((len(c.parent), 3))
        for p in q:
            d.qpos[:] = p
            mujoco.mj_kinematics(m, d)
            turns[own.bone], places[own.bone] = d.xmat[ids].reshape(-1, 3, 3), d.xpos[ids]
            got = own.step(turns, places, h)
        v = [np.zeros(m.nv), np.zeros(m.nv)]
        for a, b, o in ((q[1], q[2], 0), (q[2], q[3], 1)):
            mujoco.mj_differentiatePos(m, v[o], h, a, b)
        d.qpos[:], d.qvel[:], d.qacc[:] = q[2], (v[0] + v[1]) / 2, (v[1] - v[0]) / h
        mujoco.mj_inverse(m, d)
        turn = d.xmat[ids].reshape(-1, 3, 3)
        want = np.array([turn[SEGMENTS.index(j)] @ d.qfrc_inverse[m.body(j).dofadr[0] :][:3] for j in JOINTS])
        worst = np.abs(got - want).max()
        print(f"largest torque {np.abs(want).max():.1f} Nm, largest difference {worst:.3f} Nm")
        assert np.abs(want).max() > 20 and worst < 0.01 * np.abs(want).max()


def test_muscles_make_the_torques():
    for c in (sam(), heavy(), alex()):
        m = Muscles(c)
        for name, most in (("stand", 0.3), ("squats", 1.0), ("curls", 0.3), ("twists", 1.0), ("bends", 1.5), ("walk", 1.5)):
            if c is not sam() and name not in ("squats", "walk"):
                continue  # the hard ones are enough for the other bodies
            m.dynamics.clear()
            left, need, skin = [], [], []
            for k, (turns, places) in enumerate(frames(c, movements.ALL[name](c, 2.0))):
                m.step(turns, places, 1 / 60)
                if k > 20:
                    left.append(np.abs(m.made - m.torque).max()), need.append(np.abs(m.torque).max()), skin.append([m.lift.min(), m.lift.max()])
            left, skin = np.array(left), 1000 * np.array(skin)
            print(
                f"{who(c)} {name}: up to {max(need):.0f} Nm, not made by the muscles: {np.percentile(left, 90):.2f} Nm (nine of ten moments), "
                f"worst {left.max():.1f}; skin {skin.min():.1f} to {skin.max():.1f} mm"
            )
            assert np.percentile(left, 90) < max(most, 0.03 * max(need))
            assert -8 <= skin.min() and skin.max() <= 25  # muscles at most 15 mm; the thin lines of tendons come on top


PLACES = dict(seat=("gluteus maximus",), back=("back", "multifidus"), thighs=("semimem", "semiten", "biceps fem", "adductor", "rectus fem", "vastus"))


def test_who_rests_needs_no_muscles():
    """a chair, a bed or the back of a sofa carries what lies on it, and nobody has to say that it is there"""
    for c in (sam(), heavy(), alex()):
        for name, motion in (("sits", movements.sit(c, 3.0)), ("leans back", movements.sit(c, 3.0, back=0.4)), ("lies", movements.lie(c, 3.0))):
            new, feet, told, seen = Muscles(c), Muscles(c), Muscles(c), []
            parts = SEGMENTS if name == "lies" else ("hips", *(f"{k}_{q}" for k in ("thigh", "shin", "foot") for q in "lr"))
            for turns, places in frames(c, motion, 30):
                new.step(turns, places, 1 / 30), feet.step(turns, places, 1 / 30, rests=()), told.step(turns, places, 1 / 30, rests=parts)
            for m in (feet, new, told):
                seen.append({k: max(m.active[i] for i, n in enumerate(m.names) if n.startswith(v)) for k, v in PLACES.items()})
            of = ", ".join(f"{k} {100 * seen[0][k]:.0f} before, {100 * seen[1][k]:.0f} now" for k in PLACES)
            print(f"{who(c)} {name}: {of} (% of what the most tensed muscle there has)")
            d = new.dynamics
            assert d.rests > 0.99 and max(seen[1]["seat"], seen[1]["thighs"], seen[2]["seat"], seen[2]["thighs"]) < 0.08
            assert seen[1]["back"] < (0.3 if name == "sits" else 0.1)
            assert abs(d.carried.sum() / (9.81 * d.mass.sum()) - 1) < 0.02, "what lies under the body carries all of it"


def test_who_moves_is_carried_by_the_feet():
    """nothing changes for those who stand, squat, jump, walk or run; and whoever gets up stands on the feet at once"""
    for c in (sam(), alex()):
        for name in ("stand", "squats", "jumps", "walk", "run"):
            d, feet = Dynamics(c), Dynamics(c)
            for turns, places in frames(c, movements.ALL[name](c, 4.0), 30):
                assert np.array_equal(d.step(turns, places, 1 / 30), feet.step(turns, places, 1 / 30, rests=())), name
        d = Dynamics(c)
        for turns, places in frames(c, movements.sit(c, 2.0), 30):
            d.step(turns, places, 1 / 30)
        seconds, steps = 0, frames(c, movements.stand(c, 2.0), 30)
        while d.rests:
            d.step(*next(steps), 1 / 30)
            seconds += 1 / 30
        assert seconds < 1


def test_standing_shows_nothing():
    """whoever stands relaxed looks as they were made, also while an engine lets them stand; whoever squats does not"""
    for c in (sam(), alex()):
        m, e = Muscles(c), nce.Engine(c)
        most = 0
        for _ in range(60):
            e.step(1 / 30)
            m.step(e.turns, e.places, 1 / 30)
            most = max(most, np.abs(m.lift).max())
        m.clear()
        still = max(np.abs(m.step(*f, 1 / 30)).max() for f in frames(c, movements.stand(c, 1.0), 30))
        m.clear()
        squat = max(np.abs(m.step(*f, 1 / 30)).max() for f in frames(c, movements.squats(c, 2.0), 15))
        print(f"{who(c)}: the skin moves by {1000 * still:.2f} mm standing, {1000 * most:.2f} standing in the engine, {1000 * squat:.1f} in a squat")
        assert still == 0 and most < 0.2e-3 and squat > 5e-3


def test_a_cut_is_no_effort():
    """whoever stands three metres further on in the next picture has not leapt there"""
    for c in (sam(), alex()):
        m, stand = Muscles(c), list(frames(c, movements.stand(c, 1.0), 30))
        for turns, places in stand:
            m.step(turns, places, 1 / 30)
        most = [np.abs(m.step(turns, places + [3, 0, 0], 1 / 30)).max() for turns, places in stand]
        print(f"{who(c)}: {1000 * max(most):.2f} mm after a cut, {m.active.max():.2f} tensed at most")
        assert max(most) == 0


def test_hard_breathing():
    """neck and belly help to breathe; the others only hold against them, on both skeletons (Alex bends its chest much higher up than Sam)"""
    for c in (sam(), alex()):
        turns, places = next(frames(c, movements.stand(c)))
        for helpers in (
            {"sternocleidomastoid": 0.4, "scalenes": 0.5, "trapezius": 0.2},
            {"external oblique": 0.3, "internal oblique": 0.4, "rectus abdominis": 0.2},
        ):
            m = Muscles(c)
            for _ in range(40):
                m.step(turns, places, 1 / 30, extra=helpers)
            i = m.active.argmax()
            print(f"{who(c)}, {next(iter(helpers))} and others help: {m.names[i]} is tensed most, {100 * m.active[i]:.0f} %")
            assert np.abs(m.made - m.torque).max() < 0.5 and m.active.max() < 0.95


def test_lever_arms():
    """in the ranges that measurements on people give"""
    c = sam()
    m = Muscles(c)
    m.step(*next(frames(c, movements.stand(c))), 1 / 60)
    from neuralbody.muscles import WAYS

    def lever(muscle, joint, axis):
        way = next(i for i, (j, _, a) in enumerate(WAYS) if j == joint and abs(a[axis]) > 0.9)
        return 100 * m.levers[way, m.names.index(muscle)]

    assert 2.5 < abs(lever("biceps_l", "forearm_l", 1)) < 5
    assert 3.5 < abs(lever("soleus_l", "foot_l", 0)) < 6
    assert 3 < abs(lever("vastus lateralis_l", "shin_l", 0)) < 5.5
    assert 4 < abs(lever("back long_l", "spine", 0)) < 8
    # McCullough et al. 2011 measured 53 mm for the Achilles tendon and 31 mm for the peroneus longus, which tips the foot outwards
    assert 2.5 < abs(lever("peroneals_l", "foot_l", 2)) < 3.5


def test_volume_stays():
    c = sam()
    m = Muscles(c)
    i = m.names.index("biceps_l")
    from neuralbody.muscles import WAYS

    elbow = [k for k, (j, _, _) in enumerate(WAYS) if j == "forearm_l"][0]
    seen, lever = [], []
    for turns, places in frames(c, movements.curls(c, 2.0)):
        m.step(turns, places, 1 / 60)
        p, f = m.mesh(i)
        seen.append((volume(p, f), m.length[i], m.area()[0][i]))
        lever.append(100 * m.levers[elbow, i])
    print(f"lever of the biceps through the whole curl: {min(lever):.1f} to {max(lever):.1f} cm")
    assert min(lever) > 1.5, "a biceps never stretches the arm"
    v, long, thick = np.array(seen).T
    print(f"biceps {1e6 * v.mean():.0f} ml, changes {100 * np.ptp(v) / v.mean():.2f} %, length {100 * long.min():.1f} to {100 * long.max():.1f} cm")
    assert np.ptp(v) / v.mean() < 0.02 and np.ptp(long) > 0.05
    assert np.corrcoef(long, thick)[0, 1] < -0.95, "shorter is thicker"


def test_as_thick_as_in_people():
    """a muscle that is tensed while its joint stays where it is gets rounder, as ultrasound shows it, and the skin above shows most of that"""
    turn = lambda a, k: Rotation.from_rotvec(np.radians(a) * np.eye(3)[k]).as_matrix()
    arms = lambda m, bent: {f"{r}_{q}": turn(-bent * (r != "upper_arm"), 0) @ m.hang(q) for q in "lr" for r in ("upper_arm", "forearm", "hand")}
    for c in (sam(), alex()):
        m = Muscles(c)
        s, x = m.shape, m.shape.file_points
        joint = lambda r: c.file_joints[c.roles[r]]

        def look(bent, tensed):
            turns = nce.motion.spread(c, arms(m, bent))
            _, _, line = m.ways(turns, c.places(turns))
            tight = np.array([float(k in tensed) for k in m.names])
            m.pull, m.taut = tight * m.strong, np.maximum(tight - m.calm - SLACK, 0)
            m.length = m.short(line, tight)
            return m.skin().copy()

        rises = []
        for group in ("gastrocnemius outer", "soleus"), ("rectus femoris",), ("biceps femoris long",), ("gluteus maximus upper",):
            tensed = [f"{k}_l" for k in group]
            up = 1000 * (look(0, tensed) - look(0, ()))
            grows = max(np.subtract(*THICK[k][::-1]) for k in group)
            rises.append(f"{group[0]} {grows:.1f} mm, the skin {up.max():.1f}, beside it {up.min():.1f}")
            assert 0.45 * grows < up.max() < 1.3 * grows and up.min() > -0.5 * up.max(), rises[-1]
        # around the arm, where it gets thickest: from hanging loosely to bent and tensed
        a, b = joint("upper_arm_l"), joint("forearm_l")
        faces = s.faces[np.isin(s.segment[s.faces], [SEGMENTS.index("upper_arm_l"), SEGMENTS.index("forearm_l")]).all(1)]
        both = [
            x + s.file_normal * h[:, None]
            for h in (look(0, ()), look(90, [f"{k}_l" for k in ("biceps", "brachialis", "triceps long", "triceps short")]))
        ]
        more = [100 * (round_it(both[1], faces, a + t * (b - a), b - a) - round_it(both[0], faces, a + t * (b - a), b - a)) for t in (0.5, 0.6, 0.7)]
        print(f"{who(c)}: " + "; ".join(rises) + f"; round the upper arm {max(more):.1f} cm")
        # Petri et al. 2024: 0.9 and 2.5 cm in 175 women and 188 men, 1.6 and 3.5 cm in those who play football for a living
        assert 0.7 < max(more) < 3.5
        gone = (s.area @ m.round) / np.maximum(s.area @ abs(m.round), 1e-12)
        assert np.abs(gone).max() < 0.02, "it gets rounder, not bigger"


def test_nothing_rises_in_a_bent_elbow():
    """on the inside of a bent elbow skin lies on skin. A biceps that pulls draws its meat away from there, which once left a dent"""
    turn = lambda a: Rotation.from_rotvec([np.radians(a), 0, 0]).as_matrix()
    for c in (sam(), alex()):
        m = Muscles(c)
        s, inside = m.shape, m.fold[:, 0] > 0.8
        assert m.bends[0][0] == "forearm_l" and inside.sum() > 10
        said = []
        for bent in (0, 30, 100):
            turns = nce.motion.spread(
                c, {f"{r}_{q}": turn(-bent * (r != "upper_arm")) @ m.hang(q) for q in "lr" for r in ("upper_arm", "forearm", "hand")}
            )
            m.clear()
            for _ in range(40):
                up = m.step(turns, c.places(turns), 1 / 30, effort={"upper_arm_l": 1, "forearm_l": 1})
            arm = s.segment == SEGMENTS.index("upper_arm_l")
            said.append((m.folded[0], 1000 * np.abs(up[inside]).max(), 1000 * up[arm].max()))
        print(
            f"{who(c)}: "
            + "; ".join(f"bent by {b} degrees the skin inside moves {i:.1f} mm, on the arm {a:.1f}" for b, (_, i, a) in zip((0, 30, 100), said))
        )
        assert said[0][0] == said[1][0] == 0 and said[2][0] > 0.95, "only where it is bent far"
        assert said[2][1] < 1 and said[2][2] > 2


def round_it(points, faces, at, way):
    """how far it is round a closed skin where a plane cuts it"""
    s = ((points - at) @ way)[faces]
    ends = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        hit = (s[:, i] < 0) != (s[:, j] < 0)
        t = s[:, i] / np.where(hit, s[:, i] - s[:, j], 1)
        ends.append(np.where(hit[:, None], points[faces[:, i]] + t[:, None] * (points[faces[:, j]] - points[faces[:, i]]), np.nan))
    ends = np.array(ends)[:, np.isfinite(ends).any(2).sum(0) == 2]
    return float(np.linalg.norm(np.nanmax(ends, 0) - np.nanmin(ends, 0), axis=1).sum())


def test_fat_hides_muscles():
    lift = []
    for c in (sam(), heavy(), alex()):
        m = Muscles(c)
        s, on = m.shape, None
        now = m.area()[0] * 0 + m.area()[1] * 1.3  # every muscle 30 % thicker
        m.length = m.volume / now
        up = m.skin()
        on = s.segment == SEGMENTS.index("thigh_l")
        lift.append((float(np.percentile(up[on], 95) / s.scale), float(np.median(s.fat[on]))))
    for up, fat in lift:
        print(f"a thigh with 30 % thicker muscles under {1000 * fat:.0f} mm of fat rises {1000 * up:.1f} mm")
    assert lift[1][1] > lift[0][1] and lift[1][0] < 1.15 * lift[0][0]


def test_activation_rises_faster_than_it_falls():
    from neuralbody.muscles import FALL, RISE

    assert RISE < FALL


if __name__ == "__main__":
    run(globals())
