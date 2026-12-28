"""The relief of muscles that pull: the groove between two of them, the edge where meat goes over into its tendon, the hollow beside a tensed calf.

These are a centimetre wide and a few millimetres deep, while the points of a skin often lie two or three centimetres apart on an arm or a leg. So
they cannot be made by moving points. They are laid on the skin as a small picture that says which way the skin leans, by its texture coordinates;
how much of it shows is a number for every point, from how hard the muscles below pull. Nothing is there as long as nobody pulls.

Each muscle just below the skin is taken as a round body: half an ellipse across, blunt at both ends, as thick as THICK of muscle_table.py says at
full pull. The skin lies on the highest of them, as a layer of fat that shows what is below it as if through a blur as wide as the layer is thick.
What is broader than a groove is left out: that is the swelling, which muscles.py does by moving the points."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from .muscle_table import THICK
from .muscles import SOON
from .shape import ABOVE, SEGMENTS, ramp

# just below the skin of arms and legs, and how much deeper than its neighbours its top lies (m)
NEAR = {"deltoid front": 0, "deltoid middle": 0, "deltoid back": 0, "biceps": 0, "brachialis": 0.003, "brachioradialis": 0, "triceps long": 0}
NEAR |= {"triceps short": 0, "pronator teres": 0.002, "wrist benders": 0, "finger benders": 0.002, "wrist stretchers": 0, "finger stretchers": 0}
NEAR |= {"tensor fasciae latae": 0, "sartorius": 0.002, "rectus femoris": 0, "vastus lateralis": 0, "vastus medialis": 0, "biceps femoris long": 0}
NEAR |= {"semitendinosus": 0, "adductor longus": 0.002, "gracilis": 0.002, "gastrocnemius inner": 0, "gastrocnemius outer": 0, "soleus": 0.003}
NEAR |= {"tibialis anterior": 0, "peroneals": 0, "toe stretchers": 0.001}
LIMBS = ("upper_arm", "forearm", "thigh", "shin")
# of the upper arm: above that there is none. The three parts of the shoulder muscle end in one point, which looks like a scar
SHOULDER = (0.45, 0.65)
# of the lower leg: below that there is none, first where it runs out on the calf, then on the shin. What lies there are tendons side by side along the
# bone, and the ends of their muscles, one below the other, would be a row of dents
CALF, SHIN = (0.42, 0.58), (0.22, 0.42)
# The belly is drawn, not worked out: its muscles are flat sheets, and what shows are the seams between them. All of this is our own estimate.
BELLY = (0.04, 0.14, 0.40, 0.50)  # of the trunk, as `up` of Shape: it comes and goes between these. Breasts have none
SEAM = (0.0016, 0.010)  # metres deep and broad: down the middle
EDGE = (0.0012, 0.013, 0.066, 0.040)  # the outer edge of the straight muscle, so far from the middle where the belly ends above and below
CROSS = (0.0005, 0.010, (0.19, 0.28, 0.37))  # the tendons across it, and where they are, as `up`
CLOTH = 0.5  # so much of all that shows on a suit, which spans over grooves
# parts of one muscle, or neighbours in one sheath: only bodybuilders have deep grooves between them, so each is taken so much broader
JOINED = {"deltoid front": 1.7, "deltoid middle": 1.7, "deltoid back": 1.7, "triceps long": 1.2, "triceps short": 1.2}
JOINED |= dict.fromkeys(("wrist benders", "finger benders", "pronator teres", "wrist stretchers", "finger stretchers", "toe stretchers"), 1.3)
FLAT = 1.6  # how much broader than thick a muscle is that nobody measured
BLUNT = 2.2  # its ends: 2 an ellipse, more is blunter
DROP = 0.35  # so much lower than the top of a muscle its tendon lies, as a part of half its thickness. The calf ends in a step, the deltoid runs out
STEP = {"deltoid front": 0.15, "deltoid middle": 0.15, "deltoid back": 0.15, "gastrocnemius inner": 0.8, "gastrocnemius outer": 0.8}
CORD = 0.006  # metres: half the breadth of a tendon
FLOOR = 0.006  # metres: grooves are filled with tissue, none is deeper than that before the fat covers it
THIN = 0.005  # metres: the skin, what holds it, and what a picture with 5 mm between its places can show, on top of the fat
WIDE = 0.018  # metres: what is broader is the swelling of the whole muscle
MORE = 1.3  # our own choice, by eye: so many times as deep as this makes them
MOST = 0.004  # metres
STEEP = 0.5  # rise in metres for each metre
TWICE = 0.02  # metres: two pieces of skin further apart than that, or than the mirror image of one, cannot share one place of the picture
SAME = 0.003  # metres: skin whose mirror image lies no further away is taken to be the same on both sides
SIDES = 3  # so many muscles at most have a say at one point


def samples(c, s, size, on):
    """every place of the picture that lies on faces with points in `on`: place in it, face, how near to the three corners"""
    rows = []
    uv = c.uv * size
    for f in np.flatnonzero(on[s.one[c.faces]].any(1)):
        t = uv[c.faces[f]]
        det = (t[1, 0] - t[0, 0]) * (t[2, 1] - t[0, 1]) - (t[2, 0] - t[0, 0]) * (t[1, 1] - t[0, 1])
        if abs(det) < 1e-9:
            continue
        lo, hi = np.floor(t.min(0) - 1).astype(int), np.ceil(t.max(0) + 1).astype(int)
        x, y = (a.ravel() for a in np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1])))
        b = ((x + 0.5 - t[0, 0]) * (t[2, 1] - t[0, 1]) - (t[2, 0] - t[0, 0]) * (y + 0.5 - t[0, 1])) / det
        d = ((t[1, 0] - t[0, 0]) * (y + 0.5 - t[0, 1]) - (x + 0.5 - t[0, 0]) * (t[1, 1] - t[0, 1])) / det
        a = 1 - b - d
        k = np.minimum(np.minimum(a, b), d) > -1e-6
        rows.append(np.stack((x[k] % size, y[k] % size, np.full(k.sum(), f), a[k], b[k], d[k]), 1))
    r = np.concatenate(rows)
    return r[:, :2].astype(int), r[:, 2].astype(int), r[:, 3:]


def shared(c, s, size, spot, face, x, second):
    """Some textures lay one piece of skin over another, mostly where a few small faces are drawn far too large. The picture can only show one of them:
    that whose faces are drawn as large as is usual for their part. second: places that come after all others. -> the order in which they come, and how
    much of each point of Shape shows what belongs elsewhere"""
    t, q = c.uv[c.faces] * size, s.file_points[s.one[c.faces]]
    (a, b), (d, e) = (t[:, 1] - t[:, 0]).T, (t[:, 2] - t[:, 0]).T
    area = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1)
    odd = np.log(np.maximum(np.abs(a * e - b * d), 1e-9) / np.maximum(area, 1e-12))
    kind = np.zeros(len(odd), int)
    for i, (_, begin, end) in enumerate(c.parts):
        odd[begin:end] -= np.median(odd[begin:end])
        kind[begin:end] = i
    # the best at each place. Up to twice as large or small is as good as any: of these the skin comes before the suit, then the larger face
    rank = np.empty(len(odd), int)
    rank[np.lexsort((-area, -kind, np.maximum(np.abs(odd), np.log(2))))] = np.arange(len(odd))
    rank = rank[face] + second * len(odd)
    order = np.lexsort((rank, spot[:, 1] * size + spot[:, 0]))
    _, first, which = np.unique((spot[:, 1] * size + spot[:, 0])[order], return_index=True, return_inverse=True)
    best = np.empty(len(x), int)
    best[order] = order[first][which]
    folded = np.c_[np.abs(x[:, 0]), x[:, 1:]]  # the right side may well lie on the left one
    lost = np.linalg.norm(folded - folded[best], axis=1) > TWICE
    many = np.bincount(face, minlength=len(c.faces))
    share = np.bincount(face, lost, len(c.faces)) / np.maximum(many, 1)
    of, area = s.one[c.faces].ravel(), np.repeat(area * (many > 0), 3)
    return rank, np.bincount(of, area * np.repeat(share, 3), len(s.points)) / np.maximum(np.bincount(of, area, len(s.points)), 1e-12)


def blurred(x, n, v, at, m, wide):
    """v of the places x as a layer as thick as `wide` shows it at the places `at` (normals m), and which way it rises there"""
    tree, out, way = cKDTree(x), np.zeros((len(at), *v.shape[1:])), np.zeros((len(at), 3))
    for i in range(0, len(at), 4000):
        j = np.arange(i, min(i + 4000, len(at)))
        near = tree.query_ball_point(at[j], 2.5 * wide[j])
        many = np.array([len(k) for k in near])
        a, b = np.repeat(np.arange(len(j)), many), np.concatenate([np.asarray(k, int) for k in near])
        d = x[b] - at[j][a]
        w = np.exp(-0.5 * (d**2).sum(1) / wide[j][a] ** 2) * np.maximum((n[b] * m[j][a]).sum(1), 0)  # not across to the other side of a gap
        all_ = np.maximum(np.bincount(a, w, len(j)), 1e-12)
        sum_ = lambda q: np.bincount(a, w * q, len(j)) / all_
        out[j] = sum_(v[b]) if v.ndim == 1 else np.stack([sum_(v[b, q]) for q in range(v.shape[1])], 1)
        if v.ndim == 1:
            way[j] = np.stack([sum_((v[b] - out[j][a]) * d[:, q]) for q in range(3)], 1) / wide[j][:, None] ** 2
    return out, way


def belly(s, x, up, fat):
    """the seams of the belly at the places x of its skin: how high it lies there, metres, and which way it rises. Alike on both sides"""
    long = s.top[1] - s.low[1]
    aside, side = np.abs(x[:, 0]) / s.scale, np.sign(x[:, 0])
    high, out, along = np.zeros(len(x)), np.zeros(len(x)), np.zeros(len(x))

    def seam(low, wide, far, slope=0.0, share=1.0, across=False):  # far: from its middle line. Fat makes it broader and flatter
        broad = np.hypot(wide, fat)
        z = -low * wide / broad * share * np.exp(-0.5 * (far / broad) ** 2)
        way = -z * far / broad**2
        high[:] += z * s.scale
        out[:] += 0 if across else way
        along[:] += way * (1 if across else slope)

    seam(*SEAM, aside)
    low, wide, above, below = EDGE
    a, _, _, e = BELLY
    seam(low, wide, aside - (below + (above - below) * (up - a) / (e - a)), slope=-(above - below) * s.scale / (e - a) / long)
    low, wide, places = CROSS
    inside = ramp(aside, 0.008, 0.022) * (1 - ramp(aside, 0.038, 0.056))
    for q in places:
        seam(low, wide, (up - q) * long / s.scale, share=inside, across=True)
    way = np.stack((out * side, along, np.zeros(len(x))), 1)
    return high, way


def tops(m, x, n, part):
    """how high the top of every muscle just below the skin lies under the places x of the skin, 0 its highest: places x muscles"""
    s = m.shape
    P, _, _ = m.ways(np.swapaxes(m.character.made, 1, 2), m.character.file_joints)
    name = np.array(SEGMENTS)
    near = {k: {k, ABOVE.get(k), *(j for j in SEGMENTS if ABOVE.get(j) == k)} for k in SEGMENTS}
    out = np.full((len(x), m.n), -np.inf)
    u = np.linspace(-0.3, 1.3, 65)  # 0 to 1 is the meat
    for i in range(m.n):
        kind = m.names[i][:-2]
        if kind not in NEAR:
            continue
        p = P[m.start[i] : m.end[i]]
        at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        lo, hi = m.meat[i] * at[-1]
        spots = lo + u * (hi - lo)
        axis = np.stack([np.interp(spots, at, p[:, k]) for k in range(3)], 1)
        parts = {name[k] for h in range(m.start[i], m.end[i]) for k in (m.a[h], m.b[h])}
        other = "_r" if m.names[i].endswith("_l") else "_l"
        on = np.flatnonzero(np.isin(name[part], [k for k in set().union(*(near[k] for k in parts)) - {None} if not k.endswith(other)]))
        d = np.linalg.norm(x[on][:, None] - axis[None], axis=2)
        k = d.argmin(1)
        far = d[np.arange(len(on)), k]
        up = ((x[on] - axis[k]) * n[on]).sum(1) / np.maximum(far, 1e-6)
        inside = (spots[k] <= at[-1] + 1e-6) & (spots[k] >= -1e-6) & (up > 0.1)
        on, k, far, up = on[inside], k[inside], far[inside], up[inside]
        if not len(on):
            continue
        # how deep it lies along its way
        deep = np.full(len(u), np.inf)
        np.minimum.at(deep, k, np.where(up > 0.6, far, np.inf))
        good = np.isfinite(deep)
        if not good.any():
            continue
        deep = np.interp(np.arange(len(u)), np.flatnonzero(good), deep[good])
        deep = np.convolve(np.pad(deep, 4, "edge"), np.ones(9) / 9, "valid")
        side = np.sqrt(np.maximum(far**2 - deep[k] ** 2, 0))
        round_ = np.sqrt(m.volume[i] / m.usual[i] / np.pi)  # if it were a round bar
        high = 0.5e-3 * THICK[kind][1] * np.sqrt(m.lean) if kind in THICK else round_ / np.sqrt(FLAT)
        broad = round_**2 / high * JOINED.get(kind, 1)
        ends = np.maximum(1 - np.abs(2 * u[k] - 1) ** BLUNT, 0) ** (1 / BLUNT)
        ridge = 1 - STEP.get(kind, DROP) * (1 - ends)
        broad = np.maximum(broad * ends, CORD)
        z = high * (ridge * np.sqrt(np.maximum(1 - (side / broad) ** 2, 0)) - 1)
        beyond = np.maximum(side - broad, 0) + np.maximum(np.maximum(-u[k], u[k] - 1), 0) * (hi - lo)
        out[on, i] = z - 0.3 * beyond - NEAR[kind] * s.scale
    return out


def relief(m, size=512):
    """m: Muscles. -> picture: size x size x 4, which way the skin leans at full pull (rise in metres for each metre, along the axes of the file) and how
    far it lies above (+) or below (-) its surroundings, metres; and points of Shape x muscles: how much of it shows with each"""
    s, c = m.shape, m.character
    limb = np.isin([SEGMENTS[k].rsplit("_", 1)[0] for k in s.own], LIMBS)
    much = (s.weights * limb[s.bones]).sum(1)
    for q in "lr":
        begin = s.joint[f"upper_arm_{q}"]
        way = s.joint[f"forearm_{q}"] - begin
        on = s.segment == SEGMENTS.index(f"upper_arm_{q}")
        much[on] *= ramp((s.points[on] - begin) @ way / (way @ way), *SHOULDER)
        begin = s.joint[f"shin_{q}"]
        way = s.joint[f"foot_{q}"] - begin
        on = np.isin(s.segment, [SEGMENTS.index(f"shin_{q}"), SEGMENTS.index(f"foot_{q}")])
        front = ramp(s.normal[on, 2], 0.0, 0.8)
        a, b = (k + front * (j - k) for k, j in zip(CALF, SHIN))
        much[on] *= 1 - ramp((s.points[on] - begin) @ way / (way @ way), a, b)
    much[np.isin(s.segment, [SEGMENTS.index(k) for k in ("spine", "chest", "neck")])] = 0  # what goes along with an arm a little, but is none
    a, b, d, e = BELLY
    front = np.isin(s.segment, [SEGMENTS.index(k) for k in ("hips", "spine", "chest")]) * ramp(s.normal[:, 2], -0.1, 0.4)
    front = front * ramp(s.up, a, b) * (1 - ramp(s.up, d, e))
    much *= 1 - front
    spot, face, near = samples(c, s, size, np.maximum(much, front) > 0.01)
    corner = s.one[c.faces[face]]
    x, n = np.einsum("nk,nka->na", near, s.file_points[corner]), np.einsum("nk,nka->na", near, s.file_normal[corner])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    # rounder than the flat faces: halfway to where the planes at the corners would have it (Boubekeur and Alexa 2008, "Phong tessellation")
    d = x[:, None] - s.file_points[corner]
    x -= 0.5 * np.einsum("nk,nka->na", near, (d * s.file_normal[corner]).sum(2)[..., None] * s.file_normal[corner])
    fat, share = (near * s.fat[corner]).sum(1), (near * much[corner]).sum(1)
    part = s.segment[corner[np.arange(len(x)), near.argmax(1)]]
    z = tops(m, x, n, part)
    top = z.max(1)
    top = FLOOR * (np.exp(np.maximum(top, -1) / FLOOR) - 1)
    # what lies close together once more, so that the wide blur is quick
    _, few = np.unique(np.floor(x / 0.005).astype(int), axis=0, return_index=True)
    # many textures lay the right side of a body on the left one. Then the picture is that of the left side, and mirrored on the right
    place, right = spot[:, 1] * size + spot[:, 0], (near * s.points[corner][..., 0]).sum(1) < 0
    mirrored = np.isin(place[right], place[~right]).mean() > 0.2
    a = np.flatnonzero(~(right & np.isin(place, place[~right]))) if mirrored else np.arange(len(x))
    rank, lost = shared(c, s, size, spot, face, x, right & mirrored)
    fine, way = blurred(x, n, top, x[a], n[a], np.hypot(fat, THIN)[a])
    broad, lean = blurred(x[few], n[few], top[few], x[a], n[a], np.full(len(a), WIDE))
    high, way = MORE * (fine - broad) * share[a], MORE * (way - lean) * share[a, None]
    on = np.flatnonzero((front > 0.5) & (np.abs(s.points[:, 0]) < 0.08 * s.scale))
    z_, way_ = belly(s, x[a], (near * s.up[corner]).sum(1)[a], float(np.median(s.fat[on])) if len(on) else 0.0)
    share_ = (near * front[corner]).sum(1)[a]
    high, way = high + z_ * share_, way + way_ * share_[:, None]
    way *= (1 / np.cosh(high / MOST) ** 2)[:, None]
    high = MOST * np.tanh(high / MOST)
    way -= n[a] * (way * n[a]).sum(1, keepdims=True)
    # a body that is the same on both sides pulls in the same way on both
    on, other = np.flatnonzero(right[a]), np.flatnonzero(~right[a])
    if len(on) and len(other):
        far, k = cKDTree(x[a][other] * [-1, 1, 1]).query(x[a][on], 4)
        near_, w = far[:, 0] < SAME, 1 / (far + 1e-4)
        w /= w.sum(1, keepdims=True)
        high[on[near_]] = (w * high[other][k]).sum(1)[near_]
        way[on[near_]] = np.einsum("nk,nka->na", w, way[other][k])[near_] * [-1, 1, 1]
    if mirrored:  # there the drawing turns the way to the side round, also where a place belongs to the right side alone
        way[right[a], 0] *= -1
    # whole numbers with a sign, -127 to 127, kept as bytes: a slope of STEEP and a height of MOST are the ends
    picture = np.zeros((size, size, 4), np.int8)
    o = np.argsort(-rank[a], kind="stable")  # the last one stays
    picture[spot[a[o], 1], spot[a[o], 0]] = np.round(127 * np.clip(np.c_[way / STEEP, high / MOST], -1, 1))[o]
    # a margin round every piece, or its edge is mixed with nothing
    full = np.zeros((size, size), bool)
    full[spot[a, 1], spot[a, 0]] = True
    for _ in range(4):
        for way_, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            new = np.roll(full, way_, axis) & ~full
            picture[new] = np.roll(picture, way_, axis)[new]
            full |= new
    picture = picture.view(np.uint8)
    # which muscles have a say at the points of the skin
    some = np.isfinite(z)
    say = np.where(some, np.exp(np.maximum(np.where(some, z, -1) - np.where(some, z, -1).max(1, keepdims=True), -0.05) / 0.002), 0)
    at = np.flatnonzero(much > 0.01)
    w = np.zeros((len(at), m.n))
    w, _ = blurred(x[few], n[few], say[few], s.file_points[at], s.file_normal[at], np.full(len(at), 0.006))
    w[w < -np.sort(-w, axis=1)[:, SIDES - 1 : SIDES]] = 0
    w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
    w[w < 0.03] = 0
    # the seams of the belly show with both halves of the straight muscle alike, whoever turns or leans to a side
    limb, middle = much[at], front[at]
    w *= (limb / np.maximum(limb + middle, 1e-9))[:, None]
    at_, both = np.flatnonzero(front > 0.01), [m.names.index(f"rectus abdominis_{q}") for q in "lr"]
    say = np.zeros((len(s.points), m.n))
    say[at] = w
    say[np.ix_(at_, both)] += 0.5 * (front[at_] / np.maximum(much[at_] + front[at_], 1e-9))[:, None]
    far, k = cKDTree(s.points * [-1, 1, 1]).query(s.points)
    swap = [m.names.index(name[:-1] + ("r" if name[-1] == "l" else "l")) for name in m.names]
    say = np.where((far < SAME)[:, None], 0.5 * (say + say[k][:, swap]), say)
    # none where the picture shows another piece of skin
    lost = np.where(far < SAME, np.maximum(lost, lost[k]), lost)
    say *= (1 - ramp(lost, 0.05, 0.3))[:, None]
    # a suit spans over grooves: less shows on it, and at its hem what lies between
    if any(name == "suit" for name, *_ in c.parts):
        on = np.zeros(len(c.faces))
        for name, begin, end in c.parts:
            on[begin:end] = name == "suit"
        corner = s.one[c.faces].ravel()
        cloth = np.bincount(corner, np.repeat(on, 3), len(s.points)) / np.maximum(np.bincount(corner, minlength=len(s.points)), 1)
        say *= (1 - (1 - CLOTH) * cloth)[:, None]
    return picture, csr_matrix(say), dict(mirrored=bool(mirrored), x=x[a], n=n[a], high=high, way=way, part=part[a], spot=spot[a], z=z[a], lost=lost)


def shown(m, say):
    """how much of the relief is to be seen at the points of Shape just now, 0 to 1. say: what `relief` gave; m: its Muscles, after a step"""
    return say @ (1 - np.exp(-m.taut / SOON))
