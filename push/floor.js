// What lies on the floor and what stands on it: outlines of places, rows of x, z
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

/** the outline round points, against the clock */
export function hull(points) {
  const p = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const turn = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]),
    half = (list) => {
      const h = [];
      for (const q of list) {
        while (h.length > 1 && turn(h.at(-2), h.at(-1), q) <= 0) h.pop();
        h.push(q);
      }
      return h.slice(0, -1);
    };
  return [...half(p), ...half(p.reverse())];
}
/** how far a place lies within the outline; below 0 outside */
export function margin(area, [x, z]) {
  if (area.length < 3) return -Math.min(...area.map((p) => Math.hypot(p[0] - x, p[1] - z)), 9);
  let least = Infinity,
    out = 0;
  area.forEach((a, i) => {
    const b = area[(i + 1) % area.length],
      d = [b[0] - a[0], b[1] - a[1]],
      l = Math.hypot(...d) || 1e-9,
      m = (d[0] * (z - a[1]) - d[1] * (x - a[0])) / l;
    least = Math.min(least, m);
    if (m < 0) {
      const u = clamp(((x - a[0]) * d[0] + (z - a[1]) * d[1]) / l ** 2, 0, 1),
        far = Math.hypot(x - a[0] - u * d[0], z - a[1] - u * d[1]);
      out = out ? Math.min(out, far) : far;
    }
  });
  return out ? -out : least;
}
/** the nearest place that lies within it, `by` from its edge */
export function inside(area, at, by = 0) {
  const n = area.length;
  if (!n) return at;
  const mid = [0, 1].map((i) => area.reduce((s, p) => s + p[i], 0) / n);
  if (n < 3) return mid;
  const small = area.map((p) => {
    const l = Math.hypot(p[0] - mid[0], p[1] - mid[1]) || 1;
    return [0, 1].map((i) => p[i] - ((p[i] - mid[i]) / l) * Math.min(by * 1.4, 0.7 * l));
  });
  if (margin(small, at) >= 0) return at;
  let best = mid,
    least = Infinity;
  small.forEach((a, i) => {
    const b = small[(i + 1) % n],
      d = [b[0] - a[0], b[1] - a[1]],
      u = clamp(((at[0] - a[0]) * d[0] + (at[1] - a[1]) * d[1]) / (d[0] ** 2 + d[1] ** 2 || 1e-12), 0, 1),
      p = [a[0] + u * d[0], a[1] + u * d[1]],
      far = Math.hypot(at[0] - p[0], at[1] - p[1]);
    if (far < least) ((least = far), (best = p));
  });
  return best;
}
