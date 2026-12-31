// The page with the slow simulation in a real browser: node tests/chest_page.mjs [phone,sideways,tablet,desk] [folder for pictures]
// NeuralShaders beside this folder
import { visit } from '../../NeuralShaders/show/visit.mjs';

await visit('NeuralBody/chest', (process.argv[2] || 'phone,desk').split(','), async (page, check) => {
  // the most forward place of the breasts beside the chest, in metres
  const most = (name, time, shapes) => page.evaluate(([n, t, k]) => { const { film } = demo, m = film.moves.find((q) => q.name === n), a = film.at(m, t, k); let z = -9; for (let i = 2; i < a.length; i += 6) z = Math.max(z, a[i]); return z; }, [name, time, shapes]),
    glass = await page.evaluate(() => demo.film.glass);
  check('the glass holds the flesh back', (await most('press', 2.5)) < glass + 0.001, `${((glass - (await most('press', 2.5))) * 1000).toFixed(1)} mm in front of it`);
  check('without the shapes the body would go through it', (await most('press', 2.5, 0)) > glass + 0.03);
  const ms = await page.evaluate(() => { const t = performance.now(); for (let i = 0; i < 50; i++) demo.film.at(demo.film.moves[5], i / 20); return (performance.now() - t) / 50; });
  check('mixing them is quick', ms < 12, `${ms.toFixed(1)} ms a picture`);
  for (const [name, text] of [['arms', 'Arms'], ['twist', 'Twist'], ['run', 'Run'], ['hop', 'Hop'], ['lean', 'Lean']]) {
    await page.locator('#deck button', { hasText: new RegExp(`^${text}$`) }).click();
    check(`${text} plays`, await page.waitForFunction((n) => demo.set.move.name === n && demo.set.time > 0.1, name, { timeout: 8000 }).then(() => true, () => false));
  }
  // belly, seat and thighs
  await page.locator('#deck button', { hasText: /^Belly, seat, thighs$/ }).click();
  check('belly, seat and thighs come', await page.waitForFunction(() => demo.set.low && demo.set.time > 0.1, null, { timeout: 30000 }).then(() => true, () => false));
  const rests = await page.evaluate(() => { const { film } = demo.low, m = film.moves.find((q) => q.seat.length), a = film.at(m, 3.2); let y = 9; for (let i = 0; i < a.length; i += 6) if (a[i + 2] < m.seat[1] - 0.05) y = Math.min(y, a[i + 1]); return 1000 * (y - m.seat[0]); });
  check('whoever sits lies on the seat, not in it', rests > -1 && rests < 4, `${rests.toFixed(1)} mm above it`);
  for (const text of ['Jog', 'Jump', 'Squat', 'Sit', 'Walk']) {
    await page.locator('#deck button', { hasText: new RegExp(`^${text}$`) }).click();
    check(`${text} plays`, await page.waitForFunction(() => demo.set.time > 0.1, null, { timeout: 8000 }).then(() => true, () => false));
  }
  // the networks, on their own through movements they never saw: how far off, against how far the skin moves
  const off = (which) => page.evaluate((low) => {
    const net = low ? demo.low.net : demo.net, K = net.shapes, B = 12 * net.many, G = net.groups, T = 3 * net.places.length;
    let miss = 0, all = 0;
    for (const m of net.moves) {
      const f = net.flesh(), bones = (i) => Array.from(m.bones.subarray(B * i, B * i + B));
      f.begin(bones(0), m.truth.subarray(0, K));
      for (let i = 1; i < m.steps; i++) {
        f.step(bones(i), m.pull.subarray(G * i, G * i + G), m.force && m.force.subarray(T * i, T * i + T)); // what pushed there, too
        for (let k = 0; k < K; k++) ((miss += (f.now[k] - m.truth[K * i + k]) ** 2), (all += (m.truth[K * i + k] - m.truth[k]) ** 2));
      }
    }
    return Math.sqrt(miss / all);
  }, which === 'low');
  for (const part of ['chest', 'low']) { const e = await off(part); check(`${part}: the network keeps to the simulation`, e < 0.3, `${(100 * e).toFixed(0)} % off`); }
  await page.locator('#deck button', { hasText: /^Learned$/ }).last().click();
  await page.locator('#deck button', { hasText: /^Low drawer$/ }).last().click();
  check('the learned belly, seat and thighs play', await page.waitForFunction(() => demo.low.by === 'net' && demo.low.own.name === 'drawer_low' && demo.set.step > 5, null, { timeout: 8000 }).then(() => true, () => false));
  await page.locator('#deck button', { hasText: /^Simulated$/ }).last().click();
  await page.locator('#deck button', { hasText: /^Chest$/ }).click();
  await page.locator('#deck button', { hasText: /^Glass$/ }).click();
}, process.argv[3]);
