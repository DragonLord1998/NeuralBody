// The page with the cube in a real browser: node tests/push_page.mjs [phone,sideways,tablet,desk] [folder for pictures]
// NeuralShaders, NeuralMotion and NeuralCharacterEngine beside this folder
import { visit } from '../../NeuralShaders/show/visit.mjs';

await visit('NeuralBody/push', (process.argv[2] || 'phone,desk').split(','), async (page, check, size) => {
  const slide = (name, value) => page.getByLabel(name, { exact: true }).evaluate((e, v) => ((e.value = v), e.dispatchEvent(new Event('input'))), value),
    press = (name) => page.locator('#deck button:visible', { hasText: new RegExp(`^${name}$`) }).first().click(),
    state = () => page.evaluate(() => ({ time: demo.now.time, cube: [...demo.now.q.slice(demo.now.nq, demo.now.nq + 3)], high: demo.now.q[1], state: demo.now.state, ms: demo.now.ms }));
  await page.waitForFunction(() => demo.now?.time > 0.3, null, { timeout: 20000 });
  const first = await state();
  check('Alex stands and the world goes on', first.high > 0.9, `${first.ms.toFixed(1)} ms for a sixtieth of a second`);
  if (size === 'phone') {
    const free = () => page.evaluate(() => 1 - demo.show.goal.bottom / innerHeight),
      small = await free();
    await press('Sliders');
    await page.waitForFunction((f) => 1 - demo.show.goal.bottom / innerHeight < f - 0.1, small, { timeout: 4000 }).catch(() => {});
    check('the picture comes first, and the sliders are one touch away', small > 0.8 && (await free()) > 0.45, `${Math.round(100 * small)} %, with the sliders ${Math.round(100 * (await free()))} % free`);
  }
  await slide('Size', 0.3);
  await slide('Weight', 1);
  await slide('How hard it pushes', 1);
  check('the sliders arrive', await page.evaluate(() => demo.set.size === 0.3 && Math.round(demo.set.mass) === 40 && Math.round(demo.hand.force) === 600));
  await slide('Weight', 0.3);
  await slide('How hard it pushes', 0.4);
  // on the cube a finger moves the cube, and not the picture
  await page.waitForFunction(() => Math.abs(demo.show.stage.free.bottom - demo.show.goal.bottom) < 1, null, { timeout: 15000 });
  const [x, y] = await page.evaluate(() => demo.where()),
    yaw = await page.evaluate(() => demo.show.stage.eye.yaw),
    at = await page.evaluate(() => [...demo.hand.at]);
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x + 10, y - 40, { steps: 4 });
  await page.mouse.up();
  const then = await page.evaluate(() => ({ at: demo.hand.at, yaw: demo.show.stage.eye.yaw }));
  check('dragging the cube moves the cube only', then.at[1] > at[1] + 0.03 && then.yaw === yaw, `${(100 * (then.at[1] - at[1])).toFixed(0)} cm up`);
  if (size === 'desk') {
    const before = await page.evaluate(() => demo.hand.at[1]);
    await page.keyboard.down('KeyE');
    await page.waitForFunction((b) => demo.hand.at[1] > b + 0.03, before, { timeout: 8000 }).catch(() => {});
    await page.keyboard.up('KeyE');
    check('keys fly it', (await page.evaluate(() => demo.hand.at[1])) > before + 0.03);
  }
  await press('Muscles at work');
  await page.waitForFunction(() => demo.now.ways, null, { timeout: 8000 }).catch(() => {});
  check('the muscles show', await page.evaluate(() => demo.set.muscles && demo.now.ways?.length > 300 && Math.max(...demo.now.active) > 0.02));
  // Alex in solid blocks. A browser without a graphics card never gets round to preparing them while it draws, so it draws nothing meanwhile
  await page.evaluate(() => {
    const [own, held] = [requestAnimationFrame, []];
    globalThis.requestAnimationFrame = (f) => held.push(f);
    globalThis.goOn = () => ((globalThis.requestAnimationFrame = own), held.forEach((f) => own(f)));
  });
  await page.evaluate(() => demo.show.stage.device.queue.onSubmittedWorkDone()); // what it still has to draw can take half a minute
  await press('Blocks');
  await page.waitForFunction(() => demo.blocks?.faces > 0, null, { timeout: 60000, polling: 200 }).catch(() => {});
  await page.evaluate(() => goOn());
  const seen = () => page.evaluate(() => ({ faces: demo.blocks?.faces, ropes: demo.blocks?.ropes, many: demo.blocks?.many })),
    after = async (what) => {
      const was = JSON.stringify(await seen());
      await what();
      await page.waitForFunction((w) => JSON.stringify({ faces: demo.blocks?.faces, ropes: demo.blocks?.ropes, many: demo.blocks?.many }) !== w, was, { timeout: 15000, polling: 100 }).catch(() => {});
      return seen();
    },
    cut = await seen();
  check('the blocks show, cut open', cut.many > 1e5 && cut.faces > 1e4 && cut.ropes > 100, JSON.stringify(cut));
  const whole = await after(() => slide('Cut open', 0)),
    lean = await after(() => page.locator('.stuffs button', { hasText: 'Fat' }).click());
  check('whole they show the skin only, and without fat what lies below it', whole.faces > cut.faces && lean.faces !== whole.faces, `${whole.faces}, ${lean.faces} faces`);
  await page.locator('.stuffs button', { hasText: 'Fat' }).click();
  await press('Skin');
  check('and they go again', await page.evaluate(() => !demo.set.solid && document.querySelector('.inside').hidden));
  if (size === 'desk') {
    // down, and up again if that is wanted. Whether Alex gets there is for tools/chain.mjs to count
    // a browser without a graphics card draws a few pictures a second, and the world waits for them: so it is told to go on, 0.05 s each time
    const comes = async (state, seconds) => {
      const from = await page.evaluate(() => demo.now.time);
      for (;;) {
        const now = await page.evaluate(() => (Array.from({ length: 10 }, () => demo.sim.postMessage({ t: 'step', dt: 0.05, hand: null, muscles: false })), { state: demo.now.state, time: demo.now.time }));
        if (now.state === state) return true;
        if (now.time > from + seconds) return false;
        await page.waitForTimeout(300);
      }
    };
    await page.evaluate(() => demo.sim.postMessage({ t: 'throw', force: 3000 }));
    check('a cube thrown hard enough knocks Alex down', await comes('lies', 8));
    check('there Alex stays', !(await comes('gets up', 8)) && (await state()).state === 'lies');
    await press('Tries to get up');
    check('and tries to get up when told to', await comes('gets up', 40));
    await press('Stays down');
  }
  if (size === 'phone') await press('Sliders');
  await press('Start again');
}, process.argv[3]);
