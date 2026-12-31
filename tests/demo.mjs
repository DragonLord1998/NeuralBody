// The demo in a real browser: node tests/demo.mjs [phone,sideways,tablet,desk] [folder for pictures]
// NeuralShaders, NeuralMotion and NeuralCharacterEngine beside this folder
import { visit } from '../../NeuralShaders/show/visit.mjs';

await visit('NeuralBody', (process.argv[2] || 'phone,desk').split(','), async (page, check) => {
  const press = (name) => page.locator('#deck button:visible', { hasText: new RegExp(`^${name}$`) }).first().click();
  const slide = (name, value) => page.getByLabel(name, { exact: true }).evaluate((e, v) => ((e.value = v), e.dispatchEvent(new Event('input'))), value);
  const alive = await page.waitForFunction(() => demo.who.shown && demo.who.values?.blood, null, { timeout: 20000 }).then(() => true, () => false);
  check('the soft parts are there', alive, `${await page.evaluate(() => demo.who.flesh.ms.toFixed(1))} ms for a moment`);
  const at = () => page.evaluate(() => ({ beat: demo.life.beat, rate: demo.life.rate, depth: demo.life.depth, sweat: Math.max(...demo.who.values.sweat) }));
  await press('Jumping jacks');
  await slide('Effort', 1);
  await page.waitForTimeout(7000);
  const hard = await at();
  await press('Stand');
  await page.waitForTimeout(7000);
  const calm = await at();
  check('hard work: heart and breath go faster, breaths get deeper', hard.beat > 120 && hard.rate > 18 && hard.depth > 1, JSON.stringify(hard));
  check('at rest both calm down again', calm.beat < hard.beat - 15, `${Math.round(hard.beat)} to ${Math.round(calm.beat)} heartbeats`);
  await slide('Softness', 2);
  await slide('Muscles', 0);
  await page.waitForTimeout(500);
  check('softness and muscles arrive', await page.evaluate(() => demo.who.flesh.softness === 2 && !demo.who.flesh.muscles));
  await press('Dance from a video');
  await page.waitForFunction(() => demo.now.m.name === 'dance_video', null, { timeout: 20000 });
  const hips = () => page.evaluate(() => demo.now.m.at(10).hips.join());
  const alex = await hips();
  await press('Sam');
  await page.waitForFunction(() => demo.who.rig.tall < 0.95, null, { timeout: 30000 });
  check('Alex and Sam dance as in the video, each as made for them', (await page.evaluate(() => demo.now.m.name)) === 'dance_video' && (await hips()) !== alex);
  await press('Alex');
  await page.waitForFunction(() => demo.who.rig.tall > 0.95, null, { timeout: 30000 });
  await press('Stiff');
  await page.waitForTimeout(400);
  const off = await page.evaluate(() => demo.who.shown);
  await press('Alive');
  await page.waitForFunction(() => demo.who.shown, null, { timeout: 5000 });
  check('with and without can be compared', off === false);
}, process.argv[3]);
