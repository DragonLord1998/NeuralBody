// Finds good numbers by trying: from those that did best the next ones are bred (CMA-ES, Hansen 2016, with a diagonal covariance). Numbers lie between 0 and 1.
import { availableParallelism } from 'node:os';
import { Worker } from 'node:worker_threads';

/** as many workers as there are cores, each with one world: ask(job) -> what the worker answers. A worker says { ready } first, and answers { id, ... } */
export function crew(url, argv = [], many = availableParallelism()) {
  const jobs = new Map(),
    queue = [],
    idle = [];
  let id = 0;
  const next = () => {
    while (idle.length && queue.length) idle.pop().postMessage(queue.shift());
  };
  for (let i = 0; i < many; i++) {
    const worker = new Worker(url, { argv });
    worker.on('message', (r) => {
      if (!r.ready) (jobs.get(r.id)(r), jobs.delete(r.id));
      (idle.push(worker), next());
    });
    worker.on('error', (e) => {
      throw e;
    });
  }
  return (job) => new Promise((done) => (jobs.set(++id, done), queue.push({ ...job, id }), next()));
}

/** m: where to begin; tries(round): what all of a round go through; cost(x, tries): how bad; each(m, best, round) */
export async function breed({ m, sigma = 0.13, lambda = 12, rounds = 30, tries = () => null, cost, each }) {
  const n = m.length,
    mu = lambda >> 1,
    w = Array.from({ length: mu }, (_, i) => Math.log(mu + 0.5) - Math.log(i + 1)),
    sum = w.reduce((a, b) => a + b);
  w.forEach((v, i) => (w[i] = v / sum));
  const mueff = 1 / w.reduce((a, v) => a + v * v, 0),
    cs = (mueff + 2) / (n + mueff + 5),
    ds = 1 + cs,
    cc = 4 / (n + 4),
    c1 = (((n + 2) / 3) * 2) / ((n + 1.3) ** 2 + mueff),
    cmu = Math.min(1 - c1, (((n + 2) / 3) * 2 * (mueff - 2 + 1 / mueff)) / ((n + 2) ** 2 + mueff)),
    chi = Math.sqrt(n) * (1 - 1 / (4 * n)),
    gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()),
    clip = (v) => Math.max(0, Math.min(1, v));
  let [C, ps, pc] = [1, 0, 0].map((v) => Array(n).fill(v));
  for (let round = 0; round < rounds; round++) {
    const all = tries(round),
      brood = Array.from({ length: lambda }, () => {
        const z = C.map((c) => gauss() * Math.sqrt(c));
        return { z, x: m.map((v, i) => v + sigma * z[i]) };
      });
    await Promise.all(
      brood.map(async (b) => {
        b.cost = (await cost(b.x.map(clip), all)) + b.x.reduce((a, v) => a + 5 * (Math.max(0, -v) + Math.max(0, v - 1)), 0);
      }),
    );
    brood.sort((a, b) => a.cost - b.cost);
    const step = m.map((_, i) => w.reduce((a, v, k) => a + v * brood[k].z[i], 0));
    m = m.map((v, i) => clip(v + sigma * step[i]));
    ps = ps.map((v, i) => (1 - cs) * v + Math.sqrt(cs * (2 - cs) * mueff) * (step[i] / Math.sqrt(C[i])));
    pc = pc.map((v, i) => (1 - cc) * v + Math.sqrt(cc * (2 - cc) * mueff) * step[i]);
    C = C.map((c, i) => (1 - c1 - cmu) * c + c1 * pc[i] ** 2 + cmu * w.reduce((a, v, k) => a + v * brood[k].z[i] ** 2, 0));
    sigma *= Math.exp((cs / ds) * (Math.hypot(...ps) / chi - 1));
    console.log(round, 'best', brood[0].cost.toFixed(3), 'middle', brood[mu].cost.toFixed(3), 'sigma', sigma.toFixed(3));
    await each(m, brood[0].x.map(clip), round);
  }
  return m;
}
