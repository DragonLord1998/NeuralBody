// Times in the tests: how long this thread has worked, and whether the processor ran at full pace meanwhile. A laptop that has become too hot
// slows down to an eighth, and what a moment takes then says nothing about the code.
import { readFileSync } from 'node:fs';

const FULL = 0.88; // of the highest clock: 3 GHz on the laptop of the README
const ENOUGH = 0.9; // so many of the times must have been taken at that pace
const seen = [];
const mhz = (core, what) => Number(readFileSync(`/sys/devices/system/cpu/cpu${core}/cpufreq/${what}`, 'utf8')) / 1000;

// Of the two parts only the sum is measured, how it is split is a guess. Linux counts for a thread at every tick only, once in 1 to 4 ms; asked for the
// whole program it counts up to now, and the thread with it
export function busy() {
  process.cpuUsage();
  const { user, system } = (process.threadCpuUsage ?? process.cpuUsage).call(process);
  return (user + system) / 1000;
}

// of the core this runs on: the others may be asleep. Where nobody says how fast it is (no Linux, a rented computer), every time counts
function full() {
  try {
    const core = readFileSync('/proc/self/stat', 'utf8').split(') ').at(-1).split(' ')[36];
    const [now, most] = ['scaling_cur_freq', 'cpuinfo_max_freq'].map((what) => mhz(core, what));
    seen.push([now, most]);
    return !(now < FULL * most);
  } catch {
    return true;
  }
}

/** -> [ms, whether that counts] */
export function timed(go) {
  const before = full();
  const began = busy();
  go();
  const ms = busy() - began;
  return [ms, full() && before];
}

/** what counts of [[ms, whether it counts], ...], or null if that is too little to judge by */
export function counted(times) {
  const good = times.filter(([, counts]) => counts).map(([ms]) => ms);
  return good.length && good.length >= ENOUGH * times.length ? good : null;
}

/** the quickest of several runs: other programs that run beside it make it slower, never quicker. null if none counts */
export const quickest = (runs) => runs.filter((v) => v !== null).reduce((a, b) => (a === null || b < a ? b : a), null);

/** ms below the limit? With null it is neither right nor wrong */
export function judge(check, what, ms, limit, more = `${ms?.toFixed(1)} ms`) {
  if (ms !== null) check(what, ms < limit, more);
  else {
    const few = seen.filter(([now, most]) => now < FULL * most);
    const [now, most] = few.sort((a, b) => a[0] - b[0])[0];
    const share = ((100 * few.length) / seen.length).toFixed(0);
    console.log('    -- ', `${what}: too slow a clock, not judged: ${share} % of the time, down to ${now.toFixed(0)} of ${most.toFixed(0)} MHz`);
  }
  seen.length = 0;
}
