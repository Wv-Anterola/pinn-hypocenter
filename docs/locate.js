// First-arrival times and the direct search, after eikonal.py and reference.py. Kilometers and seconds.
export const SPACING = 0.008;
const MARGIN = 0.05;

/** Dipping layers cut by a fault, one of them slow, with a fast lens below: the "faulted" section of sections.py. */
export function rock(nx = 305, nz = 246) {
  const v = new Float64Array(nx * nz), bottoms = [0.18, 0.45, 0.62, 0.95, 1.4], speeds = [1.7, 2.3, 2, 2.8, 3.3, 3.9];
  for (let i = 0; i < nz; i++) for (let j = 0; j < nx; j++) {
    const x = j * SPACING, z = i * SPACING, depth = z - (x > 1.45 - 0.45 * z ? 0.16 : 0) - 0.12 * x - 0.03 * Math.sin(5 * x);
    const lens = ((x - 0.75) / 0.42) ** 2 + ((z - 1.18) / 0.13) ** 2 < 1;
    v[i * nx + j] = lens ? 4.3 : speeds[bottoms.filter(b => depth >= b).length] + 0.15 * z;
  }
  return { v, nx, nz };
}

/** What the network says: traveltimes at every node, from the mean slowness it gave for every fourth node across and fifth down. */
export function network(steps, { v, nx, nz }, receivers) {
  const wide = (nx - 1) / 4 + 1, tall = (nz - 1) / 5 + 1, low = 1 / v.reduce((a, b) => Math.max(a, b)), span = 1 / v.reduce((a, b) => Math.min(a, b)) - low;
  return receivers.map((at, r) => Float64Array.from({ length: nx * nz }, (_, k) => {
    const x = k % nx, z = Math.floor(k / nx), j = Math.min(x >> 2, wide - 2), i = Math.min(Math.floor(z / 5), tall - 2);
    const a = x / 4 - j, b = z / 5 - i, n = r * wide * tall + i * wide + j;
    const q = (1 - b) * ((1 - a) * steps[n] + a * steps[n + 1]) + b * ((1 - a) * steps[n + wide] + a * steps[n + wide + 1]);
    return (low + span * q / 65535) * Math.hypot(x * SPACING - at, z * SPACING);
  }));
}

/** Slowness at the nodes and halfway between them. */
export function refine({ v, nx, nz }) {
  const wide = 2 * nx - 1, tall = 2 * nz - 1, slow = new Float64Array(wide * tall);
  for (let i = 0; i < tall; i++) {
    for (let j = 0; j < wide; j++) {
      const a = (i >> 1) * nx + (j >> 1), b = a + (j & 1), below = (i & 1) * nx;
      slow[i * wide + j] = 4 / (v[a] + v[b] + v[a + below] + v[b + below]);
    }
  }
  return { slow, nx: wide, nz: tall, h: SPACING / 2 };
}

/** The section as it is: less exact than the refined one, but quick enough to follow a finger. */
export const coarse = ({ v, nx, nz }) => ({ slow: v.map(speed => 1 / speed), nx, nz, h: SPACING });

/** Traveltime from a point to every node of the section, by fast sweeping on the factored eikonal equation. */
export function traveltimes({ slow, nx, nz, h }, x0, z0 = 0) {
  const n = nx * nz, j0 = Math.min(Math.floor(x0 / h), nx - 2), i0 = Math.min(Math.floor(z0 / h), nz - 2);
  const fx = x0 / h - j0, fz = z0 / h - i0, corner = i0 * nx + j0, near = [corner, corner + 1, corner + nx, corner + nx + 1];
  const s0 = (1 - fz) * ((1 - fx) * slow[near[0]] + fx * slow[near[1]]) + fz * ((1 - fx) * slow[near[2]] + fx * slow[near[3]]);
  const t0 = new Float64Array(n), sx = new Float64Array(n), sz = new Float64Array(n), tau = new Float64Array(n).fill(1e6);
  for (let i = 0, k = 0; i < nz; i++) {
    for (let j = 0; j < nx; j++, k++) {
      const dx = j * h - x0, dz = i * h - z0, r = Math.max(Math.sqrt(dx * dx + dz * dz), 1e-12);
      t0[k] = s0 * r; sx[k] = s0 * dx / r; sz[k] = s0 * dz / r;
    }
  }
  for (const k of near) tau[k] = 1;

  for (let round = 0, change = 1; round < 100 && change > 1e-7; round++) {
    change = 0;
    for (let sweep = 0; sweep < 4; sweep++) {
      const di = sweep < 2 ? 1 : -1, dj = sweep % 2 ? -1 : 1;
      for (let i = di > 0 ? 0 : nz - 1; i >= 0 && i < nz; i += di) {
        for (let j = dj > 0 ? 0 : nx - 1; j >= 0 && j < nx; j += dj) {
          const k = i * nx + j;
          if ((i === i0 || i === i0 + 1) && near.includes(k)) continue;
          const west = j > 0 ? t0[k - 1] * tau[k - 1] : Infinity, east = j < nx - 1 ? t0[k + 1] * tau[k + 1] : Infinity;
          const up = i > 0 ? t0[k - nx] * tau[k - nx] : Infinity, down = i < nz - 1 ? t0[k + nx] * tau[k + nx] : Infinity;
          const s = slow[k], here = t0[k], xs = west < east ? 1 : -1, zs = up < down ? 1 : -1;
          // The time is t0 * tau, and its derivatives are ax * tau + bx and az * tau + bz.
          const ax = sx[k] + xs * here / h, bx = -xs * here * tau[k - xs] / h;
          const az = sz[k] + zs * here / h, bz = -zs * here * tau[k - zs * nx] / h;
          const a = ax * ax + az * az, b = ax * bx + az * bz, d = b * b - a * (bx * bx + bz * bz - s * s);
          let t = d >= 0 ? (Math.sqrt(d) - b) / a : NaN;
          if (!(xs * (ax * t + bx) >= 0 && zs * (az * t + bz) >= 0)) {
            t = Infinity;
            if (xs * ax > 0) t = (s - xs * bx) / (xs * ax);
            if (zs * az > 0) t = Math.min(t, (s - zs * bz) / (zs * az));
          }
          if (t < tau[k]) {
            change = Math.max(change, (tau[k] - t) * here);
            tau[k] = t;
          }
        }
      }
    }
  }
  const skip = Math.round(SPACING / h), wide = (nx - 1) / skip + 1, tall = (nz - 1) / skip + 1;
  return Float64Array.from({ length: wide * tall }, (_, k) => {
    const node = skip * (Math.floor(k / wide) * nx + k % wide);
    return t0[node] * tau[node];
  });
}

/** Traveltimes from each receiver, arranged so that the times for one node sit together. */
export class Locator {
  constructor(section, tables) {
    Object.assign(this, { nx: section.nx, nz: section.nz, count: tables.length });
    this.times = new Float64Array(tables.length * section.nx * section.nz);
    tables.forEach((table, r) => table.forEach((t, k) => { this.times[k * tables.length + r] = t; }));
    this.low = (Math.floor(MARGIN / SPACING) + 1) * SPACING;
    this.high = [section.nx, section.nz].map(n => (n - 1 - Math.floor(MARGIN / SPACING) - 1) * SPACING);
  }

  /** How far off the arrival times would be on average if the earthquake were at each node. */
  misfits(picks, keep) {
    const { count, times } = this;
    return Float32Array.from({ length: this.nx * this.nz }, (_, k) =>
      Math.sqrt(keep.reduce((sum, r) => sum + (times[k * count + r] - picks[r]) ** 2, 0) / keep.length));
  }

  /** Arrival times at every receiver for an earthquake at x, z. */
  arrivals(x, z) {
    const { nx, nz, count, times } = this;
    const j = Math.min(Math.max(Math.floor(x / SPACING), 0), nx - 2), i = Math.min(Math.max(Math.floor(z / SPACING), 0), nz - 2);
    const fx = x / SPACING - j, fz = z / SPACING - i, a = (i * nx + j) * count, b = a + nx * count;
    return Float64Array.from({ length: count }, (_, r) =>
      (1 - fz) * ((1 - fx) * times[a + r] + fx * times[a + count + r]) + fz * ((1 - fx) * times[b + r] + fx * times[b + count + r]));
  }

  /**
   * The point whose arrival times fit the picks best. `faster` scales the assumed speeds (1.05 is 5% too fast),
   * and `differences` compares neighboring receivers instead of the times themselves.
   */
  locate(picks, keep, faster = 1, differences = false) {
    const { nx, count, times } = this, first = Math.round(this.low / SPACING);
    const last = this.high.map(h => Math.round(h / SPACING));
    const misfit = (source, offset) => {
      let sum = 0, before = 0;
      for (let n = 0; n < keep.length; n++) {
        const d = source[offset + keep[n]] / faster - picks[keep[n]];
        if (!differences) sum += d * d;
        else if (n) sum += (d - before) ** 2;
        before = d;
      }
      return sum;
    };
    let best = [0, 0], least = Infinity;
    for (let i = first; i <= last[1]; i++) for (let j = first; j <= last[0]; j++) {
      const m = misfit(times, (i * nx + j) * count);
      if (m < least) { least = m; best = [j * SPACING, i * SPACING]; }
    }
    for (const width of [SPACING, SPACING / 8]) {
      const center = best;
      least = Infinity;
      for (let i = -8; i <= 8; i++) for (let j = -8; j <= 8; j++) {
        const point = [j, i].map((n, k) => Math.min(Math.max(center[k] + n * width / 8, this.low), this.high[k]));
        const m = misfit(this.arrivals(...point), 0);
        if (m < least) { least = m; best = point; }
      }
    }
    return best;
  }
}
