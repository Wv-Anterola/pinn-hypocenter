// Draws the rock with the wave in it, the receivers on top and what they record, and the close-up of the answers.
import { SPACING } from "./locate.js";

const INK = "#14233f", SOFT = "#51607a", LINE = "#cdd6e6", SEARCH = "#1e51b7", NETWORK = "#d4541a";
const ROCK = [[246, 233, 203], [226, 194, 140], [189, 142, 87], [134, 90, 56], [82, 51, 38]];
const SLOWEST = 1.65, FASTEST = 4.34;
export const LAST = 1.15; // seconds that the receivers record
const FINE = 2, PERIOD = 0.062;

const blend = (ramp, x) => {
  const at = Math.min(Math.max(x, 0), 1) * (ramp.length - 1), k = Math.min(Math.floor(at), ramp.length - 2);
  return ramp[k].map((c, n) => c + (at - k) * (ramp[k + 1][n] - c));
};
/** The ground's motion a time after the wave arrives: a few swings that die out. */
const swing = t => (t < 0 ? 0 : Math.sin(2 * Math.PI * t / PERIOD) * Math.exp(-t / 0.055) * Math.min(t / 0.01, 1));
const WAVE = Float32Array.from({ length: 400 }, (_, i) => swing(i / 1000));

function prepare(canvas, width, height) {
  const ratio = Math.min(devicePixelRatio || 1, 2), g = canvas.getContext("2d");
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio);
    canvas.style.height = `${height}px`;
  }
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, width, height);
  g.font = `${width < 500 ? 13 : 14}px "Atkinson Hyperlegible", Verdana, sans-serif`;
  g.textBaseline = "middle";
  return g;
}

export class Section {
  constructor(canvas, section, receivers) {
    Object.assign(this, { canvas, receivers, nx: section.nx, nz: section.nz });
    this.wide = (section.nx - 1) * FINE + 1; this.tall = (section.nz - 1) * FINE + 1;
    this.kilometers = [(section.nx - 1) * SPACING, (section.nz - 1) * SPACING];
    this.rock = new Float32Array(this.wide * this.tall * 3);
    this.smooth(section.v).forEach((v, k) => this.rock.set(blend(ROCK, (v - SLOWEST) / (FASTEST - SLOWEST)), 3 * k));
    this.buffer = document.createElement("canvas");
    this.buffer.width = this.wide; this.buffer.height = this.tall;
    this.image = this.buffer.getContext("2d").createImageData(this.wide, this.tall);
  }

  /** Values at the published nodes, spread over a finer picture. */
  smooth(values) {
    const { nx, nz, wide, tall } = this;
    return Float32Array.from({ length: wide * tall }, (_, k) => {
      const x = k % wide / FINE, z = Math.floor(k / wide) / FINE;
      const j = Math.min(Math.floor(x), nx - 2), i = Math.min(Math.floor(z), nz - 2), n = i * nx + j, a = x - j, b = z - i;
      return (1 - b) * ((1 - a) * values[n] + a * values[n + 1]) + b * ((1 - a) * values[n + nx] + a * values[n + nx + 1]);
    });
  }

  layout() {
    this.width = Math.max(this.canvas.clientWidth, 100);
    this.scale = this.width / this.kilometers[0];
    this.ground = Math.round(this.width * 0.2) + 14;
    this.height = Math.round(this.ground + this.kilometers[1] * this.scale + 34);
  }

  /** The section at `time` seconds after the earthquake; `search` goes from 0 to 1 as places are ruled out. */
  draw({ source, travel, misfit, picks, keep, time, search, best, paths }) {
    this.layout();
    const { rock, image: { data }, wide, tall, width, scale, ground } = this, g = prepare(this.canvas, width, this.height);
    const narrowing = search * Math.log(60), fading = 1 - search;
    for (let k = 0, p = 0, q = 0; k < wide * tall; k++, p += 4, q += 3) {
      let light = 0, dark = 0;
      const since = time - travel[k];
      if (since > 0 && since < 0.4 && fading) {
        const w = WAVE[(since * 1000) | 0] * fading;
        if (w > 0) light = Math.min(1.5 * w, 1); else dark = Math.min(-1.7 * w, 0.95);
      }
      if (search) dark = Math.min(Math.max(narrowing - Math.log(0.3 / misfit[k]), 0) * 0.4, 0.78);
      const keepRock = 1 - light - dark;
      data[p] = rock[q] * keepRock + 255 * light + 13 * dark;
      data[p + 1] = rock[q + 1] * keepRock + 255 * light + 24 * dark;
      data[p + 2] = rock[q + 2] * keepRock + 255 * light + 48 * dark;
      data[p + 3] = 255;
    }
    this.buffer.getContext("2d").putImageData(this.image, 0, 0);
    g.imageSmoothingQuality = "high";
    g.drawImage(this.buffer, 0, ground, width, this.kilometers[1] * scale);

    this.recordings(g, picks, keep, time);
    if (paths && search) this.trails(g, paths, search);
    const [x, y] = this.place(source);
    if (best && search === 1) {
      const [bx, by] = this.place(best);
      g.beginPath(); g.arc(bx, by, 9, 0, 2 * Math.PI);
      g.strokeStyle = "#fff"; g.lineWidth = 6; g.stroke();
      g.strokeStyle = SEARCH; g.lineWidth = 3; g.stroke();
    }
    g.beginPath();
    for (let k = 0; k < 10; k++) {
      const r = k % 2 ? 4 : 10, a = -Math.PI / 2 + k * Math.PI / 5;
      g.lineTo(x + r * Math.cos(a), y + r * Math.sin(a));
    }
    g.closePath();
    g.lineWidth = 3; g.strokeStyle = INK; g.stroke();
    g.fillStyle = "#fff"; g.fill();
    this.scales(g);
  }

  place([x, z]) { return [x * this.scale, this.ground + z * this.scale]; }

  /** Each receiver's recording, with time running up from the ground. */
  recordings(g, picks, keep, time) {
    const { ground, scale } = this, top = 12, rate = (ground - 14 - top) / LAST, gap = 0.5 * scale * this.kilometers[0] / this.receivers.length;
    this.receivers.forEach((x, r) => {
      const on = keep.includes(r), X = x * scale, until = Math.min(time, LAST), heard = picks && time > picks[r];
      g.beginPath();
      g.moveTo(X - 6, ground - 11); g.lineTo(X + 6, ground - 11); g.lineTo(X, ground - 1); g.closePath();
      g.lineWidth = 1.2; g.strokeStyle = on ? INK : "#9aa5b8";
      g.fillStyle = on && heard ? SEARCH : "#fff";
      g.fill(); g.stroke();
      if (!on || !picks) return;
      const line = new Path2D(), fill = new Path2D();
      line.moveTo(X, ground - 14); fill.moveTo(X, ground - 14);
      for (let t = 0; t <= until; t += 0.004) {
        const w = swing(t - picks[r]) * gap, Y = ground - 14 - t * rate;
        line.lineTo(X + w, Y); fill.lineTo(X + Math.max(w, 0), Y);
      }
      fill.lineTo(X, ground - 14 - until * rate);
      g.fillStyle = INK; g.fill(fill);
      g.strokeStyle = SOFT; g.lineWidth = 0.8; g.stroke(line);
    });
  }

  /** Where each network thought the earthquake was while it trained. */
  trails(g, paths, search) {
    const reach = 60 ** search - 1;
    for (const path of paths) {
      g.beginPath();
      for (let k = 0; k <= reach && k < path.length; k++) g.lineTo(...this.place(path[k]));
      const k = Math.min(Math.floor(reach), path.length - 2), a = Math.min(reach - k, 1);
      const head = this.place([0, 1].map(n => (1 - a) * path[k][n] + a * path[k + 1][n]));
      g.lineTo(...head);
      g.strokeStyle = NETWORK; g.lineWidth = 2.5; g.lineJoin = "round"; g.stroke();
      g.beginPath(); g.arc(...head, 5, 0, 2 * Math.PI);
      g.fillStyle = NETWORK; g.fill();
      g.strokeStyle = "#fff"; g.lineWidth = 1.5; g.stroke();
    }
  }

  scales(g) {
    const y = this.height - 14, narrow = this.width < 640, wide = narrow ? 80 : 160, bar = 0.5 * this.scale;
    g.fillStyle = INK; g.textAlign = "left";
    g.fillRect(0, y - 1, bar, 2);
    g.fillText("500 m", bar + 8, y);
    const end = "4.3 km/s", x0 = this.width - g.measureText(end).width - 8 - wide;
    for (let i = 0; i < wide; i++) {
      g.fillStyle = `rgb(${blend(ROCK, i / wide).map(Math.round)})`;
      g.fillRect(x0 + i, y - 6, 1.5, 12);
    }
    g.fillStyle = INK;
    g.fillText(end, x0 + wide + 8, y);
    g.textAlign = "right";
    g.fillText(narrow ? "1.7" : "Speed of the wave: 1.7", x0 - 8, y);
  }
}

/** The answers around the true place, all in meters. */
export function closeUp(canvas, { search, networks, shown }) {
  const size = Math.max(canvas.clientWidth, 100), g = prepare(canvas, size, size), middle = size / 2;
  const far = [...search, ...networks].map(p => Math.hypot(...p)).sort((a, b) => a - b);
  const reach = Math.max((far[Math.floor(0.95 * far.length)] ?? 5) * 1.15, 5);
  const ring = [2, 5, 10, 20, 50, 100, 200, 500, 1000].findLast(r => r <= reach * 0.75) ?? 2;
  const scale = (middle - 8) / reach;
  g.strokeStyle = LINE; g.lineWidth = 1;
  g.fillStyle = SOFT; g.textAlign = "center";
  for (let r = ring; r * scale < middle - 1; r += ring) {
    g.beginPath(); g.arc(middle, middle, r * scale, 0, 2 * Math.PI); g.stroke();
    const words = `${r} m`, w = g.measureText(words).width + 8;
    g.fillStyle = "#fff"; g.fillRect(middle - w / 2, middle - r * scale - 8, w, 16);
    g.fillStyle = SOFT; g.fillText(words, middle, middle - r * scale);
  }
  for (const [points, fill] of [[networks, NETWORK], [search, SEARCH]]) {
    for (const [x, z] of points.slice(0, Math.ceil(points.length * shown))) {
      g.beginPath(); g.arc(middle + x * scale, middle + z * scale, 5, 0, 2 * Math.PI);
      g.globalAlpha = 0.8; g.fillStyle = fill; g.fill();
      g.globalAlpha = 1; g.strokeStyle = "#fff"; g.lineWidth = 1; g.stroke();
    }
  }
  g.strokeStyle = INK; g.lineWidth = 2.5;
  g.beginPath();
  g.moveTo(middle - 8, middle); g.lineTo(middle + 8, middle); g.moveTo(middle, middle - 8); g.lineTo(middle, middle + 8);
  g.stroke();
}
