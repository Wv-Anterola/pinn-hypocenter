import { coarse, readVelocity, refine, SPACING } from "./locate.js";
import { closeUp, LAST, Section } from "./section.js";

const $ = id => document.getElementById(id);
const ROCK = "https://raw.githubusercontent.com/izzatum/laplace-hypopinn/828b095e84ac9430c5a5c5b9274ae61d43309ac0/otway2.csv";
const HOME = [1, 0.7], RECEIVERS = 21, TRIES = 30, ERROR = 0.002; // seconds
const SLOWDOWN = 6, SEARCH = 3.5, HOLD = 4, LENGTH = LAST * SLOWDOWN + SEARCH + HOLD; // seconds of animation
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

let source = HOME, keep = Array.from({ length: RECEIVERS }, (_, i) => i), found, picture, travel, networks;
let clock = 0, last = 0, playing = !calm, question = 0, ready = false, dragging = false, seen = calm;

/** Workers answer in any order, so every message carries a number. */
const waiting = new Map();
let number = 0;
const workers = Array.from({ length: Math.min(navigator.hardwareConcurrency || 2, 6) }, () => new Worker("worker.js", { type: "module" }));
for (const worker of workers) worker.onmessage = ({ data: { id, result } }) => { waiting.get(id)(result); waiting.delete(id); };
const ask = (worker, task, rest) => new Promise(resolve => {
  waiting.set(++number, resolve);
  worker.postMessage({ id: number, task, ...rest });
});

/** The same bell curve draws every time, so a change in the answers comes from the settings. */
const draws = (() => {
  let state = 11;
  const next = () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
  return Array.from({ length: TRIES }, () => Array.from({ length: RECEIVERS }, () => Math.sqrt(-2 * Math.log(1 - next())) * Math.cos(2 * Math.PI * next())));
})();

const speed = () => Number(document.querySelector("[name=speed]:checked").value);
const meters = points => points.map(p => p.map((value, k) => 1000 * (value - source[k])));
const median = points => {
  const far = points.map(p => Math.hypot(...p)).sort((a, b) => a - b), n = far.length;
  return (far[(n - 1) >> 1] + far[n >> 1]) / 2;
};
const off = m => `${m < 10 ? m.toFixed(1) : Math.round(m)} m`;

/** The trained networks saw one earthquake and all the receivers. */
function trained() {
  if (source !== HOME || keep.length < RECEIVERS) return [];
  return networks.answers[speed() + ($("neighbors").checked ? " neighbors" : "")] ?? [];
}

let busy = false, again = false;
async function follow() {
  if (busy) { again = true; return; }
  busy = true;
  do {
    again = false;
    const [x, z] = source, table = await ask(workers.at(-1), "table", { grid: section.quick, x, z });
    travel = picture.smooth(table);
  } while (again);
  busy = false;
  draw();
}

async function locate() {
  if (!ready) return;
  const mine = ++question, faster = 1 + speed() / 100;
  const result = await ask(workers[0], "locate", {
    source, keep, draws, noise: ERROR, faster, differences: $("neighbors").checked,
  });
  if (mine !== question) return;
  found = { ...result, misfit: picture.smooth(result.misfit), search: meters(result.answers), networks: trained() };
  $("searchError").textContent = off(median(found.search));
  const known = found.networks.length > 0;
  $("networkError").textContent = known ? off(median(found.networks)) : "";
  $("network").hidden = !known;
  $("untrained").hidden = known;
  draw();
}

function draw() {
  if (!travel) return;
  const search = found && !dragging ? Math.min(Math.max((clock - LAST * SLOWDOWN) / SEARCH, 0), 1) : 0;
  const time = Math.min(clock / SLOWDOWN, LAST);
  picture.draw({
    source, travel, keep, time, search, misfit: found?.misfit, picks: found?.picks, best: found?.answers[0],
    paths: found?.networks.length && speed() === 0 && !$("neighbors").checked && networks.paths,
  });
  closeUp($("close"), { search: found?.search ?? [], networks: found?.networks ?? [], shown: seen ? 1 : search });
  if (search === 1) seen = true;
}

function frame(now) {
  const passed = Math.min((now - last) / 1e3, 0.1);
  last = now;
  if (playing && travel) {
    if (clock < LAST * SLOWDOWN || found) clock += passed;
    if (clock > LENGTH) clock = 0;
    draw();
  }
  requestAnimationFrame(frame);
}

function play(on) {
  playing = on;
  $("play").textContent = on ? "Pause" : "Play";
}

let pause;
function soon() { clearTimeout(pause); pause = setTimeout(locate, 80); }

function move(x, z) {
  const [wide, deep] = picture.kilometers;
  source = [Math.min(Math.max(x, 0.1), wide - 0.1), Math.min(Math.max(z, 0.1), deep - 0.1)];
  follow();
  soon();
}

function where(event) {
  const box = $("section").getBoundingClientRect();
  return [(event.clientX - box.left) / picture.scale, (event.clientY - box.top - picture.ground) / picture.scale];
}

function toggle(x) {
  const nearest = picture.receivers.reduce((best, at, r) => (Math.abs(at - x) < Math.abs(picture.receivers[best] - x) ? r : best), 0);
  const next = keep.includes(nearest) ? keep.filter(r => r !== nearest) : [...keep, nearest].sort((a, b) => a - b);
  if (next.length < 3) return;
  keep = next;
  soon();
  draw();
}

function listen() {
  const canvas = $("section");
  canvas.onpointerdown = event => {
    const [x, z] = where(event);
    if (z < 0) { toggle(x); return; }
    if (event.pointerType === "touch" && Math.hypot(x - source[0], z - source[1]) > 0.25) return;
    dragging = true;
    canvas.setPointerCapture(event.pointerId);
    if (clock < 0.25 * SLOWDOWN || clock > LAST * SLOWDOWN) clock = 0.25 * SLOWDOWN;
    move(x, z);
  };
  canvas.onpointermove = event => { if (dragging) move(...where(event)); };
  canvas.onclick = event => { const [x, z] = where(event); if (!dragging && z > 0) { clock = 0; move(x, z); } };
  canvas.onpointerup = canvas.onpointercancel = () => { if (dragging) { clock = 0; setTimeout(() => { dragging = false; draw(); }); } };
  canvas.ontouchstart = event => {
    const [x, z] = where(event.touches[0]);
    if (Math.hypot(x - source[0], z - source[1]) <= 0.25) event.preventDefault();
  };
  const steps = { ArrowLeft: [-0.05, 0], ArrowRight: [0.05, 0], ArrowUp: [0, -0.05], ArrowDown: [0, 0.05] };
  canvas.onkeydown = event => {
    const step = steps[event.key];
    if (!step) return;
    event.preventDefault();
    move(source[0] + step[0], source[1] + step[1]);
  };
  document.querySelectorAll("[name=speed], #neighbors").forEach(input => { input.onchange = locate; });
  $("restore").onclick = () => {
    source = HOME; keep = Array.from({ length: RECEIVERS }, (_, i) => i);
    clock = 0;
    follow();
    locate();
  };
  $("play").onclick = () => play(!playing);
  addEventListener("resize", draw);
}

play(playing);
const section = {};
try {
  const [rock, saved] = await Promise.all([ROCK, "networks.json"].map(url => fetch(url).then(r => { if (!r.ok) throw new Error(r.status); return r; })));
  Object.assign(section, readVelocity(await rock.text()));
  networks = await saved.json();
} catch {
  $("status").textContent = "The rock didn’t load. It comes from another project on GitHub, so check your connection and reload the page.";
  throw new Error("no velocity section");
}
networks.paths = networks.paths.map(path => path.map(p => p.map((m, k) => HOME[k] + m / 1000)));
section.quick = coarse(section);
const wide = (section.nx - 1) * SPACING;
picture = new Section($("section"), section, Array.from({ length: RECEIVERS }, (_, i) => 0.1 + i * (wide - 0.2) / (RECEIVERS - 1)));
listen();
if (calm) clock = 0.45 * SLOWDOWN;
await follow();
requestAnimationFrame(frame);

$("status").textContent = "Working out how long a wave takes from every place to every receiver.";
const grid = refine(section);
const tables = await Promise.all(picture.receivers.map((x, r) => ask(workers[r % workers.length], "table", { grid, x })));
await ask(workers[0], "tables", { section: { nx: section.nx, nz: section.nz }, tables });
$("status").textContent = "";
ready = true;
locate();
