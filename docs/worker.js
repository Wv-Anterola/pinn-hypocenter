import { Locator, traveltimes } from "./locate.js";

let locator;
const work = {
  table: ({ grid, x, z }) => traveltimes(grid, x, z),
  tables: ({ section, tables }) => { locator = new Locator(section, tables); },
  locate({ source, keep, draws, noise, faster, differences }) {
    const exact = locator.arrivals(...source), picks = draws.map(draw => exact.map((t, r) => t + noise * draw[r]));
    return {
      picks: picks[0],
      misfit: locator.misfits(picks[0].map(t => t * faster), keep),
      answers: picks.map(each => locator.locate(each, keep, faster, differences)),
    };
  },
};

onmessage = ({ data: { id, task, ...rest } }) => postMessage({ id, result: work[task](rest) });
