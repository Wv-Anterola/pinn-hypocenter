import { Locator, network, traveltimes } from "./locate.js";

let exact, learned;
const work = {
  table: ({ grid, x, z }) => traveltimes(grid, x, z),
  tables({ section, tables, steps, receivers }) {
    exact = new Locator(section, tables);
    learned = new Locator(section, network(steps, section, receivers));
  },
  locate({ source, keep, draws, noise, faster, differences }) {
    const times = exact.arrivals(...source), picks = draws.map(draw => times.map((t, r) => t + noise * draw[r]));
    const answers = locator => picks.map(each => locator.locate(each, keep, faster, differences));
    return {
      picks: picks[0],
      misfit: exact.misfits(picks[0].map(t => t * faster), keep),
      search: answers(exact), network: answers(learned),
    };
  },
};

onmessage = ({ data: { id, task, ...rest } }) => postMessage({ id, result: work[task](rest) });
