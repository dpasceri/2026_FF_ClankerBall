// What a worker does: keep shared inputs (set once per run), then run sim chunks on request. The inline pool
// calls the same functions on the main thread, so tests and browsers without workers get identical results.
import { pathsChunk, pilotChunk, prepDyn } from "./dynamic.js";
import { week0Chunk, weekChunk } from "./sim.js";
import { thisWeek } from "./week.js";

export function makeEngine() {
  const state = {};
  return {
    set(key, value) {
      state[key] = key === "dyn" ? prepDyn(state.U, value) : value; // U is set first
    },
    run(kind, job) {
      if (kind === "exact") { // this week of a plan, worked out: null if it has to be simulated
        const { now, ...p } = state[job.plan]; // the plan of the teams' odds holds the lineups in now, one of mine per free agent added
        return thisWeek(state.U, now ? { ...p, ...now, mineOf: now.mineOrders.map((_, v) => v) } : p, { ...job, curves: !!now });
      }
      if (kind === "week0") return week0Chunk(state.U, state[job.plan], job.ci, job.C, job.seed);
      if (kind === "week") return weekChunk(state.U, state[job.plan], job.ci, job.C, job.seed);
      if (kind === "paths") return pathsChunk(state.dyn, job);
      if (kind === "pilot") return pilotChunk(state.dyn, job);
      throw new Error(`unknown job ${kind}`);
    },
  };
}
