// Who plays in the weeks ahead (sim.js): healthy players, a Questionable who may sit, and players ruled out now who are
// projected again later. Play rates against the exact ones from the absence law, worked out week by week.
import { test } from "node:test";
import assert from "node:assert/strict";
import { Rng } from "../src/rng.js";
import { drawWeek, pathState, STILL_OUT, Universe } from "../src/sim.js";

const PLAYERS = [ // position, tag, projection by week
  ["RB", null, [10, 10, 10, 10, 10, 10]], ["WR", "Questionable", [10, 10, 10, 10, 10, 10]], ["WR", "Out", [0, 10, 10, 10, 10, 10]],
  ["RB", "IR", [0, 0, 0, 10, 10, 10]], ["QB", "Doubtful", [10, 10, 10, 10, 10, 10]], ["TE", "Sus", [0, 0, 10, 10, 10, 10]],
];
const LAW = { QB: [0.086, 0.20, 1.45], other: [0.064, 0.126, 2.07] }; // hazard, share season-long, mean weeks otherwise

function exact([pos, tag, proj]) {
  const [haz, long, mean] = LAW[pos === "QB" ? "QB" : "other"], back = ["Out", "IR"].includes(tag) ? proj.findIndex((x) => x > 0) : -1;
  const sit = { Questionable: 0.25, Doubtful: 0.99 }[tag] || 0;
  let p = [1]; // p[j]: j more weeks to miss (index 0 = available)
  return proj.map((_, w) => {
    const h = w === 0 ? sit : w === back ? STILL_OUT : w < back ? 0 : haz, s = p[0] * h, q = Array.from({ length: 200 }, (_, j) => p[j] || 0);
    q[0] -= s;
    for (let j = 1; j < 200; j++) q[j] += s * ((1 - long) * (1 / mean) * (1 - 1 / mean) ** (j - 1) + (j === 99 ? long : 0));
    const play = q[0];
    p = [q[0] + q[1], ...q.slice(2)];
    return play;
  });
}

const W = 6, n = PLAYERS.length, id = (i) => `p${i}`;
const lg = {
  info: Object.fromEntries(PLAYERS.map(([, inj], i) => [id(i), { inj }])), live: null, week: 1, slots: [], pos: (p) => PLAYERS[+p.slice(1)][0],
  proj: Object.fromEntries(Array.from({ length: W }, (_, w) => [w + 1, {}])), projPts: (p, w) => PLAYERS[+p.slice(1)][2][w - 1],
};
const pm = { loading: { QB: 0.3, RB: 0.3, WR: 0.3, TE: 0.3 }, game_share: 0.5, quantiles: (pos, x, out) => out.fill(x) };
const universe = (w) => new Universe(lg, pm, PLAYERS.map((_, i) => id(i)), Array.from({ length: w }, (_, k) => k + 1)).data();
const want = PLAYERS.map(exact);

test("play rates by week follow the absence law", () => {
  const U = universe(W), N = 60000, rng = new Rng(5, 1), st = pathState(n), got = Array.from({ length: n }, () => new Float64Array(W));
  const s = new Float32Array(n + 1), a = new Uint8Array(n + 1), G = new Float64Array(n), T = new Float64Array(n);
  for (let c = 0; c < N; c++) {
    st.loglev.fill(0);
    st.outLeft.fill(0);
    for (let w = 0; w < W; w++) {
      drawWeek(U, w, rng, st, s, a, G, T);
      for (let i = 0; i < n; i++) got[i][w] += a[i] / N;
    }
  }
  want.forEach((p, i) => p.forEach((x, w) => assert.ok(Math.abs(got[i][w] - x) < 0.008, `player ${i} week ${w}: ${got[i][w]} for ${x}`)));
});
