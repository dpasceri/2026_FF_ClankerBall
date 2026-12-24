// This week's odds worked out (week.js) against plain simulation of the same week (sim.js's week0Chunk and weekChunk) and
// against a case small enough to add up directly. Seeds are fixed, so each run of these tests sees the same draws.
import { test } from "node:test";
import assert from "node:assert/strict";
import { Q } from "../src/model.js";
import { week0Chunk, weekChunk } from "../src/sim.js";
import { TARGET_SE, thisWeek } from "../src/week.js";
import { liveRaw, syntheticRaw } from "./synthetic.js";
import { tapRun } from "./tap.js";

/** The league with every third rostered player questionable and a few doubtful, so that bench men come in, often two or three at once. */
function hurtRaw() {
  const raw = syntheticRaw({ waived: true });
  raw.rosters.forEach((r) => r.players.forEach((p, i) => { raw.proj.season[3][p].inj = i % 3 === 1 ? "Questionable" : i === 6 ? "Doubtful" : null; }));
  // info takes a player's tag from the last week he is projected for
  for (let w = 4; w <= 17; w++) for (const [p, x] of Object.entries(raw.proj.season[w])) x.inj = raw.proj.season[3][p].inj;
  return raw;
}
const cache = {};
const league = (name) => (cache[name] ??= tapRun({ hurt: hurtRaw, live: liveRaw }[name](), 6));
const inputs = (p) => (p.now ? { ...p, ...p.now, mineOf: p.now.mineOrders.map((_, v) => v) } : p); // as engine.js does

for (const name of ["hurt", "live"])
  test(`this week worked out agrees with simulating it (${name})`, async () => {
    const { r, sent } = await league(name), { U, now: plan, week } = sent, C = 8000, n = name === "live" ? 100 : 30, N = n * C;
    assert.equal(U.anyLocked, name === "live");
    assert.equal([...U.p_out].filter((p) => p > 0).length > 10, name === "hurt");
    const a = thisWeek(U, inputs(plan)), b = thisWeek(U, inputs(week));
    assert.ok(Math.abs(a.chops.reduce((x, y) => x + y) - 1) < 1e-12, "someone is chopped");
    assert.ok(Math.abs(a.chops[plan.me_t] - a.p[0]) < 1e-5, "my own odds, as a team and as a lineup");
    assert.ok(a.se.every((x) => x < TARGET_SE) && a.points >= 4096);
    const now = Array.from({ length: n }, (_, ci) => week0Chunk(U, plan, ci, C, 15)), lus = Array.from({ length: n }, (_, ci) => weekChunk(U, week, ci, C, 16));
    const add = (parts, k) => parts.reduce((s, p) => s.map((x, i) => x + p[k][i]), new Float64Array(parts[0][k].length));
    const odds = (count, p, se) => { const v = (p * (1 - p)) / N + se * se; return v > 0 ? (count / N - p) / Math.sqrt(v) : 0; };
    const z = [...add(now, "chops")].map((x, t) => odds(x, a.chops[t], a.se[t]));
    const out = add(now, "firstOut");
    a.p.forEach((p, v) => { if (a.p.indexOf(p) === v) z.push(odds(out[v], p, a.seRow[v])); else assert.equal(out[v], out[a.p.indexOf(p)], "variants that play the same line-ups"); });
    const rms = (xs) => Math.sqrt(xs.reduce((s, x) => s + x * x, 0) / xs.length);
    assert.ok(rms(z) < 1.8 && Math.max(...z.map(Math.abs)) < 4, `odds against sims: z-scores ${z.map((x) => x.toFixed(1)).join(" ")}`);
    const s1 = add(lus, "s1"), s2 = add(lus, "s2"), zl = [...add(lus, "chopped")].map((x, v) => odds(x, b.p[v], b.seRow[v]));
    assert.ok(rms(zl) < 1.8 && Math.max(...zl.map(Math.abs)) < 4.5, `${zl.length} lineups against sims: rms z ${rms(zl).toFixed(2)}`);
    s1.forEach((x, v) => {
      assert.ok(Math.abs(x / N - b.mean[v]) < 5 * (b.sd[v] / Math.sqrt(N)) + 1e-3, `mean score of lineup ${v}`);
      assert.ok(Math.abs(Math.sqrt(s2[v] / N - (x / N) ** 2) / b.sd[v] - 1) < 0.02, `sd of lineup ${v}`);
    });
    for (const k of ["lineHist", "myHist"]) { // the score curves, half point by half point
      const h = add(now, k);
      let c = 0, d = 0;
      h.forEach((x, i) => { c += x / N; d += a[k][i]; assert.ok(Math.abs(c - d) < 5 * Math.sqrt(0.25 / N) + 1e-5, `${k} at ${i / 2}: ${c} drawn, ${d} worked out`); });
      assert.ok(Math.abs(d - 1) < 1e-9);
    }
    assert.ok(r.sims.week === null && r.sims.lineups === null, "and a run uses it");
  });

test("lineups of players from different games: the odds match a direct convolution of their scores", async () => {
  const { sent } = await league("hurt"), { now: plan } = sent, S = 4, h = 0.02;
  const U = { ...sent.U, slotBits: new Uint8Array(S).fill(15), fillOrder: Uint8Array.of(0, 1, 2, 3) }, n = U.n, q = U.qflat[0]; // any player in any slot
  const teams = new Set(), who = [...plan.now.rows].filter((i) => { // healthy starters, one per NFL team: independent scores
    if (i >= n || U.p_out[i] > 0 || U.proj[0][i] < 5 || teams.has(U.team[0][i])) return false;
    return teams.add(U.team[0][i]);
  });
  const lineup = (k) => Int32Array.from(who.slice(k * S, k * S + S)), nobody = [new Int32Array(0)];
  // a player's score law on a grid of h points: 20,000 equally likely quantiles, each split between its two neighbors
  const law = (i) => {
    const out = new Float64Array(4000), m = 20_000;
    for (let k = 0; k < m; k++) {
      const u = ((k + 0.5) / m) * (Q - 1), j = u | 0, x = (q[i * Q + j] + (u - j) * (q[i * Q + j + 1] - q[i * Q + j]) + 10) / h, b = Math.floor(x); // from -10
      out[b] += (1 - x + b) / m;
      out[b + 1] += (x - b) / m;
    }
    return out;
  };
  const conv = (a, b) => { const out = new Float64Array(a.length + b.length); a.forEach((x, i) => { if (x > 0) for (let j = 0; j < b.length; j++) out[i + j] += x * b[j]; }); return out; };
  const total = (k) => Array.from({ length: S }, (_, j) => law(who[k * S + j])).reduce(conv);
  assert.ok(who.length >= 3 * S);
  const x = thisWeek(U, { S, T: 3, me_t: 1, rows: Int32Array.from(who.slice(0, 3 * S)), orders: [...nobody, ...nobody, ...nobody], mine: lineup(1), mineOrders: nobody, mineOf: [0] }, { target: 1e-5 });
  const [A, M, B] = [0, 1, 2].map(total);
  let below = 0, a = 1, b = 1; // sum over my score of P(both rivals above it), half of a tie counted
  M.forEach((p, i) => { below += p * (a - A[i] / 2) * (b - B[i] / 2); a -= A[i]; b -= B[i]; });
  assert.ok(x, "smooth enough to work out");
  assert.ok(Math.abs(x.p[0] - below) < 5e-5 && Math.abs(x.chops[1] - below) < 5e-5, `${x.p[0]} worked out, ${below} by convolution`);
});

test("the standard errors are honest: repeats with other seeds spread as much as they say", async () => {
  const { sent } = await league("hurt"), P = inputs(sent.now), runs = Array.from({ length: 12 }, (_, s) => thisWeek(sent.U, P, { seed: 100 + s }));
  let ratio = 0;
  for (let t = 0; t < P.T; t++) {
    const m = runs.reduce((s, r) => s + r.chops[t], 0) / 12, v = runs.reduce((s, r) => s + (r.chops[t] - m) ** 2, 0) / 11;
    ratio += v / (runs.reduce((s, r) => s + r.se[t] ** 2, 0) / 12) / P.T;
  }
  assert.ok(ratio > 0.4 && ratio < 2, `variance between runs over the variance they report: ${ratio.toFixed(2)}`);
});

test("late in the week, when totals are lumpy, it says so and the run simulates", async () => {
  const raw = liveRaw(), left = Object.keys(raw.live.games).slice(-2); // two games still to finish
  for (const [id, g] of Object.entries(raw.live.games)) if (!left.includes(id)) Object.assign(g, { state: "post", frac_left: 0 });
  for (const g of raw.schedule) if (g.week === 3) g.status = left.includes(g.game_id) ? "in_game" : "complete";
  for (const [p, x] of Object.entries(raw.proj.season[3])) if (!left.includes(x.game)) raw.live.stats[p] = { game: x.game, stats: { fpts: x.stats.fpts } };
  const { r, sent, jobs } = await tapRun(raw, 6);
  assert.equal(thisWeek(sent.U, inputs(sent.now)), null);
  assert.ok(r.sims.week === 8000 && r.sims.lineups === 8000, "the smallest number of sims, at 1/160 of a full run");
  assert.deepEqual(jobs.filter(([k]) => ["exact", "week0", "week"].includes(k)).map(([k]) => k), ["exact", "week0", "week"], "not tried again for the lineups");
  assert.ok(r.standings.every((s) => s.p_chop_now >= 0 && s.p_chop_now <= 1) && r.sims.week_se < 0.01);
});
