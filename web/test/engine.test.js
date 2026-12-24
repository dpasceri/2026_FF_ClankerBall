// The simulator: a synthetic league through the whole pipeline (runs on CI), plus exact comparisons with the
// Python version on guillotine/data when it's there (it holds a real league, so those skip on CI).
import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { BidModel, bidCaps, gain, poolRanks, PRIOR } from "../src/auction.js";
import { bestLineup, League } from "../src/league.js";
import { fit } from "../src/model.js";
import { InlinePool } from "../src/pool.js";
import { render } from "../src/report.js";
import { PEEK_AT, peekCandidate, runAll } from "../src/run.js";
import { Rng } from "../src/rng.js";
import { erfc, ndtr, ndtri, pyRound, quantile } from "../src/stats.js";
import { GDIR, HAVE_DATA, loadLocal, PY } from "./local-data.js";
import { syntheticRaw } from "./synthetic.js";

test("normal CDF, its inverse and quantiles", () => {
  assert.ok(Math.abs(ndtr(1.959963984540054) - 0.975) < 2e-7);
  assert.ok(Math.abs(erfc(0) - 1) < 2e-7);
  for (const p of [1e-6, 0.01, 0.3, 0.5, 0.9, 0.999999]) assert.ok(Math.abs(ndtr(ndtri(p)) - p) < 1e-7 * Math.max(1, p * 10));
  assert.equal(quantile([3, 1, 2, 4], 0.5), 2.5);
  assert.equal(pyRound(2.5), 2);
  assert.equal(pyRound(3.5), 4);
});

test("random numbers: same seeds, same stream; normals look normal", () => {
  const a = new Rng(1, 2), b = new Rng(1, 2), c = new Rng(1, 3);
  assert.equal(a.random(), b.random());
  assert.notEqual(new Rng(1, 2).random(), c.random());
  let s = 0, s2 = 0;
  const n = 200000;
  for (let i = 0; i < n; i++) {
    const z = a.normal();
    s += z;
    s2 += z * z;
  }
  assert.ok(Math.abs(s / n) < 0.01 && Math.abs(s2 / n - 1) < 0.01);
});

test("a synthetic league runs end to end and the sheet renders", async () => {
  const raw = syntheticRaw();
  const lg = new League(raw, 5);
  assert.deepEqual(lg.alive(), [3, 4, 5, 6, 7, 8]);
  assert.ok(lg.pending && lg.pending.rid === 2);
  const r = await runAll(lg, new InlinePool(), { k: 160 });
  const sum = (xs) => xs.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum(r.power.map((s) => s.p_win)) - 1) < 1e-9 && Math.abs(sum(r.power.map((s) => s.p_win_policy)) - 1) < 1e-9, "someone wins every season");
  assert.ok(Math.abs(sum(r.standings.map((s) => s.p_chop_now)) - 1) < 1e-9, "someone is chopped this week");
  assert.ok(r.bid_model.prior, "6 bids is too few to fit, so the prior is used");
  assert.ok(r.lineups.length > 0 && r.moves.length > 0 && r.scenarios.length === 1 && r.scenarios[0].claims);
  for (const d of r.budgets) assert.ok(d.p_win >= 0 && d.p_win <= 1);
  const html = render(r);
  assert.match(html, /manager5 chop sheet/i);
  assert.doesNotMatch(html, /undefined|NaN%|\[object Object\]/);
});

test("a peek at next week: the week under way counts as over with the assumed team chopped", () => {
  const raw = syntheticRaw({ waived: true });
  const now = new League(raw, 5);
  assert.equal(now.pending, null);
  assert.equal(now.week, 3);
  const lg = new League(raw, 5, { assumeChopped: { rid: 3, p_chop: 0.97 } });
  assert.equal(lg.week, 4);
  assert.equal(lg.live, null);
  assert.deepEqual(lg.alive(), [4, 5, 6, 7, 8]);
  assert.ok(lg.pending.assumed && lg.pending.rid === 3 && lg.pending.p_chop === 0.97);
  assert.deepEqual(lg.pending.pool, lg.players(3));
  // the data isn't touched: the same raw still gives the week as it stands
  assert.deepEqual(new League(raw, 5).alive(), [3, 4, 5, 6, 7, 8]);
  const peek = (r, opt) => () => new League(r, 5, { assumeChopped: { rid: 3, p_chop: 0.97, ...opt } });
  assert.throws(peek(raw, { rid: 5 }), /your own chop/);
  assert.throws(peek(raw, { rid: 2 }), /isn't alive/);
  assert.throws(peek(syntheticRaw()), /already on waivers/); // the week-2 chop's auction hasn't run
  const last = syntheticRaw({ waived: true });
  last.meta.final_week = 3;
  assert.throws(peek(last), /no week under way/);
});

test("peekCandidate offers the peek only for a rival at 95% or more, mid-week, with a week to come", () => {
  const lg = new League(syntheticRaw({ waived: true }), 5);
  const r = (p, meTop = false) => ({ standings: [{ rid: 3, owner: "manager3", p_chop_now: meTop ? 1 - p : p, me: false },
    { rid: 5, owner: "manager5", p_chop_now: meTop ? p : 1 - p, me: true }] });
  assert.deepEqual(peekCandidate(lg, r(0.95)), { rid: 3, owner: "manager3", p_chop: 0.95, week: 4 });
  assert.equal(PEEK_AT, 0.95);
  assert.equal(peekCandidate(lg, r(0.949)), null);
  assert.equal(peekCandidate(lg, r(0.99, true)), null, "not when it's me");
  assert.equal(peekCandidate(new League(syntheticRaw(), 5), r(0.99)), null, "not with an auction pending");
  const done = syntheticRaw({ waived: true });
  for (const g of done.schedule) if (g.week === 3) g.status = "complete";
  assert.equal(new League(done, 5).week, 3, "the games are over but nobody has been chopped yet: still this week");
  assert.ok(peekCandidate(new League(done, 5), r(0.99)));
  done.tx[3].push({ type: "chopped", status: "complete", status_updated: 3000, roster_ids: [3], drops: {}, adds: null });
  assert.equal(new League(done, 5).week, 4);
  assert.equal(peekCandidate(new League(done, 5), r(0.99)), null, "not once the sheet is on next week");
  const last = syntheticRaw({ waived: true });
  last.meta.final_week = 3;
  assert.equal(peekCandidate(new League(last, 5), r(0.99)), null, "not in the final week");
});

test("a peek runs end to end: next week's sheet, with the assumed team's roster as the only auction", async () => {
  const lg = new League(syntheticRaw({ waived: true }), 5, { assumeChopped: { rid: 3, p_chop: 0.97 } });
  const r = await runAll(lg, new InlinePool(), { k: 160 });
  const sum = (xs) => xs.reduce((a, b) => a + b, 0);
  assert.equal(r.week, 4);
  assert.deepEqual(r.weeks, [4, 5, 6, 7]);
  assert.equal(r.live, null);
  assert.deepEqual(r.pending, { owner: "manager3", n: r.pending.n, assumed: true, p_chop: 0.97 });
  assert.ok(!r.standings.some((s) => s.rid === 3));
  assert.ok(Math.abs(sum(r.standings.map((s) => s.p_chop_now)) - 1) < 1e-9);
  assert.equal(r.scenarios.length, 1);
  const sc = r.scenarios[0];
  assert.ok(sc.rid === 3 && sc.known === false && sc.assumed === true && sc.p_chop === 0.97);
  assert.ok(sc.players.length > 0 && sc.players.every((p) => lg.players(3).includes(p.pid)));
  assert.ok(!r.moves.some((m) => lg.players(3).includes(m.add)), "his players are in the auction, not free agents");
  const html = render(r);
  assert.match(html, /week 4 of 7 · peek: assumes manager3 is chopped in week 3/);
  assert.match(html, /Auction: if manager3 is chopped <small>97\.0% likely in week 3, assumed chopped/);
  assert.doesNotMatch(html, /was chopped|on waivers now|undefined|NaN%|\[object Object\]/);
});

test("the bid model starts from the prior, learns from the league's bids and scales with its FAAB", () => {
  const model = (opts, scale = 1) => {
    const raw = syntheticRaw({ ...opts, budget: 200 * scale });
    for (const t of raw.tx[1]) if (t.type === "waiver") t.settings.waiver_bid *= scale;
    return new BidModel(new League(raw, 5));
  };
  const none = model({ bids: 0 });
  assert.equal(none.rows.length, 0);
  PRIOR.a.forEach((a, i) => assert.ok(Math.abs(none.a[i] - a) < 1e-9, "no bids: the prior's odds"));
  PRIOR.beta.forEach((b, i) => assert.ok(Math.abs(none.beta[i] - b) < 1e-9, "and sizes"));
  assert.ok(none.prior && Math.abs(none.sigma - PRIOR.sigma) < 1e-12);
  const bm = model({ bids: 13 });
  assert.equal(bm.rows.length, 7 * 13); // the week-1 roster's 13 players, 7 teams left (the week-2 one is still on waivers)
  assert.equal(bm.rows.filter((r) => r.bid > 0).length, 13, "bids on players the winners hold now count");
  assert.ok(bm.rows.every((r) => r.cap === 200 && r.rank >= 1 && r.rank <= 13));
  assert.equal(bm.prior, true); // 13 < 20: the sheet says so
  assert.ok(bm.beta.some((b, i) => Math.abs(b - PRIOR.beta[i]) > 0.01), "13 bids already move it");
  assert.ok(bm.v[3] > 0 && bm.v[2] < 0 && bm.u[3] !== 0, "and tell managers apart");
  // a league with 5x the FAAB and 5x the bids has the same odds and 5x the prices
  const big = model({ bids: 13 }, 5);
  for (const g of [0, 3, 8]) {
    assert.ok(Math.abs(big.p_bid(3, g, 2) - bm.p_bid(3, g, 2)) < 1e-9);
    assert.ok(Math.abs(big.median_bid(3, g, 700, 2) / bm.median_bid(3, g, 140, 2) - 5) < 1e-6);
  }
});

test("nobody bids more than it takes to beat the richest other team; ties share a rank", () => {
  assert.deepEqual([...bidCaps(new Map([[1, 200], [2, 60], [3, 99], [4, 0]]))], [[1, 100], [2, 60], [3, 99], [4, 0]]);
  assert.deepEqual([...bidCaps(new Map([[1, 80], [2, 80]]))], [[1, 80], [2, 80]]);
  assert.deepEqual([...bidCaps(new Map([[1, 14], [2, 0]]))], [[1, 1], [2, 0]]); // $1 is enough against teams with nothing
  assert.deepEqual([...bidCaps(new Map([[1, 14]]))], [[1, 1]]);
  assert.deepEqual([...poolRanks([0, 7, 0, 9, 0])], [4, 2, 4, 1, 4]);
});

test("claims stop at the richest rival's FAAB plus $1", async () => {
  const raw = syntheticRaw({ budget: 200, waived: true });
  for (const r of raw.rosters) if (r.roster_id !== 5) r.settings.waiver_budget_used = r.roster_id === 7 ? 180 : 190; // 7 has $20, the others $10
  const r = await runAll(new League(raw, 5), new InlinePool(), { k: 160 });
  const top = r.scenarios.filter((sc) => sc.claims).map((sc) => [sc.rid === 7 ? 11 : 21, Math.max(0, ...sc.claims.bids.map((b) => b.bid))]);
  assert.ok(top.length >= 3 && top.every(([cap, bid]) => bid <= cap), `caps and highest bids: ${top.join(" | ")}`);
  assert.ok(top.some(([cap, bid]) => bid === cap), "with $200 against $20, the best players are worth the sure bid");
});

// ---- against the Python version on the real league snapshot (local only)
const PY_REF = `
import json, sys
sys.path.insert(0, sys.argv[1])
from common import *
import auction, model
lg = League()
rows = model.calibration_rows(lg)
bm = auction.BidModel(lg)
teams = lg.alive()
out = {
  "me": lg.me, "week": lg.week, "alive": teams, "n_calib": len(rows),
  "lineups": {str(t): [p for _, p in best_lineup(lg.slots, [(lg.proj_pts(p, lg.week), p, lg.pos(p)) for p in lg.players(t)])] for t in teams},
  "beta": bm.beta.tolist(), "sigma": bm.sigma, "a": bm.a.tolist(), "u": {str(k): v for k, v in bm.u.items()}, "v": {str(k): v for k, v in bm.v.items()},
  "gains": [round(auction.gain(lg, lg.players(t), p, lg.week, lg.week + 3), 9) for t in teams for p in lg.players(teams[0])[:3]],
  "faab": {str(t): lg.faab(t) for t in teams},
}
print(json.dumps(out))
`;

test("matches Python on the local league snapshot", { skip: !HAVE_DATA && "no guillotine/data" }, () => {
  const py = JSON.parse(execFileSync(PY, ["-c", PY_REF, GDIR], { cwd: GDIR, env: { ...process.env, GSIM_THREADS: "1" } }).toString());
  const lg = new League(loadLocal(), py.me);
  assert.equal(lg.week, py.week);
  assert.deepEqual(lg.alive(), py.alive);
  for (const t of py.alive) {
    const lu = bestLineup(lg.slots, lg.players(t).map((p) => [lg.projPts(p, lg.week), p, lg.pos(p)])).map(([, p]) => p);
    assert.deepEqual(lu, py.lineups[t], `team ${t} lineup`);
    assert.equal(lg.faab(t), py.faab[t]);
  }
  const { report } = fit(lg);
  assert.equal(report.copula.n_obs, py.n_calib);
  const bm = new BidModel(lg);
  bm.beta.forEach((b, i) => assert.ok(Math.abs(b - py.beta[i]) < 1e-9, "bid size coefficients"));
  assert.ok(Math.abs(bm.sigma - py.sigma) < 1e-9);
  bm.a.forEach((a, i) => assert.ok(Math.abs(a - py.a[i]) < 1e-9, "bid participation coefficients"));
  for (const [rid, v] of Object.entries(py.v)) assert.ok(Math.abs(bm.vm.get(+rid) - v) < 1e-9);
  for (const [rid, u] of Object.entries(py.u)) assert.ok(Math.abs(bm.um.get(+rid) - u) < 1e-9);
  const gains = py.alive.flatMap((t) => lg.players(py.alive[0]).slice(0, 3).map((p) => pyRound(gain(lg, lg.players(t), p, lg.week, lg.week + 3), 9)));
  assert.deepEqual(gains, py.gains);
});
