// My bidding rule (rule.js) and how the engine follows it: the money curve, the exact odds behind every bid, the claims it
// makes in the next auction, whom it drops for them and who takes a roster spot.
import { test } from "node:test";
import assert from "node:assert/strict";
import { auction, dropOrder, nextAuction, pathsChunk, prepDyn } from "./reference-dynamic.js"; // (one auction at a time; auctions.test.js holds src/dynamic.js to it)
import { InlinePool } from "../src/pool.js";
import { Rng } from "../src/rng.js";
import { hAt, LADDER, lineupH, N_POINTS, planMoney, pointWorth, worthOf } from "../src/rule.js";
import { planRule } from "../src/run.js";
import { ndtr } from "../src/stats.js";
import { syntheticRaw } from "./synthetic.js";
import { tapRun } from "./tap.js";

const cache = {};
const league = (waived) => (cache[waived] ??= tapRun(syntheticRaw({ waived, budget: 200 }), 5));
const envOf = (sent, edit = () => {}) => { const d = structuredClone(sent.dyn); edit(d); return prepDyn(sent.U, d); };
/** A rule with money worth nothing: enough to look at the odds. */
const flat = (sent, B) => ({ budget: B, money: { id: "flat", B, M: new Float64Array((B + 1) * sent.U.W), gain: Float64Array.from({ length: sent.U.W * N_POINTS }, (_, k) => 0.005 * (k % N_POINTS)), H: null } });

test("the money curve: one auction is worked out exactly, and nothing is worth anything after the last", () => {
  // one player worth 0.2, whom some rival bids $1 to $10 on, evenly: $b beats him with chance (b - 0.5) / 10, $11 for sure
  const B = 30, win = LADDER.filter((b) => b < 11).map((b) => Math.max(0, (b - 0.5) / 10)), item = { v: 0.2, free: 0, win, sure: 11 };
  const M = planMoney([{ ai: 1, w: 1, items: [item] }], 2, B);
  assert.ok(M.subarray(B + 1).every((x) => x === 0), "money buys nothing after the last auction");
  for (let b = 0; b <= B; b++) assert.ok(Math.abs(M[b] - 0.2 * (b >= 11 ? 1 : win[b])) < 1e-12, `with $${b} left: ${M[b]}`); // leftovers are worthless: bid it all
  const free = planMoney([{ ai: 1, w: 1, items: [{ ...item, free: 0.4 }] }], 2, B);
  assert.ok(Math.abs(free[0] - 0.08) < 1e-12 && Math.abs(free[B] - 0.2) < 1e-12, "a player I may get for $0 is worth that much without a bid");
  const both = planMoney([{ ai: 1, w: 3, items: [item] }, { ai: 1, w: 1, items: [] }], 2, B);
  assert.ok(Math.abs(both[B] - 0.15) < 1e-12, "auctions count by their weight");
  // two auctions: with $11 the first of them can wait for the second, so money is worth the better of the two at each price
  const two = planMoney([{ ai: 1, w: 1, items: [item] }, { ai: 2, w: 1, items: [{ ...item, v: 0.5 }] }], 3, B);
  assert.ok(Math.abs(two[B + 1 + 11] - 0.5) < 1e-12 && Math.abs(two[22] - 0.7) < 1e-12 && two[11] >= 0.5 && two[11] < 0.52);
});

test("what more points are worth, and what a player adds over the starters I would have", () => {
  const rng = new Rng(4), m = Array.from({ length: 200_000 }, () => [10 + 20 * rng.normal(), 1]).flat(); // margins: normal, mean 10, sd 20
  const gain = pointWorth([[], m]); // nothing seen in the first week, the margins in the second
  assert.ok(gain.subarray(0, N_POINTS).every((x) => x === 0));
  for (const x of [1, 5, 15, 30]) assert.ok(Math.abs(worthOf(gain, 1, x) - Math.log(ndtr((10 + x) / 20) / ndtr(0.5))) < 0.004, `${x} points: ${worthOf(gain, 1, x)}`);
  assert.ok(worthOf(gain, 1, 30) < 6 * 0.8 * worthOf(gain, 1, 5), "thirty points are worth less than six times five");
  assert.ok(worthOf(gain, 1, 99) <= Math.log(1 / ndtr(0.5)) + 1e-3, "and never more than surviving for sure");
  assert.ok(Math.abs(worthOf(gain, 1, 2.5) - (worthOf(gain, 1, 2) + worthOf(gain, 1, 3)) / 2) < 1e-12);
  assert.ok(pointWorth([[-3, 1, 5, 3]])[3] === Math.log(4 / 3), "seasons count by their weight");
  const H = lineupH([[6, 0, 0, 0, 1, 10, 0, 0, 0, 1]]), qb = (x) => hAt(H, 0, 0, x); // two seasons: the weakest quarterback starts at 6, or at 10
  for (const [x, y] of [[6, 0], [10, 2], [14, 6]]) assert.ok(Math.abs(qb(x) - y) < 0.2, `mean of max(0, ${x} - 6) and max(0, ${x} - 10): ${qb(x)}`);
  const heavy = lineupH([[6, 0, 0, 0, 3, 10, 0, 0, 0, 1]]);
  assert.ok(Math.abs(hAt(heavy, 0, 0, 14) - 7) < 0.2, "seasons count by their weight");
});

/** planMoney written the obvious way: every dollar a level of its own. */
function everyDollar(auctions, nAuctions, B) {
  const M = Array.from({ length: nAuctions }, () => new Array(B + 1).fill(0));
  for (let a = nAuctions - 1; a > 0; a--) {
    const own = auctions.filter((x) => x.ai === a), n = own.reduce((t, x) => t + x.w, 0), sum = new Array(B + 1).fill(0);
    for (const { w, items } of own) {
      let J = [...M[a]];
      for (const { v, free, win, sure } of [...items].reverse()) J = J.map((j0, b) => {
        let best = free * v;
        for (let l = 1; l < win.length && LADDER[l] <= b; l++) best = Math.max(best, win[l] * (v + J[b - LADDER[l]] - j0));
        return j0 + (sure <= b ? Math.max(best, v + J[b - sure] - j0) : best);
      });
      J.forEach((x, b) => { sum[b] += w * x; });
    }
    M[a - 1] = n > 0 ? sum.map((x) => x / n) : [...M[a]];
  }
  return M;
}

test("money is priced dollar by dollar up to $299, and on about 200 levels beyond that, to the same curve", () => {
  const rng = new Rng(9), made = (B) => Array.from({ length: 25 }, (_, k) => ({ ai: 1 + (k % 5), w: 1 + (k % 3), items: Array.from({ length: 4 }, () => {
    const v = 0.3 * rng.random(), q = rng.random(), mid = (0.02 + 0.3 * rng.random()) * B, sure = Math.round((0.4 + 0.8 * rng.random()) * B); // one rival: bids or not, lognormally around mid, never as much as sure
    return { v, free: 0.3 * rng.random(), sure, win: LADDER.filter((b) => b < sure).map((b) => 1 - q + q * ndtr(Math.log(Math.max(b, 0.01) / mid))) };
  }).sort((p, r) => r.v - p.v) }));
  for (const [B, tol] of [[200, 1e-12], [1000, 0.01]]) {
    const auctions = made(B), M = planMoney(auctions, 6, B), want = everyDollar(auctions, 6, B);
    assert.equal(M.length, 6 * (B + 1), "a value for every whole dollar");
    let worst = 0;
    for (let a = 0; a < 6; a++) for (let b = 0; b <= B; b++) worst = Math.max(worst, Math.abs(M[a * (B + 1) + b] - want[a][b]));
    assert.ok(worst <= tol * want[0][B], `$${B}: off by ${worst} of ${want[0][B]}`);
  }
});

/** Play the auction of team kk's roster (or the pending one) C times with no bid of mine, and hand each result to `see`. */
function drawn(env, rule, kk, C, see) {
  nextAuction(env, rule, kk); // numbers the league's rosters
  const out = kk === null ? -1 : env.teams.indexOf(kk), ai = out < 0 ? 0 : 1, fut = out < 0 ? env.fut0 : env.futOf[0], alive = Int32Array.from([...Array(env.T).keys()].filter((t) => t !== out));
  const same = (a, b) => a.length === b.length && a.every((x, k) => x === b[k]), ids = env.baseRosters.map((r) => env.rosterOf.findIndex((x) => same(x, r)));
  const pool = out < 0 ? env.pendingPool : env.poolOf[ids[out]][0], none = { ...rule, forceIdx: new Float64Array(env.n) }, pr = new Rng(0);
  for (let c = 0; c < C; c++) {
    env.path++;
    env.claimNext.fill(0);
    Object.assign(pr, new Rng(77, c));
    const rid = Int32Array.from(ids), budget = Float64Array.from(env.budget0);
    auction(env, { seed: 5, ci: 1 }, c, ai, pool, alive, alive.length, rid, budget, fut, pr, [0, 0], false, none, env.weeks[0], true, [0, 0, 0, 0]);
    see(env.claimSets.find((e) => e.path === env.path), rid, pool);
  }
}

for (const waived of [false, true])
  test(`the chance a bid wins is what the rivals' claims give, player by player (${waived ? "a rival chopped this week" : "on waivers now"})`, async () => {
    const { sent, r, lg } = await league(waived), env = envOf(sent), kk = waived ? r.scenarios[0].rid : null, rule = flat(sent, lg.faab(5)), N = 6000;
    const next = nextAuction(env, rule, kk), steps = [1, 3, 8, 12, 17, 22, 27].filter((l) => l < LADDER.length), hits = next.map(() => steps.map(() => 0));
    drawn(env, rule, kk, N, (e, rid, pool) => {
      const top = new Map(pool.map((i) => [i, 0]));
      for (let k = 0; k < e.n; k++) top.set(e.P[k], Math.max(top.get(e.P[k]), e.B[k]));
      next.forEach((x, j) => steps.forEach((l, q) => { const t = top.get(x.i), b = LADDER[l]; hits[j][q] += t < b ? 1 : t === b ? 0.5 : 0; }));
    });
    const z = next.flatMap((x, j) => steps.map((l, q) => [x.win[l], hits[j][q] / N])).filter(([p]) => p > 0.01 && p < 0.99).map(([p, h]) => (h - p) / Math.sqrt((p * (1 - p)) / N));
    const rms = Math.sqrt(z.reduce((s, x) => s + x * x, 0) / z.length);
    assert.ok(z.length > 30 && rms < 1.5 && Math.max(...z.map(Math.abs)) < 4.2, `${z.length} chances, rms z ${rms.toFixed(2)}`);
  });

test("the chance a player is left for me at $0 is what the auction and the scramble after it give", async () => {
  const { sent, lg } = await league(false), rule = flat(sent, lg.faab(5)), z = [], N = 3000;
  for (const p of sent.dyn.base.pending_pool) { // one player on offer at a time: my other pickups don't get in the way
    const env = envOf(sent, (d) => { d.base.pending_pool = [p]; }), [x] = nextAuction(env, rule);
    if (!(x.free > 0)) continue;
    let got = 0;
    drawn(env, rule, null, N, (e, rid) => { got += env.rosterOf[rid[env.meT]].includes(x.i) ? 1 : 0; });
    z.push((got / N - x.free) / Math.sqrt((x.free * (1 - x.free)) / N));
  }
  assert.ok(z.length >= 3 && z.every((x) => Math.abs(x) < 3.5), `z ${z.map((x) => x.toFixed(1)).join(" ")}`);
});

for (const waived of [false, true])
  test(`the claims on the sheet are what the rule bids in the sims (${waived ? "a rival chopped this week" : "on waivers now"})`, async () => {
    const { lg, r, sent } = await league(waived), pool = new InlinePool();
    await pool.set("U", sent.U);
    await pool.set("dyn", sent.dyn);
    const rule = await planRule(pool, sent.U.W, lg.faab(5), 10), kk = waived ? r.scenarios[0].rid : null, ids = [...sent.dyn.ctx.ix.keys()];
    const force = Object.fromEntries(nextAuction(envOf(sent), rule, kk).map((x) => [ids[x.i], x.bid])), cond = waived ? { chopped0: kk } : {};
    assert.ok(Object.values(force).some((b) => b > 0));
    const [own, forced] = [{ ...rule, ...cond, trace: true }, { ...rule, ...cond, force, trace: true }].map((st) => pathsChunk(envOf(sent), { ci: 0, C: 100, seed: 5, settings: [st] })[0]);
    assert.deepEqual(own, forced);
    const { claims, players } = r.scenarios[0];
    assert.ok(claims.bids.length > 0 && claims.bids.every((b) => b.bid >= 1 && b.bid <= lg.faab(5) && b.p_get >= 0 && b.p_get <= 1) && claims.spend <= lg.faab(5));
    assert.deepEqual(players.filter((p) => p.bid > 0).map((p) => p.pid), claims.bids.map((b) => b.pid), "highest bid first");
    assert.equal(new Set(claims.drops.map((d) => d.pid)).size, Math.max(0, claims.bids.length - r.open_spots), "a drop for every claim past the open spots");
  });

test("a drop never takes the only player a lineup spot has, and injured reserve takes no spot until he is back", async () => {
  const { sent } = await league(true), env = envOf(sent), mine = env.baseRosters[env.meT], P = env.pos;
  const only = [0, 1, 2, 3].map((q) => mine.filter((i) => P[i] === q)).filter((l) => l.length === 1).map((l) => l[0]), drops = dropOrder(env, mine, 3, 1);
  assert.equal(new Set(drops).size, 3);
  assert.ok(drops.every((i) => mine.includes(i) && !only.includes(i)), `dropped ${drops}, only ones ${only}`);
  // a full roster wins the pending auction's best player: someone goes, unless one of his is parked on injured reserve
  const { sent: s2, lg } = await league(false), ids = [...s2.dyn.ctx.ix.keys()], me = lg.me, roster = s2.dyn.base.rosters[me], hurt = roster[0], h = s2.dyn.ctx.ix.get(hurt);
  const after = (edit) => {
    const e = envOf(s2, (d) => { d.ctx.spots = roster.length; edit(d); }), rule = { ...flat(s2, 200), force: Object.fromEntries(s2.dyn.base.pending_pool.map((p, k) => [p, k ? 0 : 200])) };
    e.budget0.fill(0);
    pathsChunk(e, { ci: 0, C: 1, seed: 1, settings: [{ ...rule, budget: 200 }] });
    return e.rosterOf.filter((r) => r.includes(s2.dyn.ctx.ix.get(s2.dyn.base.pending_pool[0])) && r.filter((i) => roster.includes(ids[i])).length >= roster.length - 1).map((r) => r.length);
  };
  assert.equal(Math.max(...after(() => {})), roster.length, "full: one in, one out");
  const out = (d) => { d.ctx.reserve = [hurt]; d.ctx.proj = d.ctx.proj.map((pw, w) => { const x = Float64Array.from(pw); if (w < 2) x[h] = 0; return x; }); };
  assert.equal(Math.max(...after(out)), roster.length + 1, "one of mine is on injured reserve: room for one more");
});
