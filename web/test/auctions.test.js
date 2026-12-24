// The season-with-auctions engine (dynamic.js: weighted paths, settings played as a tree) against the plain one
// (reference-dynamic.js: one path at a time, every score drawn), which plays the same rules and follows the same bidding
// rule. Same averages, within noise, for every total of every kind of setting; and worth the trouble (a path beats a plain
// one by a margin). Then what can be checked exactly: the rule's own bids, the rivals' claims against their distribution,
// and what the pilots keep. Seeds are fixed, so each run of these tests sees the same draws.
import { test } from "node:test";
import assert from "node:assert/strict";
import * as fast from "../src/dynamic.js";
import { InlinePool } from "../src/pool.js";
import { dynamicShort, planRule, runDynamic } from "../src/run.js";
import { LADDER } from "../src/rule.js";
import * as plain from "./reference-dynamic.js";
import { liveRaw, syntheticRaw } from "./synthetic.js";
import { tapRun } from "./tap.js";

const { spreadSE } = fast, cache = {}, RAW = { pending: () => syntheticRaw(), waived: () => syntheticRaw({ waived: true }), live: liveRaw };
const league = (name) => (cache[name] ??= tapRun(RAW[name](), 5).then(async (x) => {
  const pool = new InlinePool(), { me, budget } = x.sent.dyn.base;
  for (const k of ["U", "dyn"]) await pool.set(k, x.sent[k]);
  return { ...x, rule: await planRule(pool, x.sent.U.W, budget[me], 8) };
}));
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length, rmsOf = (xs) => Math.sqrt(mean(xs.map((x) => x * x))), maxOf = (xs) => Math.max(...xs.map(Math.abs));
const zOf = (x, y) => (mean(x) - mean(y)) / Math.hypot(spreadSE(x), spreadSE(y));

/** Settings of every kind the sheet uses, and a few it doesn't. */
function kinds({ base, ctx }, U, rule) {
  const { teams, budget, me, pending_pool, rosters, weeks } = base, { ix, rosVal } = ctx, B = budget[me], out = teams.find((t) => t !== me);
  const ros = (p) => rosVal[0][ix.get(p)], pids = [...ix.keys()], [p, q] = [...(pending_pool ?? rosters[out])].sort((a, b) => ros(b) - ros(a)), low = [...rosters[me]].sort((a, b) => ros(a) - ros(b))[0];
  const first = pending_pool ? {} : { chopped0: out }, mult = { m_early: 0.75, m_late: 1.5, switch_week: weeks[1], budget: B }, mine = { ...rule, budget: B };
  // the free agents my own lineups can start without a move, by how many points over my weakest they'd be good for
  const k = teams.indexOf(me) % fast.FA_DEPTH, stay = rosters[me].filter((x) => x !== low), stream = new Map();
  (base.fa ?? []).forEach((byPos, w) => byPos.forEach((list, P) => {
    const own = stay.map((x) => ix.get(x)).filter((i) => ctx.posIdx[i] === P).map((i) => ctx.proj[w][i]), i = list[k];
    if (i !== undefined) stream.set(i, (stream.get(i) ?? 0) + Math.max(0, ctx.proj[w][i] - Math.max(0, ...own)));
  }));
  const fa = [...stream].sort((a, b) => b[1] - a[1]).map(([i]) => pids[i]);
  return [mine, mult, { ...mine, budget: 0 }, { ...mine, budget: 30 }, { ...mine, rival_boost: [0.7, 0.3] }, { ...mult, rival_boost: [0.7, 0.3] },
    { ...mine, ...first, force: { [p]: 0, [q]: 0 } }, { ...mine, ...first, force: { [p]: 30, [q]: 15 }, trace: true }, { ...mult, ...first, force: { [p]: 60 } },
    { ...mine, roster: stay }, ...fa.slice(0, 2).map((x) => ({ ...mine, roster: [...stay, x] })), // drop a player; add a free agent my lineups could start anyway (once, not twice)
    { ...mine, track_all: true }, { ...mult, track_all: true, fitted_me: true }];
}

/** Two of my players and two of a rival's on injured reserve, back with a projection in the third week: more on the roster than spots then. */
function hurt({ base, ctx }) {
  for (const t of [base.me, base.teams.find((x) => x !== base.me)])
    for (const p of [...base.rosters[t]].sort((a, b) => ctx.rosVal[0][ctx.ix.get(b)] - ctx.rosVal[0][ctx.ix.get(a)]).slice(3, 5)) {
      const i = ctx.ix.get(p);
      ctx.reserve.push(p);
      ctx.proj[0][i] = ctx.proj[1][i] = 0;
      ctx.rosVal[0][i] = ctx.rosVal[1][i] = ctx.rosVal[2][i];
    }
  ctx.spots = Math.max(...base.teams.map((t) => base.rosters[t].length)) - 1;
}

for (const [name, edit, label] of [["pending"], ["waived"], ["live"], ["pending", (d) => { d.base.fa = null; }, "no free agents, no pickups"], ["waived", ({ base: b }) => { for (const t of b.teams) b.budget[t] = 0; }, "everybody broke"], ["waived", hurt, "injured reserve"]])
  test(`auction seasons agree with plain ones, and a path is worth several (${name}${label ? `, ${label}` : ""})`, async () => {
    const { sent, rule } = await league(name), dyn = structuredClone(sent.dyn), C = 64, D = 200, a = [], p = [];
    if (edit) edit(dyn);
    const settings = kinds(dyn, sent.U, rule), A = fast.prepDyn(sent.U, dyn), P = plain.prepDyn(sent.U, dyn);
    for (let ci = 0; ci < 40; ci++) a.push(fast.pathsChunk(A, { ci, C, seed: 8, settings }));
    for (let ci = 0; ci < 50; ci++) p.push(plain.pathsChunk(P, { ci, C: D, seed: 9, settings }));
    const z = [], worth = [], pairs = [];
    const check = (what, get, list, rare = true) => {
      const x = a.map((r) => get(r) / C), y = p.map((r) => get(r) / D), sx = spreadSE(x), sy = spreadSE(y);
      if (sx < 1e-9 && sy < 1e-9) return assert.ok(Math.abs(mean(x) - mean(y)) < 1e-9, `${what} never varies, and is the same`);
      if (rare && Math.abs(mean(y)) * p.length * D < 400) return null; // (a job sees too few of a rarer event for its count to be near normal)
      z.push([zOf(x, y), what]);
      if (list && sx > 0) list.push((sy * sy * p.length * D) / (sx * sx * a.length * C));
      return null;
    };
    settings.forEach((st, i) => {
      for (const k of ["wins", "weeks", "spent", "studs"]) check(`${k} of ${i}`, (r) => r[i][k], k === "wins" && !st.track_all ? worth : null);
      if (st.track_all) for (const k of ["win_by", "weeks_by", "league_spend", "top_price", "burned"]) a[0][i][k].forEach((_, j) => check(`${k} ${j} of ${i}`, (r) => r[i][k][j]));
      else if (i > 0) check(`wins of ${i} less 0`, (r) => r[i].wins - r[0].wins, pairs, false);
      if (st.trace) for (const set of new Set(p.flatMap((r) => Object.keys(r[i].sets)))) [0, 1, 2].forEach((c) => check(`set ${set} [${c}] of ${i}`, (r) => (r[i].sets[set] ?? [0, 0, 0])[c]));
    });
    const zs = z.map((x) => x[0]), worst = z.reduce((q, x) => (Math.abs(x[0]) > Math.abs(q[0]) ? x : q)), med = (xs) => xs.sort((x, y) => x - y)[xs.length >> 1];
    // (the limits are from the plain engine against itself at these sizes, 24 times: rms 0.78 to 1.54, worst 3.9. A free agent
    // counted twice in one setting's lineups gave 3.9 and 37. The numbers move together, so the rms of one run says little: the
    // injured reserve case came out at 1.60 here once and at 0.79 on 224,000 plain and 51,200 of these seasons)
    assert.ok(z.length > 50 && rmsOf(zs) < 2 && Math.abs(worst[0]) < 4.3, `z-scores against plain seasons look like noise (rms ${rmsOf(zs).toFixed(2)} of ${z.length}, worst ${worst[0].toFixed(2)}: ${worst[1]})`);
    assert.ok(med(worth) > 4, `a path is worth ${med(worth).toFixed(1)} plain ones for a win chance`);
    if (label !== "everybody broke") assert.ok(med(pairs) > 4, `and ${med(pairs).toFixed(1)} for a difference between two settings`);
  });

test("a setting's sums don't depend on what else is in the job", async () => {
  for (const name of ["pending", "waived", "live"]) {
    const { sent, rule } = await league(name), settings = kinds(sent.dyn, sent.U, rule), job = { ci: 1, C: 25, seed: 7 }, solo = fast.prepDyn(sent.U, sent.dyn), all = fast.pathsChunk(fast.prepDyn(sent.U, sent.dyn), { ...job, settings });
    settings.forEach((st, i) => assert.deepEqual(all[i], fast.pathsChunk(solo, { ...job, settings: [st] })[0], `setting ${i} (${name})`));
  }
});

test("the rule bids the same in both engines, dollar for dollar", async () => {
  for (const name of ["pending", "waived"]) {
    const { sent, rule } = await league(name), { me, teams } = sent.dyn.base, A = fast.prepDyn(sent.U, sent.dyn), P = plain.prepDyn(sent.U, sent.dyn);
    let bids = 0;
    for (const out of name === "pending" ? [null] : teams.filter((t) => t !== me)) for (const budget of [rule.budget, 40, 9]) for (const rival_boost of [undefined, [0.7, 0.3]]) {
      const x = fast.nextAuction(A, { ...rule, budget, rival_boost }, out), y = plain.nextAuction(P, { ...rule, budget, rival_boost }, out);
      assert.deepEqual(x.map((r) => [r.i, r.bid]), y.map((r) => [r.i, r.bid]));
      x.forEach((r, j) => assert.ok(Math.abs(r.v - y[j].v) < 1e-12 && Math.abs(r.free - y[j].free) < 1e-5 && r.win.every((w, l) => Math.abs(w - y[j].win[l]) < 1e-5)));
      bids += x.filter((r) => r.bid > 0).length;
    }
    assert.ok(bids > 10);
    const all = Array.from({ length: sent.U.n }, (_, i) => i), f = fast.faWorth(A, rule, all), g = plain.faWorth(P, rule, all);
    assert.ok(all.every((i) => Math.abs(f[i] - g[i]) < 1e-12));
    for (const r of P.baseRosters) for (const w1 of [0, 1, 2]) assert.deepEqual(fast.dropOrder(A, r, 6, w1), plain.dropOrder(P, r, 6, w1));
    const dyn = structuredClone(sent.dyn);
    hurt(dyn);
    const A2 = fast.prepDyn(sent.U, dyn), P2 = plain.prepDyn(sent.U, dyn);
    for (const r of P2.baseRosters) for (const w1 of [0, 1, 2]) assert.deepEqual(fast.dropOrder(A2, r, 20, w1), plain.dropOrder(P2, r, 20, w1), "players on injured reserve stay until they're back");
  }
});

test("the chance a bid wins is the chance it beats the claims the rivals are drawn", async () => {
  for (const [name, rival_boost] of [["pending"], ["waived", [0.7, 0.3]]]) {
    const { sent, rule } = await league(name), { me, teams } = sent.dyn.base, out = name === "pending" ? null : teams.find((t) => t !== me), A = fast.prepDyn(sent.U, sent.dyn), first = out === null ? 0 : 1;
    const st = { ...rule, rival_boost }, exact = fast.nextAuction(A, st, out), top = [], n = 200 * 64;
    const onAuction = (f) => { // the best claim on each player; claims are kept best first
      if (f.ai !== first) return;
      const t = new Float64Array(f.nPool);
      for (let q = f.nc - 1; q >= 0; q--) t[f.J[q]] = f.B[q];
      top.push(t);
    };
    for (let ci = 0; ci < 200; ci++) fast.pathsChunk(A, { ci, C: 64, seed: 6, settings: [{ ...st, ...(out === null ? {} : { chopped0: out }) }], onAuction });
    assert.equal(top.length, n);
    const z = [];
    exact.forEach(({ win }, j) => LADDER.forEach((b, l) => {
      const p = win[l], m = mean(top.map((t) => (b === 0 ? +(t[j] === 0) : t[j] < b ? 1 : t[j] === b ? 0.5 : 0)));
      if (p * (1 - p) * n > 50) z.push((m - p) / Math.sqrt((p * (1 - p)) / n)); // (ties make it vary a little less than that)
    }));
    assert.ok(z.length > 100 && rmsOf(z) < 1.2 && maxOf(z) < 4.3, `${name}: rms ${rmsOf(z).toFixed(2)}, max ${maxOf(z).toFixed(2)} of ${z.length}`);
  }
});

test("pilots keep the same as plain ones do, by weight", async () => {
  const { sent, rule } = await league("waived"), A = fast.prepDyn(sent.U, sent.dyn), P = plain.prepDyn(sent.U, sent.dyn);
  const job = { setting: { m_early: 0.75, m_late: 0.75, switch_week: 0, budget: rule.budget }, gain: rule.money.gain, H: rule.money.H };
  const sums = (r, C) => { // per season: chance to be there, to survive, to be close, starters; and auctions, their players' worth and prices
    const x = [], add = (get, xs, step) => { let t = 0; for (let k = 0; k < xs.length; k += step) t += get(k); x.push(t / C); };
    r.margins.forEach((m) => { add((k) => m[k + 1], m, 2); add((k) => (m[k] >= 0 ? m[k + 1] : 0), m, 2); add((k) => Math.max(0, 1 - Math.abs(m[k]) / 12) * m[k + 1], m, 2); });
    r.weak.forEach((m) => { for (let q = 0; q < 4; q++) add((k) => Math.min(m[k + q], 40) * m[k + 4], m, 5); });
    for (let ai = 1; ai < sent.U.W; ai++) {
      const own = r.auctions.filter((a) => a.ai === ai), by = (get) => x.push(own.reduce((s, a) => s + a.w * a.items.reduce((t, it) => t + get(it), 0), 0) / C);
      x.push(own.reduce((s, a) => s + a.w, 0) / C);
      by(() => 1); by((it) => it.v); by((it) => it.free); by((it) => it.win[Math.min(4, it.win.length - 1)]); by((it) => it.sure);
    }
    return x;
  };
  const a = Array.from({ length: 60 }, (_, ci) => sums(fast.pilotChunk(A, { ...job, ci, C: 64, seed: 3 }), 64)), p = Array.from({ length: 60 }, (_, ci) => sums(plain.pilotChunk(P, { ...job, ci, C: 200, seed: 4 }), 200));
  const z = a[0].map((_, k) => [a.map((r) => r[k]), p.map((r) => r[k])]).filter(([x, y]) => spreadSE(x) > 1e-9 || spreadSE(y) > 1e-9).map(([x, y]) => zOf(x, y));
  assert.ok(z.length > 40 && rmsOf(z) < 1.4 && maxOf(z) < 4, `rms ${rmsOf(z).toFixed(2)}, max ${maxOf(z).toFixed(2)} of ${z.length}`);
  assert.ok(fast.pilotChunk(A, { ...job, ci: 0, C: 64, seed: 3, keep: 10 }).auctions.length < fast.pilotChunk(A, { ...job, ci: 0, C: 64, seed: 3 }).auctions.length / 3, "keep: auctions of the first seasons only");
});

test("a run measures what its auction seasons were worth and draws more when that falls short", async () => {
  const { sent, rule } = await league("waived"), settings = kinds(sent.dyn, sent.U, rule).slice(0, 3), pool = new InlinePool();
  for (const k of ["U", "dyn"]) await pool.set(k, sent[k]);
  const parts = await pool.map("paths", Array.from({ length: 16 }, (_, ci) => ({ ci, C: 64, seed: 2, settings })));
  const easy = dynamicShort(settings, parts, 1000), hard = dynamicShort(settings, parts, 1e6);
  assert.ok(easy > 0 && easy < 1 && hard > 1 && Math.abs(hard / easy - 1000) < 1e-6);
  const ok = await runDynamic(pool, settings, { paths: 1024, plain: 1000 }, 2), more = await runDynamic(pool, settings, { paths: 1024, plain: 1e6 }, 2);
  assert.deepEqual([ok[0].n, more[0].n], [1024, 4096], "topped up, to the cap");
  assert.ok(more[0].se < ok[0].se);
  assert.equal(ok[0].p_win, fast.summarize(settings, parts)[0].p_win, "from the same jobs");
});

test("which free agents a team can start doesn't hang on its place in the league's list", async () => {
  const { sent } = await league("waived"), { teams } = sent.dyn.base, setting = [{ budget: sent.dyn.base.budget[sent.dyn.base.me], track_all: true, fitted_me: true }];
  const wins = (order) => { // by team: the jobs' win chances
    const d = structuredClone(sent.dyn);
    d.base.teams = order;
    d.base.week0Idx = null;
    const env = fast.prepDyn(sent.U, d), parts = Array.from({ length: 60 }, (_, ci) => fast.pathsChunk(env, { ci, C: 64, seed: 15, settings: setting })[0]);
    return new Map(order.map((t, j) => [t, parts.map((p) => p.win_by[j] / p.n)]));
  };
  const a = wins(teams), b = wins([...teams.slice(1), teams[0]]), z = teams.map((t) => zOf(a.get(t), b.get(t)));
  assert.ok(rmsOf(z) < 1.8 && maxOf(z) < 4, `z-scores by team: ${z.map((x) => x.toFixed(1))}`);
});
