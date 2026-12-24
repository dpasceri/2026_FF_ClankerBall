// Run every sim and build the results object, which report.js renders as the cheat sheet.
import { bidCaps, BidModel, faabHistory, gain, poolRanks, priceBacktest, topRivalCdf, topRivalQuantile } from "./auction.js";
import { dropOrder, FA_DEPTH, faWorth, nextAuction, prepDyn, spreadSE, summarize } from "./dynamic.js";
import { bestLineup, POS } from "./league.js";
import { fit, PlayerModel } from "./model.js";
import { lineupH, planMoney, pointWorth } from "./rule.js";
import { CHUNK, enumerateLineups, Universe } from "./sim.js";
import { pyRound, searchsorted } from "./stats.js";
import { TARGET_SE } from "./week.js";

// This week's own numbers are worked out (week.js), each to a standard error of about TARGET_SE. When too little of the
// week is left for that, they come from plain sims of the week alone: this many for the odds, and for the lineups
export const WEEK_SIMS = [640_000, 480_000];
// Season-with-auctions sims by stage: paths per setting, and the plain paths they have to be worth. Every run measures
// whether they were (dynamicShort) and draws more, up to PATH_MAX times as many, when they were not.
export const PATHS = { budgets: { paths: 4096, plain: 10_000 }, power: { paths: 8192, plain: 20_000 }, claims: { paths: 4096, plain: 16_000 } };
const PATH_JOB = 64, PATH_MAX = 4, CHECK_JOBS = 16; // CHECK_JOBS: jobs it takes to measure the error
// Pilot seasons per round for my bidding rule (planRule), and how many of them money is priced on. Rules planned from
// different pilots win within 0.2 points of each other, and so do rules planned from half as many.
export const PILOT = { rounds: 3, paths: 1024, keep: 512 };
const PILOT_START = { m_early: 0.75, m_late: 0.75, switch_week: 0 }; // what the first two rounds bid: 0.75x the bid the model expects
const EXACT_COST = 0.6; // what working the week out costs, in progress units (see runAll)
const FA_TRY = 4, FA_NOW = 1; // free agents tried in full seasons: the best for the season, and the best cover for this week
export const PEEK_AT = 0.95; // a rival this likely to be chopped this week makes next week worth a look

/**
 * The rival this week has all but chopped, from a finished run: {rid, owner, p_chop, week} (week = the one to peek at),
 * or null. Only while a week is under way, with no chopped roster on waivers and a week after it.
 */
export function peekCandidate(lg, r) {
  if (lg.pending || lg.week !== lg.leg || lg.week >= lg.final_week) return null;
  const top = r.standings.reduce((a, b) => (b.p_chop_now > a.p_chop_now ? b : a));
  return top.p_chop_now >= PEEK_AT && !top.me ? { rid: top.rid, owner: top.owner, p_chop: top.p_chop_now, week: lg.week + 1 } : null;
}

export function faCandidates(lg, exclude, perPos = { QB: 3, RB: 10, WR: 10, TE: 6 }) {
  const rostered = lg.rostered();
  for (const p of exclude) rostered.add(p);
  const pool = {};
  for (const [pid, inf] of Object.entries(lg.info)) {
    if (rostered.has(pid) || !POS.includes(inf.pos) || !inf.team) continue;
    let ros = 0;
    for (let w = lg.week; w <= lg.final_week; w++) ros += lg.projPts(pid, w);
    (pool[inf.pos] ||= []).push([ros, pid]);
  }
  // Python sorts (ros, pid) tuples descending: ties on ros go to the larger pid string
  return Object.entries(perPos).flatMap(([P, k]) =>
    (pool[P] || []).sort((a, b) => b[0] - a[0] || (a[1] < b[1] ? 1 : a[1] > b[1] ? -1 : 0)).slice(0, k).map((x) => x[1]));
}

/** Dropped since the last waiver run (still on waivers), plus a pending chopped roster. */
export function onWaivers(lg) {
  const all = Object.values(lg.tx).flat();
  const runs = all.filter((t) => t.type === "waiver").map((t) => t.status_updated);
  const last = runs.length ? Math.max(...runs) : 0;
  const out = new Set();
  for (const t of all) if (t.status_updated > last) for (const p of Object.keys(t.drops || {})) out.add(p);
  for (const p of (lg.pending || {}).pool || []) out.add(p);
  return out;
}

const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
function gameDays(lg) {
  const sched = new Map(lg.raw.schedule.map((g) => [g.game_id, g]));
  const out = {};
  for (const [pid, x] of Object.entries(lg.proj[lg.week])) {
    const g = sched.get(x.game);
    if (g && g.date) out[pid] = DAYS[new Date(`${g.date.slice(0, 10)}T12:00:00Z`).getUTCDay()];
  }
  return out;
}

function quantilesFromHist(h, qs) {
  let tot = 0;
  for (const x of h) tot += x;
  const c = new Float64Array(h.length);
  let s = 0;
  h.forEach((x, i) => { c[i] = (s += x) / Math.max(tot, 1); });
  return Object.fromEntries(qs.map((q) => [String(q), searchsorted(c, q) / 2]));
}

const key = (lu) => [...lu].sort().join(",");

/**
 * Lineups for the sims of this week alone (sim.js's week0Chunk and WeekFill): each team's starters by slot and its
 * call-up order, and the same for my roster with each variant's extra player (extras: a player id or null each).
 */
export function weekPlan(U, teams, rosters, me, extras) {
  const S = U.lg.slots.length, st = (t) => U.starters0.get(t);
  const starters = (rs) => { const x = new Int32Array(rs.length * S); rs.forEach(([r, s], j) => x.set(U.lineupIdx(0, r, s).subarray(0, S), j * S)); return x; };
  const withX = extras.map((p) => (p === null ? rosters.get(me) : [...rosters.get(me), p]));
  return { rows: starters(teams.map((t) => [rosters.get(t), st(t)])), orders: teams.map((t) => U.callOrder(rosters.get(t))),
    mine: starters(withX.map((r) => [r, st(me)])), mineOrders: withX.map((r) => U.callOrder(r)), extra: Int32Array.from(extras, (p) => (p === null ? -1 : U.ix.get(p))) };
}

const nChunksOf = (nSims) => Math.max(1, Math.floor(nSims / CHUNK));

/** Standard error of odds counted over N plain sims. */
const seOf = (count, N) => Math.sqrt(((count / N) * (1 - count / N)) / N);

/** This week worked out for the lineups under `key` (week.js's thisWeek), a single job; null if it has to be simulated. */
async function workOut(pool, key, k, onDone) {
  return (await pool.map("exact", [{ plan: key, seed: 5, target: TARGET_SE * Math.sqrt(k) }], onDone))[0];
}

/**
 * This week alone on the plan under `key`: {N, se, chop(t), firstOut(v), lineHist, myHist}. N is the number of
 * plain sims (week0Chunk) behind them, null when they were worked out; se is the largest standard error of a team's odds.
 */
async function runWeek0(pool, key, k, seed, prog) {
  const x = await workOut(pool, key, k, prog(EXACT_COST));
  if (x) return { N: null, se: Math.max(...x.se), chop: (t) => x.chops[t], firstOut: (v) => x.p[v], lineHist: x.lineHist, myHist: x.myHist };
  const nChunks = nChunksOf(WEEK_SIMS[0] / k), N = nChunks * CHUNK, onDone = prog(0.05, nChunks);
  const parts = await pool.map("week0", Array.from({ length: nChunks }, (_, ci) => ({ plan: key, ci, C: CHUNK, seed })), onDone);
  const add = (k) => parts.reduce((a, p) => { p[k].forEach((x, i) => { a[i] += x; }); return a; }, new Float64Array(parts[0][k].length));
  const chops = add("chops"), out = add("firstOut");
  return { N, se: Math.max(...chops.map((x) => seOf(x, N))), chop: (t) => chops[t] / N, firstOut: (v) => out[v] / N, lineHist: add("lineHist"), myHist: add("myHist") };
}

/** My lineups this week, under `key`: {N, and p_chop, its standard error se, mean, sd per lineup}, N as in runWeek0. */
async function runWeek(pool, key, V, k, seed, simulate, prog) {
  const x = simulate ? null : await workOut(pool, key, k, prog(EXACT_COST));
  if (x) return { N: null, p_chop: x.p, se: x.seRow, mean: x.mean, sd: x.sd };
  const nChunks = nChunksOf(WEEK_SIMS[1] / k), onDone = prog(0.05, nChunks);
  const parts = await pool.map("week", Array.from({ length: nChunks }, (_, ci) => ({ plan: key, ci, C: CHUNK, seed })), onDone);
  const N = nChunks * CHUNK, p = new Float64Array(V), m = new Float64Array(V), q = new Float64Array(V);
  for (const x of parts) for (let v = 0; v < V; v++) { p[v] += x.chopped[v]; m[v] += x.s1[v]; q[v] += x.s2[v]; }
  return { N, p_chop: p.map((x) => x / N), se: p.map((x) => seOf(x, N)), mean: m.map((x) => x / N), sd: q.map((x, v) => Math.sqrt(Math.max(x / N - (m[v] / N) ** 2, 0))) };
}

const pathJobs = (nPaths) => Math.max(1, Math.round(nPaths / PATH_JOB));

/**
 * How many times more jobs it takes for a stage's win chances (every team's, for a setting that follows them all) to be
 * as precise, on average, as nPlain plain paths would make them: 1 or less is enough. parts: the jobs' results.
 */
export function dynamicShort(settings, parts, nPlain) {
  const ratio = [], add = (get) => {
    const xs = parts.map((p) => get(p)), p = xs.reduce((a, x) => a + x, 0) / xs.length;
    if (p > 0.005 && p < 0.995) ratio.push((spreadSE(xs) ** 2 * nPlain) / (p * (1 - p)));
  };
  settings.forEach((st, i) => { if (st.track_all) parts[0][i].win_by.forEach((_, t) => add((p) => p[i].win_by[t] / p[i].n)); else add((p) => p[i].wins / p[i].n); });
  return ratio.length ? ratio.reduce((a, x) => a + x, 0) / ratio.length : 0;
}

/** The paths jobs' results for some settings, all on the same draws. {paths, plain}: see PATHS. */
async function runPaths(pool, settings, { paths, plain }, seed, onDone = () => {}) {
  const nJobs = pathJobs(paths), C = Math.min(PATH_JOB, Math.ceil(paths));
  let parts = [];
  const more = async (n) => { parts = parts.concat(await pool.map("paths", Array.from({ length: n }, (_, i) => ({ ci: parts.length + i, C, seed, settings })), onDone)); };
  await more(nJobs);
  for (let round = 0; round < 3 && nJobs >= CHECK_JOBS; round++) { // a quick run has too few jobs to measure
    const want = Math.min(Math.ceil(parts.length * dynamicShort(settings, parts, plain)), nJobs * PATH_MAX);
    if (want <= parts.length) break;
    await more(want - parts.length);
  }
  return parts;
}

/** P(win) etc. per setting (dynamic.js's summarize). */
export const runDynamic = async (pool, settings, size, seed, onDone) => summarize(settings, await runPaths(pool, settings, size, seed, onDone));

/**
 * My bidding rule for this league (rule.js), as a setting for the paths jobs. Round 0 of the pilots only measures what more
 * points are worth and who would be starting; each later round prices money on the auctions seen, measures those two again,
 * and is played by the rule the one before gave. k divides the pilots.
 */
export async function planRule(pool, W, budget, k = 1, seed = 31, onDone = () => {}) {
  const nJobs = pathJobs(PILOT.paths / k), keep = Math.max(1, Math.round((PATH_JOB * PILOT.keep) / PILOT.paths));
  let setting = { ...PILOT_START, budget }, gain = null, H = null;
  for (let r = 0; r <= PILOT.rounds; r++) {
    const parts = await pool.map("pilot", Array.from({ length: nJobs }, (_, ci) => ({ ci, C: PATH_JOB, seed: seed + r, setting, gain, H, keep: r ? keep : 0 })), onDone);
    const byWeek = (get) => Array.from({ length: W }, (_, w) => parts.flatMap((p) => get(p)[w]));
    if (r > 0) setting = { budget, money: { id: `round ${r}`, B: budget, M: planMoney(parts.flatMap((p) => p.auctions), W, budget), gain, H } };
    gain = pointWorth(byWeek((p) => p.margins));
    H = lineupH(byWeek((p) => p.weak));
  }
  return setting;
}

/**
 * The next auctions' claims, each as a set, and the free-agent moves, all on the same seasons.
 * auctions: [{cond, claims: Map player -> bid, plist}], played with all the claims and with none (I still take whoever is left
 * at $0). moves: [{add, drop}] of player ids, drop null with a spot open, played against my roster as it is.
 * Returns {paths, auctions: [{gain, se, spend, get: Map player -> the chance I get him}], moves: with gain and se, best first}.
 */
async function scoreClaims(pool, rule, mine, auctions, moves, ix, size, seed, onDone) {
  const settings = auctions.flatMap(({ cond, claims, plist }) => {
    const none = Object.fromEntries(plist.map((p) => [p, 0]));
    return [{ ...rule, ...cond, force: { ...none, ...Object.fromEntries(claims) }, trace: true }, { ...rule, ...cond, force: none }];
  });
  const m0 = settings.length;
  if (moves.length) settings.push(rule, ...moves.map(({ add, drop }) => ({ ...rule, roster: [...mine.filter((p) => p !== drop), add] })));
  if (!settings.length) return { paths: 0, auctions: [], moves: [] };
  const parts = await runPaths(pool, settings, size, seed, onDone), n = parts.reduce((a, p) => a + p[0].n, 0);
  const over = (i, j) => { // setting i's win chance over setting j's, paired by job
    const d = parts.map((p) => (p[i].wins - p[j].wins) / p[i].n);
    return { gain: d.reduce((a, x) => a + x, 0) / d.length, se: spreadSE(d) };
  };
  return { paths: n, moves: moves.map((m, i) => ({ ...m, ...over(m0 + 1 + i, m0) })).sort((a, b) => b.gain - a.gain),
    auctions: auctions.map(({ claims }, q) => {
      const at = new Map([...claims.keys()].map((p) => [String(ix.get(p)), p])), get = new Map([...claims.keys()].map((p) => [p, 0]));
      let spend = 0;
      for (const p of parts) for (const [won, [seasons, dollars]] of Object.entries(p[2 * q].sets)) {
        spend += dollars / n;
        for (const i of won.split("+")) if (at.has(i)) get.set(at.get(i), get.get(at.get(i)) + seasons / n);
      }
      return { ...over(2 * q, 2 * q + 1), spend, get };
    }) };
}

/**
 * Run everything at full precision. opts: {onStage(name, i, n), onProgress(done, total)}; tests pass k to divide
 * every sim count by k (k = 8 is run.py's --quick).
 * Stages overlap: every stage is queued as soon as its inputs exist, so the workers run straight from one into the
 * next and the main thread does its own work (the rival bid curves) while they are busy. onStage names what the
 * main thread is waiting on; onProgress counts work done over the whole run. Each timing is when that stage's
 * result was in, in seconds from the start.
 * Returns the results object.
 */
export async function runAll(lg, pool, { k = 1, onStage = () => {}, onProgress = () => {} } = {}) {
  const t0 = Date.now(), timings = {};
  let stageNo = 0;
  const STAGES = 5;
  const stage = (name) => onStage(name, stageNo++, STAGES);
  const tick = (name) => { timings[name] = pyRound((Date.now() - t0) / 1000, 1); };
  // progress is by rough job cost: a paths job is 0.05 + 0.015 per setting, a bid curve 0.01.
  // Jobs that weren't planned for (n of them) are added as they are queued
  let planned = 0, done = 0;
  const prog = (cost, n = 0) => { planned += cost * n; return () => { done += cost; onProgress(done, planned); }; };
  const size = (stage) => ({ paths: PATHS[stage].paths / k, plain: PATHS[stage].plain / k }), pathCost = (nSet, stage) => [pathJobs(size(stage).paths), 0.05 + 0.015 * nSet];

  stage("Fitting the player and bid models");
  const { model, report: modelReport } = fit(lg);
  const pm = new PlayerModel(model);
  const bm = new BidModel(lg);
  tick("fit models");

  const teams = lg.alive(), me = lg.me, meT = teams.indexOf(me);
  if (meT < 0) throw new Error("Your team has been chopped, so there's nothing left to simulate.");
  const ros = new Map(teams.map((t) => [t, lg.players(t)]));
  const pending = lg.pending;
  const fas = faCandidates(lg, onWaivers(lg));
  const weeks = [];
  for (let w = lg.week; w <= lg.final_week; w++) weeks.push(w);
  const W = weeks.length;
  const rosSum = (p, ws) => ws.reduce((s, w) => s + lg.projPts(p, w), 0);
  const pendPool = ((pending || {}).pool || []).filter((p) => rosSum(p, weeks) > 0);
  const U = new Universe(lg, pm, [...teams.flatMap((t) => ros.get(t)), ...fas, ...pendPool], weeks);
  const days = gameDays(lg);
  const S = lg.slots.length, L = 3 * S;

  // the next auction's cases: the one on waivers, or each rival chopped this week
  const cases = pending ? [[pending.rid, pendPool]] : teams.filter((t) => t !== me).map((t) => [t, ros.get(t).filter((i) => rosSum(i, weeks.slice(1)) > 0)]);
  const wLo = pending ? lg.week : lg.week + 1;
  // season with auctions: shared inputs
  const B = lg.faab(me);
  const base = { me, teams, rosters: Object.fromEntries([...ros]), budget: Object.fromEntries(teams.map((t) => [t, lg.faab(t)])),
    pending_pool: pending && pendPool.length ? pendPool : null, weeks, week0Idx: null };
  if (U.locked.size && !base.pending_pool) {
    base.week0Idx = new Int32Array(teams.length * L);
    teams.forEach((t, j) => base.week0Idx.set(U.lineupIdx(0, ros.get(t), U.starters0.get(t)), j * L));
  }
  // the best free agents each week, by position: what a team can start without a bid. With no auction to come before it, this
  // week is played with the rosters as they are, like its chop odds: whom to add for it is the question, not a given
  base.fa = U.proj.map((pw, wi) => POS.map((P) => (wi === 0 && !base.pending_pool ? [] : fas).map((f) => U.ix.get(f)).filter((i) => U.pos[i] === P && pw[i] > 0)
    .sort((a, b) => pw[b] - pw[a]).slice(0, FA_DEPTH)));
  const ix = U.ix, posIdx = Int8Array.from(U.pos, (p) => (POS.includes(p) ? POS.indexOf(p) : POS.length)); // POS.length: no slot takes it
  const rosVal = U.proj.map((_, wi) => { const s = new Float64Array(U.n); for (let w = wi; w < U.proj.length; w++) U.proj[w].forEach((x, i) => { s[i] += x; }); return s; });
  rosVal.push(new Float64Array(U.n));
  const spots = lg.league.roster_positions.filter((s) => s !== "IR").length; // injured reserve comes on top, for who is on it
  const ctx = { me, bm: bm.params(), slots: lg.slots, ix, posIdx, proj: U.proj, rosVal,
    spots, reserve: teams.flatMap((t) => lg.rosters.get(t).reserve || []).filter((p) => U.ix.has(p)) };

  // This week and the pilots of my bidding rule need only the league and the models: they are queued now
  const now0 = weekPlan(U, teams, ros, me, [null, ...fas]);
  await pool.set("U", U.data());
  await pool.set("now", { S, T: teams.length, V: 1 + fas.length, me_t: meT, now: now0 });
  await pool.set("dyn", { ctx, base });
  const nCurves = cases.reduce((a, [, list]) => a + list.length, 0), nPilot = pathJobs(PILOT.paths / k) * (PILOT.rounds + 1);
  const [nB, cB] = pathCost(1 + budgetSteps(lg.budget).length + 1, "budgets"), [nP, cP] = pathCost(2, "power"), [nC, cC] = pathCost(pending ? 8 : 14, "claims");
  planned = 2 * EXACT_COST + nCurves * 0.01 + nPilot * 0.08 + nB * cB + nP * cP + nC * cC;
  stage("This week");
  const now_p = runWeek0(pool, "now", k, 5, prog), rule_p = planRule(pool, W, B, k, 31, prog(0.08));
  const now = await now_p;
  tick("this week's odds");
  const standings = teams.map((t, j) => {
    const lu = bestLineup(lg.slots, ros.get(t).map((p) => [lg.projPts(p, lg.week), p, lg.pos(p)]));
    const st = lg.rosters.get(t).settings;
    return { rid: t, owner: lg.owner(t), faab: lg.faab(t), me: t === me, p_chop_now: now.chop(j),
      proj_now: pyRound(lu.reduce((s, [, p]) => s + (p ? lg.projPts(p, lg.week) : 0), 0), 1),
      season_pts: pyRound((st.fpts || 0) + (st.fpts_decimal || 0) / 100, 1) };
  });
  const reserve = new Set(lg.rosters.get(me).reserve || []);
  const nActive = ros.get(me).filter((p) => !reserve.has(p)).length;
  const openSpots = Math.max(0, spots - nActive);
  const coverNow = fas.map((f, i) => [f, now.firstOut(0) - now.firstOut(i + 1)]).sort((a, b) => b[1] - a[1]); // how much each cuts my chop risk this week

  // this week's lineup: every legal starting lineup, against the same rivals
  const bestFa = coverNow.slice(0, 1).filter(([, d]) => d > 0).map(([f]) => f);
  const poolMe = [...ros.get(me), ...bestFa];
  const lineups = enumerateLineups(U, 0, poolMe, lg.slots, U.starters0.get(me) ?? null);
  const canFill = lineups.some((lu) => !lu.some((p) => bestFa.includes(p))); // can my own roster fill every spot?
  if (!canFill) { // no: the best I can start leaves one open
    const lu = Array.from(now0.rows.subarray(meT * S, (meT + 1) * S)).filter((i) => i < U.n).map((i) => U.pids[i]);
    if (lu.length) lineups.push(lu);
  }
  let current = null;
  if (lg.week in lg.matchups) {
    const m = lg.matchups[lg.week].find((m) => m.roster_id === me);
    if (m) {
      current = m.starters.filter((p) => U.ix.has(p));
      if (!lineups.some((lu) => key(lu) === key(current))) lineups.push(current);
    }
  }
  // the free agent is only on my roster (and so only a bench fallback) in the lineups that add him
  const mineRows = new Int32Array(lineups.length * S);
  lineups.forEach((lu, v) => mineRows.set(U.fixedLineupIdx(0, lu, ros.get(me)).subarray(0, S), v * S));
  const weekSet = pool.set("week", { S, T: teams.length, V: lineups.length, me_t: meT, rows: now0.rows, orders: now0.orders,
    mine: mineRows, mineOrders: [U.callOrder(ros.get(me)), U.callOrder(poolMe)], mineOf: Uint8Array.from(lineups, (lu) => (lu.some((p) => bestFa.includes(p)) ? 1 : 0)) });
  const W8_p = runWeek(pool, "week", lineups.length, k, 2, now.N !== null, prog).then((d) => { tick(`this week's lineups (${lineups.length})`); return d; });

  // rival bid curves (exact, see topRivalCdf), on the main thread while the workers are busy. Cases go most to
  // least likely chopped.
  stage("Rival bids");
  if (!pending) cases.sort((a, b) => now.chop(teams.indexOf(b[0])) - now.chop(teams.indexOf(a[0])));
  const curveOf = new Map(); // case -> player -> the row's bid-curve fields
  const gcache = new Map(); // weakest starters per roster and week, shared by every player's gain
  for (const [kk, plist] of cases) {
    const others = bidCaps(new Map(teams.filter((t) => t !== kk).map((t) => [t, lg.faab(t)])));
    const rows = new Map();
    await new Promise((ok) => setTimeout(ok, 0)); // let worker results through and keep the page responsive
    const gainOf = new Map([...others.keys()].map((t) => [t, plist.map((i) => gain(lg, ros.get(t), i, wLo, wLo + 3, gcache))]));
    const rank = poolRanks(plist.map((_, j) => [...gainOf].reduce((s, [t, g]) => (lg.faab(t) > 0 ? s + g[j] : s), 0)));
    others.delete(me);
    for (const [j, i] of plist.entries()) {
      const gains = new Map([...others.keys()].map((t) => [t, gainOf.get(t)[j]]));
      const cdf = topRivalCdf(bm, others, gains, rank[j]);
      rows.set(i, {
        gain_me: pyRound(gainOf.get(me)[j], 2),
        rival_top: Object.fromEntries([0.5, 0.8, 0.9, 0.95].map((q) => [String(q), topRivalQuantile(cdf, q)])),
        p_no_rival_bid: cdf[0],
        rival_gains: [...gains].sort((a, b) => b[1] - a[1]).slice(0, 4).map(([t, g]) => ({ owner: lg.owner(t), gain: pyRound(g, 2), faab: lg.faab(t) })),
      });
      prog(0.01)();
    }
    curveOf.set(kk, rows);
  }

  // season with auctions: my rule, then the value of a dollar under it
  stage("Bidding rule");
  const rule = await rule_p;
  tick("bidding rule");
  const budgets = [...new Set([B, 0, ...budgetSteps(lg.budget).map((d) => Math.max(B - d, 0))])].sort((a, b) => b - a);
  const D2_p = runDynamic(pool, budgets.map((b) => ({ ...rule, budget: b })), size("budgets"), 12, prog(cB)).then((d) => { tick("value of a dollar"); return d; });
  // power rankings: play every path to the end and record who wins
  const P_p = runDynamic(pool, [{ budget: B, track_all: true, fitted_me: true }, { ...rule, track_all: true }], size("power"), 21, prog(cP))
    .then((d) => { tick("power rankings"); return d; });

  // the claims: what the rule bids on everyone in the next auction (every roster is known there), and what the set is worth.
  // And the free agents, as moves I could make: the players with the most to add to my lineups, for the one they miss least
  stage("Claims");
  const env0 = prepDyn(U.data(), { ctx, base }), pids = [...ix.keys()], active = ros.get(me).filter((p) => !reserve.has(p)).map((p) => ix.get(p));
  const scen = cases.map(([kk, plist], c) => {
    const bids = !plist.length || (!pending && (c >= 4 || (c > 0 && now.chop(teams.indexOf(kk)) < 0.005))) ? null : new Map(nextAuction(env0, rule, pending ? null : kk).map((x) => [pids[x.i], x]));
    const rows = plist.map((i) => ({ pid: i, player: lg.label(i), pos: lg.pos(i), inj: (lg.info[i] || {}).inj ?? null, ...curveOf.get(kk).get(i), ...(bids ? { worth: bids.get(i).v, bid: bids.get(i).bid } : {}) }));
    rows.sort((a, b) => (b.bid ?? 0) - (a.bid ?? 0) || (b.worth ?? 0) - (a.worth ?? 0) || b.gain_me - a.gain_me || rosSum(b.pid, weeks) - rosSum(a.pid, weeks));
    // an assumed chop (a peek at next week) is still an "if", at the odds the week under way gave it
    const sc = { rid: kk, owner: lg.owner(kk), known: !!pending && !pending.assumed,
      p_chop: pending ? (pending.assumed ? pending.p_chop : 1.0) : now.chop(teams.indexOf(kk)), players: rows };
    if (pending && pending.assumed) sc.assumed = true;
    return sc;
  });
  const next = scen.filter((sc) => sc.players.length && sc.players[0].bid !== undefined).map((sc) => ({ sc, cond: pending ? {} : { chopped0: sc.rid },
    plist: sc.players.map((r) => r.pid), claims: new Map(sc.players.filter((r) => r.bid > 0).map((r) => [r.pid, r.bid])) }));
  // (in a week under way the worth of a pickup starts next week; what he does this week is in coverNow)
  const worth = faWorth(env0, rule, fas.map((f) => ix.get(f)), U.locked.size ? 1 : 0), ranked = fas.map((f, i) => [f, worth[i]]).sort((a, b) => b[1] - a[1]);
  // whom to drop for him: the one my lineups miss least, but not who comes in this week if a tagged starter sits (a free
  // agent can do that only once there has been an auction, see base.fa)
  const mineNow = ros.get(me).map((p) => [U.proj[0][ix.get(p)], p, lg.pos(p)]), startersOf = (cands) => bestLineup(lg.slots, cands).map(([, p]) => p).filter(Boolean), start0 = startersOf(mineNow);
  const cover = new Set(base.pending_pool ? [] : start0.filter((p) => U.p_out[ix.get(p)] > 0 && !U.locked.has(p)).flatMap((p) => startersOf(mineNow.filter((c) => c[1] !== p))).filter((p) => !start0.includes(p)));
  const spare = active.filter((i) => !cover.has(pids[i])), out0 = openSpots ? null : pids[dropOrder(env0, spare.length ? spare : active, 1)[0]];
  // once a player's game has started nobody can add him until waivers run
  const tryFa = [...new Set([...ranked.filter(([f]) => !U.locked.has(f)).slice(0, FA_TRY), ...coverNow.filter(([, d]) => d > 0).slice(0, FA_NOW)].map(([f]) => f))];
  const C_p = scoreClaims(pool, rule, ros.get(me), next, tryFa.map((add) => ({ add, drop: out0 })), ix, size("claims"), 13, prog(cC)).then((d) => { tick("claims and free agents"); return d; });
  const [D2, [P_fit, P_pol], C, W8] = await Promise.all([D2_p, P_p, C_p, W8_p, weekSet]);
  next.forEach(({ sc, claims }, q) => {
    const { gain, se, spend, get } = C.auctions[q], drops = dropOrder(env0, active, Math.max(0, claims.size - openSpots), pending ? 0 : Math.min(1, W - 1)).map((i) => pids[i]);
    sc.claims = { gain, se, spend, drops: drops.map((p) => ({ pid: p, player: lg.label(p) })), bids: [...claims].map(([p, bid]) => ({ pid: p, player: lg.label(p), bid, p_get: get.get(p) })) };
  });
  const moves = C.moves.map((m) => ({ ...m, player: lg.label(m.add), drop_player: m.drop ? lg.label(m.drop) : null, inj: lg.info[m.add].inj,
    proj_now: pyRound(lg.projPts(m.add, lg.week), 1), ros_avg: pyRound(rosSum(m.add, weeks) / W, 1) }));

  const projOpt = key(start0);
  const lineupRows = lineups.map((lu, li) => ({
    players: [...lu].sort((a, b) => POS.indexOf(lg.pos(a)) - POS.indexOf(lg.pos(b)) || lg.projPts(b, lg.week) - lg.projPts(a, lg.week)),
    p_chop: W8.p_chop[li], se: W8.se[li], mean: W8.mean[li], sd: W8.sd[li], is_current: current !== null && key(lu) === key(current),
    is_proj_opt: key(lu) === projOpt, uses_fa: lu.filter((p) => bestFa.includes(p)),
  })).sort((a, b) => a.p_chop - b.p_chop);
  const power = teams.map((t, j) => {
    const lineupPts = weeks.map((w) => bestLineup(lg.slots, ros.get(t).map((p) => [lg.projPts(p, w), p, lg.pos(p)])).reduce((s, [, p]) => s + (p ? lg.projPts(p, w) : 0), 0));
    const s = standings.find((x) => x.rid === t);
    let wi = 0;
    lineupPts.forEach((v, i) => { if (v < lineupPts[wi]) wi = i; });
    return { owner: lg.owner(t), me: t === me, faab: lg.faab(t), p_win: P_fit.win_by[j], p_win_policy: P_pol.win_by[j], e_weeks: P_fit.weeks_by[j],
      p_chop_now: s.p_chop_now, ros_proj: pyRound(lineupPts.reduce((a, b) => a + b, 0) / lineupPts.length, 1),
      worst_week: weeks[wi], worst_proj: pyRound(Math.min(...lineupPts), 1), season_pts: s.season_pts };
  }).sort((a, b) => b.p_win - a.p_win);
  const pace = { history: faabHistory(lg), start_total: lg.league.total_rosters * lg.budget, n_auctions: lg.league.total_rosters - 2,
    left_now: teams.reduce((s, t) => s + lg.faab(t), 0), trade_net_me: tradeFaab(lg, me),
    forecast: Object.fromEntries(["league_spend", "burned", "top_price"].map((x) => [x, P_fit[x]])) };
  let live = null;
  if (lg.live) { // the week is under way: where each team stands so far
    const G = Object.values(lg.live.games);
    const rows = teams.map((t) => {
      const st = (lg.starters(t, lg.week) || []).filter(Boolean).map((p) => lg.gameState(p));
      return { owner: lg.owner(t), me: t === me, pts: pyRound(st.reduce((s, x) => s + x[2], 0), 1),
        left: st.filter((x) => x[0] !== "post").length, p_chop: now.chop(teams.indexOf(t)) };
    });
    live = { as_of: lg.live.fetched_at, n: Object.fromEntries(["pre", "in", "post"].map((s) => [s, G.filter((g) => g.state === s).length])),
      in_progress: G.filter((g) => g.state === "in").map((g) => `${g.away} @ ${g.home} ${g.clock || ""}`.trim()),
      teams: rows.sort((a, b) => b.pts - a.pts), locked: [...U.locked].filter((p) => ros.get(me).includes(p)).sort() };
  }
  const shown = [...lineupRows.slice(0, 10), ...lineupRows.slice(10).filter((r) => r.is_current || r.is_proj_opt)];
  const labels = {};
  for (const p of new Set([...poolMe, ...lineups.flat()])) labels[p] = lg.label(p);
  timings.total = pyRound((Date.now() - t0) / 1000, 1);
  return {
    generated_at: Math.floor(Date.now() / 1000), fetched_at: lg.meta.fetched_at, league: lg.league.name, league_id: lg.meta.league,
    season: lg.season, week: lg.week, final_week: lg.final_week, me: lg.owner(me), faab_me: B, open_spots: openSpots, weeks,
    threads: pool.size, pending: pending ? { owner: lg.owner(pending.rid), n: pendPool.length, ...(pending.assumed ? { assumed: true, p_chop: pending.p_chop } : {}) } : null,
    live, timings,
    sims: { week: now.N, week_se: now.se, lineups: W8.N, lineups_se: shown.length ? Math.max(...shown.map((x) => x.se)) : null, budgets: D2[0].n, power: P_fit.n, claims: C.paths },
    standings: [...standings].sort((a, b) => a.p_chop_now - b.p_chop_now), power, faab_pace: pace,
    chop_line: quantilesFromHist(now.lineHist, [0.1, 0.25, 0.5, 0.75, 0.9]),
    my_score: quantilesFromHist(now.myHist, [0.1, 0.25, 0.5, 0.75, 0.9]),
    roster: ros.get(me).map((p) => ({ pid: p, player: lg.label(p), pos: lg.pos(p), inj: (lg.info[p] || {}).inj ?? null, day: days[p] ?? null,
      ir: reserve.has(p), proj: weeks.map((w) => pyRound(lg.projPts(p, w), 1)) })),
    labels,
    lineups: shown,
    n_lineups: lineupRows.length, can_fill: canFill, moves, scenarios: scen,
    budgets: D2,
    bid_model: { ...bm.summary(), managers: teams.map((t) => ({ owner: lg.owner(t), faab: lg.faab(t), bids_often: pyRound(bm.vm.get(t) || 0, 2),
      bids_hard: pyRound(bm.um.get(t) || 0, 2), n_bids: bm.n_bids[t] || 0, n_chances: bm.n_offered[t] || 0 })) },
    price_backtest: priceBacktest(lg, bm), model_report: modelReport, backtest: null,
  };
}

/** Budget cuts for the value-of-a-dollar curve: $20, 40, 80, 120 in a $200 league, scaled to the league's FAAB. */
export const budgetSteps = (budget) => [20, 40, 80, 120].map((d) => pyRound((d * budget) / 200));

/** Net FAAB this team has received in completed trades (negative = sent). */
export function tradeFaab(lg, rid) {
  let net = 0;
  for (const t of Object.values(lg.tx).flat())
    if (t.type === "trade" && t.status === "complete")
      for (const wb of t.waiver_budget || []) net += wb.amount * ((wb.receiver === rid) - (wb.sender === rid));
  return net;
}
