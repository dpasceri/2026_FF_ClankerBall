// Season-with-auctions sims, played plainly: one path at a time, every score drawn. This is what src/dynamic.js has to agree
// with (auctions.test.js): the same rules, written the obvious way.
//
// Each path plays the rest of the season week by week: lineups from projections (known injuries benched), lowest alive
// score chopped, then the chopped roster goes to a sealed-bid FAAB auction. Rivals bid from the fitted bid model; nobody
// bids more than it takes to beat the richest other team (auction.js's bidCaps). Highest bid wins and pays its bid, claims
// are processed from the highest bid down, budgets and roster spots are enforced. Players nobody paid for are then free:
// any team can take them at $0 (pickups), broke or not. And a lineup may start one free agent per position, the way
// managers cover a bye or an injury (withFA).
//
// ---- The interface (run.js and the tests use nothing else)
//
// prepDyn(U, {ctx, base}) -> env. Player indices are the Universe's; auctions are numbered ai = 0 (the one on waivers
// before the first week) and w + 1 (after week w).
//
// A setting is how one season is played:
//   budget                         my FAAB at the start
//   my bids, one of:
//     money: {id, B, M, gain, H}   the rule of rule.js: M the money curve for budgets 0..B, gain what more points are worth by week,
//                                  H whom a player would start over. id names it: two settings with the same id have the same rule
//     m_early, m_late, switch_week  a multiple of the bid the model expects from an average manager, for gains of MIN_GAIN up
//     fitted_me: true              I bid (and pick up) like the fitted manager I have been
//   force: {player id: bid}        my bids in the first auction, for any number of players (0 = no claim); others by the rule
//   chopped0: team id              this team goes out in the first week, and the first auction is its roster's
//   roster: [player ids]           my roster to start from, instead of the league's
//   track_all: true                follow every team to the end, me included once I'm out
//   rival_boost: [logit, log $]    added to how often and how high rivals bid
//   trace: true                    also report what I won in the first auction
//
// pathsChunk(env, {ci, C, seed, settings}) -> per setting, sums over C seasons: {wins, weeks, spent, studs, n: C}, with
// track_all also {win_by, weeks_by: per team, league_spend, top_price, burned: per auction}, with trace also {sets: {players
// won in the first auction, as indices joined by "+" in increasing order: [seasons, dollars, titles]}}. Same ci and seed,
// same draws, whatever the settings.
// summarize(settings, parts) -> per setting {...setting, p_win, se, ...} from the parts of every job.
//
// pilotChunk(env, {ci, C, seed, setting, gain, H, keep}) -> what planRule (run.js) learns the rule from, by week and auction
// while I'm in: {auctions, margins, weak} as rule.js takes them; auctions from the first `keep` seasons only. gain and H are
// the gain and H players are valued with (H null: against today's starters).
//
// nextAuction(env, setting, chopped0 or null) -> what the rule does in the next auction, where every roster is known and
// nothing has to be drawn: [{i: player index, v: worth to me, bid, win: chance to win at each step of LADDER, free}].
// faWorth(env, setting, ids, w1 = 0) -> what each free agent would add to my lineups from week w1 on, in the same unit.
// dropOrder(env, ids, n, w1 = 0) -> the n players of a roster its lineups miss least from then on, in the order they'd go.
//
// ---- Inside
//
// Each distinct roster (players in order, which also breaks ties between equal projections) gets a number, and the worker
// caches by that number: the roster, its projection order and weakest starters per week, and the roster a win turns it
// into. Two more shortcuts work within a path, across the settings a job plays on it: settings that reach an auction with
// the same rivals, the same ranking of the players on offer and the same random stream share the rivals' claims, and
// settings that leave their first auction in the same state share the rest of the season. Every cache returns exactly
// what recomputing would.
import { Bids, PICKUP, poolRanks } from "../src/auction.js";
import { eligible, POS, slotOrder } from "../src/league.js";
import { Rng } from "../src/rng.js";
import { hAt, LADDER, worthOf } from "../src/rule.js";
import { drawWeek, pathState, teamScore } from "../src/sim.js";
import { ndtr } from "../src/stats.js";

export const HORIZON = 4;
export const MIN_GAIN = 2.0; // the multiplier rule doesn't bid on players worth less than this many lineup points a week
// Rosters a worker keeps cached results for. The caches are exact, so this only trades speed for memory: at 60k a
// 3-worker phone run peaks near 2 GB (3 GB at 300k) and runs no slower.
const MAX_ROSTERS = 60_000;
const MIN_PICKUP = 1.0; // I pick up an unclaimed player when he adds at least this many
const MAX_GAIN = 60; // no player adds more lineup points a week than this
export const FA_DEPTH = 3; // free agents kept per position and week: teams share them out, so not everyone streams the best one
const NP = POS.length + 1; // position index stride; the extra column is for positions without a slot
const CLAIM_SLOTS = 6; // sets of rival claims a path keeps per auction
// The dollar amounts at which the top rival bid's cdf is needed: every step b of LADDER and b - 1 (a tie is a coin flip).
// AT[l] and UNDER[l]: where they are in STEPS. A rival's bid is a lognormal rounded to whole dollars: at most b when below b + 0.5
const STEPS = [...new Set(LADDER.flatMap((b) => (b ? [b - 1, b] : [0])))].sort((a, b) => a - b), NS = STEPS.length;
const AT = LADDER.map((b) => STEPS.indexOf(b)), UNDER = LADDER.map((b) => STEPS.indexOf(Math.max(0, b - 1))), LN = STEPS.map((b) => Math.log(b + 0.5));

/** Worker-side state for pathsChunk, from the Universe data and run.js's {ctx, base}. */
export function prepDyn(U, { ctx, base }) {
  const { ix } = ctx, n = U.n, W = U.W, S = ctx.slots.length, teams = base.teams, T = teams.length;
  // elig[k * NP + p]: can position p fill the k-th slot in bestLineup's fill order
  const elig = new Uint8Array(S * NP);
  slotOrder(ctx.slots).forEach((s, k) => POS.forEach((p, pi) => { elig[k * NP + pi] = eligible(s, p) ? 1 : 0; }));
  const idxOf = (pids) => pids.map((p) => ix.get(p));
  const baseRosters = teams.map((t) => idxOf(base.rosters[t]));
  const pendingPool = base.pending_pool ? idxOf(base.pending_pool) : null;
  const futOf = Array.from({ length: W }, (_, wi) => { // the weeks an auction before week wi + 1 looks at
    const f = [];
    for (let w2 = wi + 1; w2 < Math.min(wi + 1 + HORIZON, W); w2++) f.push(w2);
    return f;
  });
  const bm = new Bids(ctx.bm);
  const maxPool = Math.max(ctx.spots + ctx.reserve.length, ...baseRosters.map((r) => r.length), pendingPool ? pendingPool.length : 0) + 1;
  const projF = new Float64Array(W * n); // proj[w][i] at w * n + i
  ctx.proj.forEach((pw, w) => projF.set(pw, w * n));
  const parked = Array.from({ length: W + 1 }, () => new Uint8Array(n)); // on injured reserve with no projection yet: he takes no roster spot
  for (const i of idxOf(ctx.reserve)) for (let w = 0; w < W && !(ctx.proj[w][i] > 0); w++) parked[w][i] = 1;
  return {
    U, n, W, S, T, teams, meT: teams.indexOf(ctx.me), bm, uMe: bm.um.get(ctx.me) || 0, ix, pos: ctx.posIdx, elig,
    proj: ctx.proj, rosVal: ctx.rosVal, spots: ctx.spots, parked, weeks: base.weeks, week0Idx: base.week0Idx,
    baseRosters, budget0: Float64Array.from(teams, (t) => base.budget[t]), pendingPool, fut0: [0, 1, 2, 3].slice(0, W), futOf,
    fa: base.fa || null, // [week][position]: the best free agents, best first
    // caches by roster number (faOrd by roster number and which free agents the team gets)
    rosterOf: [], ordOf: [], weakOf: [], faOrd: [], weakFA: [],
    // two open-addressing tables (-1 = free): roster numbers by content, and (roster, player, week) -> next roster
    idTab: new Int32Array(1 << 12).fill(-1), trN: 0,
    trId: new Int32Array(1 << 12).fill(-1), trAdd: new Int32Array(1 << 12), trVal: new Int32Array(1 << 12),
    // lineup scores on the current path by roster number and week (valid where the stamp is the path's)
    memoV: new Float64Array(1024 * W), memoAt: new Int32Array(1024 * W), nFA: base.fa ? FA_DEPTH : 1,
    rec: null, won: [], // a pilot's record; the players I won in the first auction
    // scratch
    used: new Uint8Array(n + 1), starts: new Uint8Array(n + 1), ordNew: [], picked: new Int32Array(S), taken: new Uint8Array(n + 1), projF,
    el: new Float64Array(HORIZON * NP), fo: new Int32Array(HORIZON), // a team's weakest starters and projection offsets for the weeks an auction looks at
    cB: new Float64Array(T * maxPool), cU: new Float64Array(T * maxPool), cG: new Float64Array(T * maxPool),
    cT: new Int32Array(T * maxPool), cP: new Int32Array(T * maxPool), cOrd: new Int32Array(T * maxPool), cap: new Float64Array(T),
    meG: new Float64Array(maxPool), meV: new Float64Array(maxPool), meB: new Float64Array(maxPool), byV: new Int32Array(maxPool), sumG: new Float64Array(maxPool), rank: new Float64Array(maxPool), lr: new Float64Array(maxPool), odds: new Float64Array(maxPool),
    // per path: the rivals' claims by auction (CLAIM_SLOTS sets each), valid while their path stamp is current
    poolOf: [], path: 0, claimNext: new Int32Array(W + 1), scratchSet: claimSet(T, maxPool),
    claimSets: Array.from({ length: (W + 1) * CLAIM_SLOTS }, () => claimSet(T, maxPool)),
    // the pickups' draws by auction, the same for every setting on a path: an order of the teams, then for each team and
    // pool player the gain from which that team takes him
    upAt: new Int32Array(W + 1), upOrd: new Float64Array((W + 1) * T), upMin: new Float64Array((W + 1) * T * maxPool), maxPool, upTeams: new Int32Array(T),
  };
}

/** The rivals' claims in one auction, with what they depend on: the random stream, the pool, its ranking and every rival's roster and cap. */
function claimSet(T, maxPool) {
  const cap = T * maxPool;
  return { path: -1, a: 0, b: 0, c: 0, d: 0, a2: 0, b2: 0, c2: 0, d2: 0, pool: null, fut: null, b0: 0, b1: 0, nAlive: 0,
    alive: new Int32Array(T), rid: new Int32Array(T), cap: new Float64Array(T), n: 0, meAt: -1, uMe: new Float64Array(maxPool),
    uPart: new Float64Array(cap), z: new Float64Array(cap), uTie: new Float64Array(cap), gain: new Float64Array(cap), sum: new Float64Array(maxPool), rank: new Float64Array(maxPool),
    nF: new Int32Array(maxPool), F: new Float64Array(maxPool * NS), qm: new Float64Array(2 * cap), free: new Float64Array(maxPool), // topCdf and freeChance
    B: new Float64Array(cap), U: new Float64Array(cap), G: new Float64Array(cap), T: new Int32Array(cap), P: new Int32Array(cap) };
}

function hashRoster(r) {
  let h = 0x811c9dc5;
  for (let k = 0; k < r.length; k++) h = Math.imul(h ^ r[k], 0x01000193);
  return h ^ (h >>> 15);
}

/** Roster number for an array of player indices (never mutated after this). */
function intern(env, r) {
  let tab = env.idTab, mask = tab.length - 1, at = hashRoster(r) & mask;
  seek: for (let id; (id = tab[at]) >= 0; at = (at + 1) & mask) {
    const x = env.rosterOf[id];
    if (x.length !== r.length) continue;
    for (let k = 0; k < r.length; k++) if (x[k] !== r[k]) continue seek;
    return id;
  }
  const id = env.rosterOf.length;
  env.rosterOf.push(r);
  tab[at] = id;
  if (2 * (id + 1) > tab.length) { // keep the table under half full
    tab = env.idTab = new Int32Array(2 * tab.length).fill(-1);
    mask = tab.length - 1;
    env.rosterOf.forEach((x, k) => {
      let a = hashRoster(x) & mask;
      while (tab[a] >= 0) a = (a + 1) & mask;
      tab[a] = k;
    });
  }
  return id;
}

/** Roster `id`'s players with a projection in week wi, best first; ties keep roster order (bestLineup's stable sort). */
function projOrder(env, id, wi) {
  const byW = (env.ordOf[id] ??= new Array(env.W));
  let o = byW[wi];
  if (!o) {
    const pw = env.proj[wi], r = env.rosterOf[id];
    byW[wi] = o = [];
    for (let k = 0; k < r.length; k++) { // stable insertion: equal projections stay in roster order
      const i = r[k];
      if (!(pw[i] > 0)) continue;
      let j = o.length;
      o.push(i);
      for (; j > 0 && pw[o[j - 1]] < pw[i]; j--) o[j] = o[j - 1];
      o[j] = i;
    }
  }
  return o;
}

/** projOrder with one free agent per position merged in: the k-th best that week by projection. */
function withFA(env, id, wi, k) {
  const byW = (env.faOrd[id * FA_DEPTH + k] ??= new Array(env.W));
  let o = byW[wi];
  if (!o) {
    const pw = env.proj[wi];
    byW[wi] = o = [...projOrder(env, id, wi)];
    for (const list of env.fa[wi]) {
      const i = list[k];
      if (i === undefined || o.includes(i)) continue;
      let j = o.length;
      while (j > 0 && pw[o[j - 1]] < pw[i]) j--; // after equal projections: his own players first
      o.splice(j, 0, i);
    }
  }
  return o;
}

/** bestLineup's greedy fill over an ordered candidate list into env.picked (-1 = empty slot); avail null = everyone plays. */
function fill(env, o, avail, off) {
  const { elig, pos, used, picked, S } = env;
  for (let k = 0; k < S; k++) {
    picked[k] = -1;
    for (let j = 0; j < o.length; j++) {
      const i = o[j];
      if (!used[i] && (avail === null || avail[off + i]) && elig[k * NP + pos[i]]) {
        used[i] = 1;
        picked[k] = i;
        break;
      }
    }
  }
  for (let k = 0; k < S; k++) if (picked[k] >= 0) used[picked[k]] = 0;
  return picked;
}

/** Weakest starter by position for roster `id` in week w2 (depends only on the roster and the week). */
const weakest = (env, id, w2) => weakestOf(env, env.weakOf, id, w2, projOrder);
/** The same with the k-th best free agents of that week in the lineup too. */
const weakestFA = (env, id, w2, k) => (env.fa ? weakestOf(env, env.weakFA[k] ??= [], id, w2, (e, i, w) => withFA(e, i, w, k)) : weakest(env, id, w2));

function weakestOf(env, cache, id, w2, order) {
  const byW = (cache[id] ??= new Array(env.W));
  let m = byW[w2];
  if (!m) {
    const lu = fill(env, order(env, id, w2), null, 0), pw = env.proj[w2], { elig, S } = env;
    byW[w2] = m = new Float64Array(NP).fill(NaN);
    for (let p = 0; p < POS.length; p++) {
      let lo = Infinity;
      for (let k = 0; k < S; k++) if (elig[k * NP + p]) lo = Math.min(lo, lu[k] >= 0 ? pw[lu[k]] : 0);
      m[p] = lo;
    }
  }
  return m;
}

/**
 * Who goes (an index into roster `id`) when it takes player i (-1: nobody) before week w1 and is short of a spot: of the
 * players who would never start in the weeks left, the lowest rest-of-season projection; if everyone would start some week,
 * the one whose loss costs the projected lineups the least. Parked players don't free a spot. -1 if there's nobody to drop.
 */
function dropFrom(env, id, i, w1) {
  const { W, S, proj, picked, used, starts, ordNew: o } = env, r = env.rosterOf[id], ros = env.rosVal[w1], parked = env.parked[w1];
  const lineup = (w) => { // the best lineup of week w with i on the roster, into picked
    const pw = proj[w];
    o.length = 0;
    let placed = !(i >= 0 && pw[i] > 0);
    for (const x of projOrder(env, id, w)) {
      if (!placed && pw[x] < pw[i]) { o.push(i); placed = true; }
      o.push(x);
    }
    if (!placed) o.push(i);
    fill(env, o, null, 0);
  };
  const total = (pw) => { let x = 0; for (let k = 0; k < S; k++) if (picked[k] >= 0) x += pw[picked[k]]; return x; };
  for (let w = w1; w < W; w++) {
    lineup(w);
    for (let k = 0; k < S; k++) if (picked[k] >= 0) starts[picked[k]] = 1;
  }
  let drop = -1;
  for (let j = 0; j < r.length; j++) if (!parked[r[j]] && !starts[r[j]] && (drop < 0 || ros[r[j]] < ros[r[drop]])) drop = j;
  if (drop < 0) {
    const cost = new Float64Array(r.length);
    for (let w = w1; w < W; w++) {
      lineup(w);
      const full = total(proj[w]), on = Array.from(picked);
      for (let j = 0; j < r.length; j++) {
        if (!on.includes(r[j])) continue;
        used[r[j]] = 1;
        fill(env, o, null, 0);
        used[r[j]] = 0;
        cost[j] += full - total(proj[w]);
      }
    }
    for (let j = 0; j < r.length; j++) if (!parked[r[j]] && (drop < 0 || cost[j] < cost[drop])) drop = j;
  }
  for (const x of r) starts[x] = 0;
  if (i >= 0) starts[i] = 0;
  return drop;
}

/** Roster `id` after taking player i before week w1: appended, and with no spot open dropFrom's choice goes first. */
function moveTo(env, id, i, w1) {
  const add = i * env.W + w1, hash = (x, y) => Math.imul(Math.imul(x, 0x9e3779b1) ^ y, 0x85ebca6b) >>> 8;
  let ids = env.trId, mask = ids.length - 1, at = hash(id, add) & mask;
  for (; ids[at] >= 0; at = (at + 1) & mask) if (ids[at] === id && env.trAdd[at] === add) return env.trVal[at];
  const parked = env.parked[w1];
  let r = env.rosterOf[id], over = (parked[i] ? 0 : 1) - env.spots;
  for (const x of r) if (!parked[x]) over++;
  for (let from = id; over > 0; over--) { // more than one goes only if someone is back from injured reserve
    const j = dropFrom(env, from, i, w1);
    if (j < 0) break;
    r = r.filter((_, k) => k !== j);
    if (over > 1) from = intern(env, r);
  }
  r = [...r, i];
  const nid = intern(env, r);
  ids[at] = id;
  env.trAdd[at] = add;
  env.trVal[at] = nid;
  if (2 * ++env.trN > ids.length) { // keep the table under half full
    const old = [ids, env.trAdd, env.trVal], size = 2 * ids.length;
    ids = env.trId = new Int32Array(size).fill(-1);
    env.trAdd = new Int32Array(size);
    env.trVal = new Int32Array(size);
    mask = size - 1;
    for (let a = 0; a < old[0].length; a++) {
      if (old[0][a] < 0) continue;
      let b = hash(old[0][a], old[1][a]) & mask;
      while (ids[b] >= 0) b = (b + 1) & mask;
      ids[b] = old[0][a];
      env.trAdd[b] = old[1][a];
      env.trVal[b] = old[2][a];
    }
  }
  return nid;
}

/** Roster `id`'s weakest starters in the weeks `fut`, and those weeks' offsets into projF, into env.el / env.fo. */
function lookAhead(env, id, fut) {
  const { el, fo, n } = env;
  for (let k = 0; k < fut.length; k++) {
    const m = weakest(env, id, fut[k]);
    for (let p = 0; p < NP; p++) el[k * NP + p] = m[p];
    fo[k] = fut[k] * n;
  }
}

/** The players of roster `id` that go to auction after week wi (those with a projection left); one array per roster and week. */
function poolFor(env, id, wi) {
  const byW = (env.poolOf[id] ??= new Array(env.W));
  let p = byW[wi];
  if (!p) {
    const rv = env.rosVal[wi + 1];
    byW[wi] = p = env.rosterOf[id].filter((i) => rv[i] > 0);
  }
  return p;
}

/** The most each alive team would bid (auction.js's bidCaps), into env.cap: its budget, or $1 more than the richest other team has. */
function setCaps(env, alive, nAlive, budget) {
  let top = 0, second = 0;
  for (let a = 0; a < nAlive; a++) {
    const b = budget[alive[a]];
    if (b > top) {
      second = top;
      top = b;
    } else if (b > second) second = b;
  }
  for (let a = 0; a < nAlive; a++) {
    const t = alive[a], b = budget[t];
    env.cap[t] = Math.min(b, (b === top ? second : top) + 1);
  }
}

/** Roster `id`'s lineup gain from each player on offer, into out at off. */
function poolGains(env, id, pool, fut, out, off) {
  const { projF, pos, el, fo } = env, F = fut.length;
  lookAhead(env, id, fut);
  for (let j = 0; j < pool.length; j++) {
    const i = pool[j], P = pos[i];
    let g = 0;
    for (let k = 0; k < F; k++) g += Math.max(0, projF[fo[k] + i] - el[k * NP + P]);
    out[off + j] = g / F;
  }
}

/** Where each player on offer ranks by gain over the teams with FAAB left (e's rivals, and me when they leave me out), into env.rank. */
function rankPool(env, e, nPool, withMe) {
  if (!withMe) return poolRanks(e.sum, nPool, env.rank);
  for (let j = 0; j < nPool; j++) env.sumG[j] = e.sum[j] + env.meG[j];
  return poolRanks(env.sumG, nPool, env.rank);
}

/**
 * Every rival's claims in one waiver run, drawn from pr into e in the order the draws are made (teams in alive
 * order, players in pool order). Three draws per team and player are always taken, mine too, so paths stay aligned.
 * My own bids depend on the setting, so unless I bid like a fitted manager only my tie-break draws are kept (e.uMe)
 * and where my claims go among the rivals' (e.meAt). withMe: my gains (env.meG) count in the ranking. donor: another
 * set made from the same draws, or null; its draws, and the gains of teams whose rosters match, are copied.
 */
function rivalClaims(env, e, pool, alive, nAlive, rid, fut, pr, boost, fittedMe, withMe, donor) {
  const { meT, teams, bm, cap, lr, odds } = env, nPool = pool.length, nDraw = nAlive * nPool;
  e.path = env.path; e.a = pr.a; e.b = pr.b; e.c = pr.c; e.d = pr.d;
  e.pool = pool; e.fut = fut; e.b0 = boost[0]; e.b1 = boost[1]; e.nAlive = nAlive;
  if (donor !== null) {
    for (let k = 0; k < nDraw; k++) {
      e.uPart[k] = donor.uPart[k]; e.z[k] = donor.z[k]; e.uTie[k] = donor.uTie[k];
    }
    pr.a = donor.a2; pr.b = donor.b2; pr.c = donor.c2; pr.d = donor.d2;
  } else
    for (let k = 0; k < nDraw; k++) {
      e.uPart[k] = pr.random(); e.z[k] = pr.normal(); e.uTie[k] = pr.random();
    }
  e.a2 = pr.a; e.b2 = pr.b; e.c2 = pr.c; e.d2 = pr.d;
  e.sum.fill(0);
  e.nF.fill(0);
  e.free.fill(-1);
  for (let a = 0; a < nAlive; a++) {
    const t = alive[a], off = a * nPool;
    e.alive[a] = t;
    e.rid[a] = rid[t]; e.cap[a] = cap[t];
    if (t === meT && !fittedMe) continue;
    if (donor !== null && donor.rid[a] === rid[t]) for (let j = 0; j < nPool; j++) e.gain[off + j] = donor.gain[off + j];
    else poolGains(env, rid[t], pool, fut, e.gain, off);
    if (cap[t] > 0) for (let j = 0; j < nPool; j++) e.sum[j] += e.gain[off + j]; // a broke team counts for pickups only
  }
  const rank = rankPool(env, e, nPool, withMe);
  for (let j = 0; j < nPool; j++) {
    e.rank[j] = rank[j];
    lr[j] = Math.log(rank[j]);
    odds[j] = Math.exp(-(bm.a[2] * lr[j] + boost[0])); // the player's factor in the odds against a bid (Bids.q, multiplied out)
  }
  e.meAt = -1;
  let n = 0;
  for (let a = 0; a < nAlive; a++) {
    const t = alive[a], most = cap[t], off = a * nPool;
    if (t === meT && !fittedMe) {
      e.meAt = n;
      for (let j = 0; j < nPool; j++) e.uMe[j] = e.uTie[off + j];
      continue;
    }
    if (!(most > 0)) continue;
    const c = bm.terms(teams[t], most), team = Math.exp(-(c.a0 + c.v));
    for (let j = 0; j < nPool; j++) {
      const g = e.gain[off + j], u = e.uPart[off + j];
      if (u * (1 + team * odds[j] * (g === 0 ? 1 : Math.exp(-c.a1 * Math.log1p(g)))) >= 1) continue; // u >= P(bid)
      const b = Math.min(Math.round(Math.exp(Bids.m(c, g, lr[j]) + boost[1] + bm.sigma * e.z[off + j])), most);
      if (b >= 1) {
        e.B[n] = b; e.U[n] = e.uTie[off + j]; e.T[n] = t; e.P[n] = pool[j]; e.G[n] = g;
        n++;
      }
    }
  }
  e.n = n;
}

/** Was e drawn from the same place in the random stream, for the same players, weeks and teams? */
function sameDraws(e, env, pool, alive, nAlive, fut, pr) {
  if (e.path !== env.path || e.a !== pr.a || e.b !== pr.b || e.c !== pr.c || e.d !== pr.d || e.pool !== pool || e.fut !== fut || e.nAlive !== nAlive) return false;
  for (let a = 0; a < nAlive; a++) if (e.alive[a] !== alive[a]) return false;
  return true;
}

/** Given the same draws, would every rival's claims in e come out the same here: same rosters, caps, boost and ranking? */
function sameRivals(e, env, nPool, alive, nAlive, rid, boost, withMe) {
  if (e.b0 !== boost[0] || e.b1 !== boost[1]) return false;
  for (let a = 0; a < nAlive; a++) {
    const t = alive[a];
    if (t !== env.meT && (e.rid[a] !== rid[t] || e.cap[a] !== env.cap[t])) return false;
  }
  const rank = rankPool(env, e, nPool, withMe);
  for (let j = 0; j < nPool; j++) if (rank[j] !== e.rank[j]) return false;
  return true;
}

/**
 * The cdf of the top rival bid on the j-th player of claim set e's pool, for the claims rivalClaims draws: F[x] = P(nobody
 * bids more than STEPS[x]), into e.F at the offset it returns, for x <= last. Each rival bids or not and how much on his own,
 * so it is a product over them; what depends on the rival and the player only (e.qm) is kept for a later call that needs more.
 */
function topCdf(env, e, j, last = NS - 1) {
  const at = j * NS, { F } = e, from = e.nF[j];
  if (from > last) return at;
  const { meT, teams, bm } = env, nPool = e.pool.length, lr = Math.log(e.rank[j]);
  for (let x = from; x <= last; x++) F[at + x] = 1;
  for (let a = 0; a < e.nAlive; a++) {
    const t = e.alive[a], most = e.cap[a], k = 2 * (a * nPool + j);
    if (t === meT || !(most > 0)) continue;
    if (from === 0) {
      const c = bm.terms(teams[t], most), g = e.gain[a * nPool + j];
      e.qm[k] = 1 / (1 + (1 / Bids.q(c, g, lr) - 1) * Math.exp(-e.b0));
      e.qm[k + 1] = Bids.m(c, g, lr) + e.b1;
    }
    const q = e.qm[k], m = e.qm[k + 1];
    for (let x = from; x <= last && STEPS[x] < most; x++) F[at + x] *= 1 - q + q * ndtr((LN[x] - m) / bm.sigma); // from his cap up it is certain
  }
  e.nF[j] = last + 1;
  return at;
}

/** The chance that $b on player j beats every rival, for any b: half of a tie. */
function winAt(env, e, j, b) {
  const { meT, bm } = env, nPool = e.pool.length;
  topCdf(env, e, j, 0); // for e.qm
  let under = 1, upTo = 1;
  for (let a = 0; a < e.nAlive; a++) {
    const most = e.cap[a], k = 2 * (a * nPool + j);
    if (e.alive[a] === meT || !(most > 0)) continue;
    const q = e.qm[k], m = e.qm[k + 1];
    if (b - 1 < most) under *= 1 - q + q * ndtr((Math.log(b - 0.5) - m) / bm.sigma);
    if (b < most) upTo *= 1 - q + q * ndtr((Math.log(b + 0.5) - m) / bm.sigma);
  }
  return 0.5 * (under + upTo);
}

/**
 * The chance I get player j at $0 if I don't bid: nobody pays for him, and in the scramble after (pickups) no rival ahead of
 * me takes him. A rival takes him with chance s; my place in the random order is uniform, so it is the integral over x of
 * the product of (1 - x s), by three-point Gauss-Legendre. 0 if he adds too little for me to pick up.
 */
function freeChance(env, e, j) {
  if (!env.fa || !(env.meG[j] >= MIN_PICKUP)) return 0;
  if (e.free[j] >= 0) return e.free[j];
  const nPool = e.pool.length, [c0, c1] = PICKUP, d = Math.sqrt(0.15);
  let p0 = 1, p1 = 1, p2 = 1;
  for (let a = 0; a < e.nAlive; a++) {
    const g = e.gain[a * nPool + j];
    if (e.alive[a] === env.meT || !(g > 0)) continue;
    const s = 1 / (1 + Math.exp(-(c0 + c1 * Math.log1p(g))));
    p0 *= 1 - (0.5 - d) * s;
    p1 *= 1 - 0.5 * s;
    p2 *= 1 - (0.5 + d) * s;
  }
  return (e.free[j] = (e.F[topCdf(env, e, j, 0)] * (5 * p0 + 8 * p1 + 5 * p2)) / 18);
}

/**
 * What each player would add to my log win chance from week w1 on, into v: his projected points over the starter he would
 * replace, week by week, at what that many are worth. That starter is the better of today's (a) and the one I would have
 * bought by then (the pilots', in H): E max(0, x - max(a, W)) = H(x) - H(a). Without H, today's alone.
 */
function playerWorth(env, id, players, w1, { gain, H }, v) {
  const { W, n, projF, pos } = env;
  v.fill(0, 0, players.length);
  for (let w = w1; w < W; w++) for (let k = 0; k < env.nFA; k++) { // which free agents I get isn't known yet
    const m = weakestFA(env, id, w, k), off = w * n;
    for (let j = 0; j < players.length; j++) {
      const i = players[j], P = pos[i], x = projF[off + i], a = m[P];
      if (x > a) v[j] += worthOf(gain, w, H ? hAt(H, w, P, x) - hAt(H, w, P, a) : x - a) / env.nFA;
    }
  }
  return v;
}

/** The players of a pool who are worth something to me (env.meV), most first, into env.byV. Returns how many. */
function byWorth(env, nPool) {
  const { meV: v, byV } = env;
  let n = 0;
  for (let j = 0; j < nPool; j++) {
    if (!(v[j] > 1e-4)) continue;
    let a = n++;
    for (; a > 0 && v[byV[a - 1]] < v[j]; a--) byV[a] = byV[a - 1];
    byV[a] = j;
  }
  return n;
}

/**
 * My bids by the rule (see rule.js) with `have` dollars in the ai-th auction, into env.meB: on each player worth something, most first,
 * the bid that maximizes the chance to win him times what winning him at that price adds. Not bidding is worth the chance to get
 * him free. Each is planned on the money the ones before him leave on average.
 */
function ruleBids(env, e, { B, M }, ai, have) {
  const { meV, meB, byV } = env, nPool = e.pool.length, m0 = ai * (B + 1), cap = env.cap[env.meT];
  meB.fill(0, 0, nPool);
  const n = byWorth(env, nPool);
  let left = have;
  for (let a = 0; a < n && left >= 1; a++) {
    const j = byV[a], cash = Math.min(Math.floor(left), B), most = Math.min(cash, cap); // more than cap can't win more
    const adds = (b) => meV[j] - M[m0 + cash] + M[m0 + cash - b];
    let best = 0, score = freeChance(env, e, j) * meV[j], odds = 0, last = 0;
    while (last + 1 < LADDER.length && LADDER[last + 1] < most && adds(LADDER[last + 1]) > 0) last++; // past that no bid is worth it: M rises with money
    const at = topCdf(env, e, j, AT[last]);
    for (let l = 1; l <= last; l++) {
      const p = 0.5 * (e.F[at + UNDER[l]] + e.F[at + AT[l]]), x = p * adds(LADDER[l]);
      if (x > score) { score = x; best = LADDER[l]; odds = p; }
    }
    if (adds(most) > 0) {
      const p = winAt(env, e, j, most), x = p * adds(most);
      if (x > score) { score = x; best = most; odds = p; }
    }
    meB[j] = best;
    left -= odds * best;
  }
}

/** What a pilot keeps of an auction, as rule.js's planMoney takes it. */
function recordAuction(env, e, ai) {
  const nPool = e.pool.length, n = byWorth(env, nPool), items = [];
  let sure = 1;
  for (let a = 0; a < e.nAlive; a++) if (e.alive[a] !== env.meT) sure = Math.max(sure, e.cap[a] + 1);
  let nl = 1; // steps of LADDER below sure
  while (nl < LADDER.length && LADDER[nl] < sure) nl++;
  for (let a = 0; a < n; a++) {
    const j = env.byV[a], at = topCdf(env, e, j, AT[nl - 1]);
    items.push({ v: env.meV[j], free: freeChance(env, e, j), sure, win: Float32Array.from({ length: nl }, (_, l) => (l ? 0.5 * (e.F[at + UNDER[l]] + e.F[at + AT[l]]) : e.F[at])) });
  }
  env.rec.auctions.push({ ai, w: 1, items });
}

/**
 * One waiver run (the ai-th auction of the path), in place: rid (roster number per team) and budget change. My bids
 * follow setting st in week wk, forced bids included when useForce. out = [my spend, my studs, league spend, top price].
 * job, c: the path, for the pickups' draws.
 */
export function auction(env, job, c, ai, pool, alive, nAlive, rid, budget, fut, pr, boost, fittedMe, st, wk, useForce, out) {
  const { meT, teams, bm, meG, cB, cU, cG, cT, cP, cOrd, taken } = env;
  const w1 = fut[0], nPool = pool.length;
  const mMult = wk < st.switch_week ? st.m_early : st.m_late, force = useForce ? st.forceIdx : null;
  setCaps(env, alive, nAlive, budget);
  let mine = false; // do I have FAAB to bid with? (a fitted me is one of the rivals below)
  if (!fittedMe && budget[meT] > 0) for (let a = 0; a < nAlive; a++) mine ||= alive[a] === meT;
  if (mine) poolGains(env, rid[meT], pool, fut, meG, 0);
  const rule = mine ? st.money : null;
  // the rivals' claims: drawn once per path for every setting that gets here with the same rivals
  let e = null;
  if (fittedMe) rivalClaims(env, (e = env.scratchSet), pool, alive, nAlive, rid, fut, pr, boost, true, false, null);
  else {
    const sets = env.claimSets, s0 = ai * CLAIM_SLOTS;
    let donor = null;
    for (let k = 0; k < CLAIM_SLOTS && e === null; k++) {
      const x = sets[s0 + k];
      if (!sameDraws(x, env, pool, alive, nAlive, fut, pr)) continue;
      donor = x;
      if (sameRivals(x, env, nPool, alive, nAlive, rid, boost, mine)) e = x;
    }
    if (e !== null) { // skip the stream to where drawing them left it
      pr.a = e.a2; pr.b = e.b2; pr.c = e.c2; pr.d = e.d2;
    } else {
      e = sets[s0 + env.claimNext[ai]];
      env.claimNext[ai] = (env.claimNext[ai] + 1) % CLAIM_SLOTS;
      rivalClaims(env, e, pool, alive, nAlive, rid, fut, pr, boost, false, mine, donor);
    }
  }
  if (rule || (env.rec && mine)) {
    playerWorth(env, rid[meT], pool, w1, env.rec ?? rule, env.meV);
    if (env.rec && env.path <= env.rec.until) recordAuction(env, e, ai);
    if (rule) ruleBids(env, e, rule, ai, budget[meT]);
  }
  // all claims in the order they were drawn: the rivals before me, mine, the rivals after me
  const meAt = e.meAt < 0 ? e.n : e.meAt, bt = budget[meT];
  let nc = 0;
  for (let k = 0; k < meAt; k++, nc++) {
    cB[nc] = e.B[k]; cU[nc] = e.U[k]; cT[nc] = e.T[k]; cP[nc] = e.P[k]; cG[nc] = e.G[k];
  }
  if (mine) {
    const capMe = env.cap[meT], cMe = bm.terms(teams[meT], capMe); // e.rank: this auction's ranking, whichever set it came from
    for (let j = 0; j < nPool; j++) {
      const i = pool[j], g = meG[j];
      let b;
      if (force !== null && force[i] >= 0) b = force[i];
      else if (rule) b = env.meB[j];
      else if (g < MIN_GAIN) b = 0;
      else b = Math.min(Math.round(mMult * Math.exp(Bids.m(cMe, g, Math.log(e.rank[j])) - env.uMe)), capMe); // more can't win more
      b = Math.min(b, bt);
      if (b >= 1) {
        cB[nc] = b; cU[nc] = e.uMe[j]; cT[nc] = meT; cP[nc] = i; cG[nc] = g;
        nc++;
      }
    }
  }
  for (let k = meAt; k < e.n; k++, nc++) {
    cB[nc] = e.B[k]; cU[nc] = e.U[k]; cT[nc] = e.T[k]; cP[nc] = e.P[k]; cG[nc] = e.G[k];
  }
  // highest bid first, then the tie-break draw; equal claims keep their order (a stable sort, like Array#sort)
  for (let a = 0; a < nc; a++) {
    let j = a;
    while (j > 0 && (cB[cOrd[j - 1]] < cB[a] || (cB[cOrd[j - 1]] === cB[a] && cU[cOrd[j - 1]] < cU[a]))) {
      cOrd[j] = cOrd[j - 1];
      j--;
    }
    cOrd[j] = a;
  }
  let spent = 0, studs = 0, total = 0, top = 0;
  if (useForce) env.won.length = 0;
  for (let a = 0; a < nc; a++) {
    const q = cOrd[a], b = cB[q], t = cT[q], i = cP[q];
    if (taken[i] || budget[t] < b) continue;
    taken[i] = 1;
    budget[t] -= b;
    total += b;
    top = Math.max(top, b);
    rid[t] = moveTo(env, rid[t], i, w1);
    if (t === meT) {
      if (useForce) env.won.push(i);
      spent += b;
      studs += cG[q] >= 8 ? 1 : 0;
    }
  }
  if (env.fa) pickups(env, ai, pool, alive, nAlive, rid, fut, job.seed, job.ci, c, fittedMe);
  for (let j = 0; j < nPool; j++) taken[pool[j]] = 0;
  out[0] = spent; out[1] = studs; out[2] = total; out[3] = top;
}

/**
 * After the paid claims of the ai-th auction: players nobody paid for are free. Teams go in a random order, and each
 * takes the ones it wants, best first, with the chance managers here do (PICKUP); I take any worth MIN_PICKUP to me
 * unless I play like a fitted manager. The draws depend only on the path and the auction, so settings share them.
 */
function pickups(env, ai, pool, alive, nAlive, rid, fut, seed, ci, c, fittedMe) {
  const { T, meT, projF, pos, el, fo, taken, upOrd, upMin, upTeams, maxPool } = env, F = fut.length, w1 = fut[0], nPool = pool.length;
  const o0 = ai * T, u0 = ai * T * maxPool;
  if (env.upAt[ai] !== env.path) {
    const r = new Rng(seed, ci, c, 2 + ai), [c0, c1] = PICKUP;
    for (let t = 0; t < T; t++) upOrd[o0 + t] = r.random();
    for (let k = 0; k < T * maxPool; k++) { // u < logistic(c0 + c1 * log(1 + g)), solved for g
      const u = r.random();
      upMin[u0 + k] = Math.max(0, Math.exp((Math.log(u / (1 - u)) - c0) / c1) - 1);
    }
    env.upAt[ai] = env.path;
  }
  for (let a = 0; a < nAlive; a++) { // alive teams by their draw
    let j = a;
    for (; j > 0 && upOrd[o0 + upTeams[j - 1]] > upOrd[o0 + alive[a]]; j--) upTeams[j] = upTeams[j - 1];
    upTeams[j] = alive[a];
  }
  for (let a = 0; a < nAlive; a++) {
    const t = upTeams[a], sure = t === meT && !fittedMe, m0 = u0 + t * maxPool;
    for (let look = true; ;) { // the best one he wants, then again with him on the roster
      let best = -1, bg = 0;
      for (let j = 0; j < nPool; j++) {
        const i = pool[j], need = sure ? MIN_PICKUP : upMin[m0 + j];
        if (need > MAX_GAIN || taken[i]) continue;
        if (look) { lookAhead(env, rid[t], fut); look = false; }
        let g = 0;
        for (let k = 0; k < F; k++) g += Math.max(0, projF[fo[k] + i] - el[k * NP + pos[i]]);
        g /= F;
        if (g > bg && g >= need) { best = i; bg = g; }
      }
      if (best < 0) break;
      taken[best] = 1;
      rid[t] = moveTo(env, rid[t], best, w1);
      look = true;
    }
  }
}

/** All weeks of C paths: score/avail as Float32Array/Uint8Array (W * C * (n + 1)). */
function drawPaths(U, C, rng) {
  const n1 = U.n + 1, W = U.W;
  const score = new Float32Array(W * C * n1), avail = new Uint8Array(W * C * n1);
  const G = new Float64Array(Math.max(1, ...U.n_game)), T = new Float64Array(Math.max(1, ...U.n_team));
  const s = new Float32Array(n1), a = new Uint8Array(n1), st = pathState(U.n);
  for (let c = 0; c < C; c++) {
    st.loglev.fill(0);
    st.outLeft.fill(0);
    for (let wi = 0; wi < W; wi++) {
      drawWeek(U, wi, rng, st, s, a, G, T);
      const off = (wi * C + c) * n1;
      score.set(s, off);
      avail.set(a, off);
    }
  }
  return { score, avail };
}

function growMemo(env, mk) {
  let cap = env.memoAt.length;
  while (cap <= mk) cap *= 2;
  const v = new Float64Array(cap), at = new Int32Array(cap);
  v.set(env.memoV);
  at.set(env.memoAt);
  env.memoV = v;
  env.memoAt = at;
}

/**
 * Seasons already played on this path from just after a forced first auction. Entry k of cont holds a state (class of
 * setting, random stream, next week, who is alive, their rosters and budgets) and what the rest of that season added
 * to wins, weeks, spent and studs. Returns the entry in this state, or -1 after recording the state as entry `n`.
 */
function seasonFrom(cont, n, cls, pr, wi, alive, nAlive, rid, budget) {
  const { T, KI, KF, I, F } = cont, where = wi * (T + 1) + nAlive;
  seek: for (let k = 0; k < n; k++) {
    const o = k * KI, f = k * KF;
    if (I[o] !== cls || I[o + 1] !== pr.a || I[o + 2] !== pr.b || I[o + 3] !== pr.c || I[o + 4] !== pr.d || I[o + 5] !== where) continue;
    for (let a = 0; a < nAlive; a++) {
      const t = alive[a];
      if (I[o + 6 + a] !== t || I[o + 6 + T + a] !== rid[t] || F[f + a] !== budget[t]) continue seek;
    }
    return k;
  }
  const o = n * KI, f = n * KF;
  I[o] = cls; I[o + 1] = pr.a; I[o + 2] = pr.b; I[o + 3] = pr.c; I[o + 4] = pr.d; I[o + 5] = where;
  for (let a = 0; a < nAlive; a++) {
    const t = alive[a];
    I[o + 6 + a] = t; I[o + 6 + T + a] = rid[t]; F[f + a] = budget[t];
  }
  return -1;
}

/** C seasons of every setting: see the interface at the top. */
export function pathsChunk(env, job) {
  const { U, W, T, S, meT, n, weeks } = env, { ci, C, seed, settings } = job, n1 = n + 1;
  const rng = new Rng(seed, ci);
  const { score, avail } = drawPaths(U, C, rng);
  if (env.rosterOf.length > MAX_ROSTERS) { // between jobs only: no path holds an old roster number now
    env.idTab.fill(-1);
    env.trId.fill(-1);
    env.trN = 0;
    env.rosterOf.length = env.ordOf.length = env.weakOf.length = env.poolOf.length = env.faOrd.length = env.weakFA.length = 0;
  }
  const baseIds = Int32Array.from(env.baseRosters, (r) => intern(env, r));
  // week 0 under way: lineups are partly locked, so score every team's lock-aware lineup on all paths at once
  let week0 = null;
  if (env.week0Idx && !env.pendingPool) {
    week0 = new Float64Array(C * T);
    for (let c = 0; c < C; c++)
      for (let t = 0; t < T; t++) week0[c * T + t] = teamScore(score.subarray(c * n1), avail.subarray(c * n1), env.week0Idx, t * 3 * S, S);
  }
  const classes = new Map(); // settings that play the rest of a season alike once they are in the same state
  const sets = settings.map((st) => {
    const key = JSON.stringify([st.money ? st.money.id : null, st.m_early, st.m_late, st.switch_week, st.rival_boost ?? null, !!st.track_all, !!st.fitted_me, st.chopped0 ?? null]);
    if (!classes.has(key)) classes.set(key, classes.size);
    return {
      st, boost: st.rival_boost || [0, 0], track: !!st.track_all, fitted: !!st.fitted_me, // track: keep playing after I'm chopped
      chopped0: st.chopped0 != null ? env.teams.indexOf(st.chopped0) : -1, // condition on this team going out in week 0
      cls: classes.get(key), rid: st.roster ? intern(env, st.roster.map((p) => env.ix.get(p))) : baseIds[meT],
      tot: { wins: 0, weeks: 0, spent: 0, studs: 0, n: C, win_by: new Array(T).fill(0), weeks_by: new Array(T).fill(0),
        league_spend: new Array(W + 1).fill(0), top_price: new Array(W + 1).fill(0), burned: new Array(W + 1).fill(0), ...(st.trace ? { sets: {} } : {}) },
    };
  });
  for (const s of sets) { // my forced bids by player index (-1 = none)
    s.st = { ...s.st, forceIdx: null };
    if (s.st.force) {
      s.st.forceIdx = new Float64Array(n).fill(-1);
      for (const [p, b] of Object.entries(s.st.force)) if (env.ix.has(p)) s.st.forceIdx[env.ix.get(p)] = b;
    }
  }
  // a team's lineup score this week on a path depends only on its roster: the settings share it until they
  // diverge, so each path is played under every setting before the next path (env.memoV, by roster number and week)
  const rid = new Int32Array(T), budget = new Float64Array(T), alive = new Int32Array(T), r4 = [0, 0, 0, 0], pr = new Rng(0);
  // the seasons already played on this path from just after a forced first auction: state (class, random stream,
  // who is alive, every roster and budget) -> what the rest of the season added to wins, weeks, spent and studs
  const cont = { T, KI: 6 + 2 * T, KF: T + 4, I: new Int32Array(sets.length * (6 + 2 * T)), F: new Float64Array(sets.length * (T + 4)) };
  for (let c = 0; c < C; c++) {
    env.path++;
    env.claimNext.fill(0);
    const p0 = new Rng(seed, ci, c, 1), turn = new Rng(seed, ci, c, 3);
    env.faTurn = Array.from({ length: W }, () => Math.floor(turn.random() * FA_DEPTH)); // team t can start the (t + faTurn[w])-th best free agents in week w
    let nCont = 0;
    for (const s of sets) {
      const { st, tot, boost, track, fitted } = s;
      pr.a = p0.a; pr.b = p0.b; pr.c = p0.c; pr.d = p0.d;
      rid.set(baseIds);
      budget.set(env.budget0);
      budget[meT] = st.budget;
      rid[meT] = s.rid;
      let won = null; // trace: the entry for what I won in the first auction
      let nAlive = T, open = -1, wins0 = 0, weeks0 = 0, spent0 = 0, studs0 = 0, hit = -1;
      for (let t = 0; t < T; t++) alive[t] = t;
      if (env.pendingPool) {
        const wk = weeks[0] - 1;
        auction(env, job, c, 0, env.pendingPool, alive, nAlive, rid, budget, env.fut0, pr, boost, fitted, st, wk, true, r4);
        tot.spent += r4[0];
        tot.studs += r4[1];
        if (tot.sets) won = traceSet(env, tot.sets, r4[0]);
        if (track) {
          tot.league_spend[0] += r4[2];
          tot.top_price[0] += r4[3];
        } else if ((hit = seasonFrom(cont, nCont, s.cls, pr, 0, alive, nAlive, rid, budget)) < 0) {
          open = nCont++; // the first setting here in this state: its season from here on is kept
          wins0 = tot.wins; weeks0 = tot.weeks; spent0 = tot.spent; studs0 = tot.studs;
        }
      }
      let meOut = null;
      for (let wi = 0; wi < W && hit < 0; wi++) {
        const wk = weeks[wi];
        let lowT = -1, useForce = false;
        if (wi === 0 && s.chopped0 >= 0) {
          lowT = s.chopped0;
          useForce = true;
        } else {
          const off = (wi * C + c) * n1;
          let low = Infinity, mine = 0, line = Infinity;
          for (let a = 0; a < nAlive; a++) {
            const t = alive[a];
            let tt;
            if (wi === 0 && week0) tt = week0[c * T + t];
            else {
              const k = env.fa ? (t + env.faTurn[wi]) % FA_DEPTH : 0, mk = (rid[t] * env.nFA + k) * W + wi; // which free agents the team can start
              if (mk >= env.memoAt.length) growMemo(env, mk);
              if (env.memoAt[mk] === env.path) tt = env.memoV[mk];
              else {
                const lu = fill(env, env.fa ? withFA(env, rid[t], wi, k) : projOrder(env, rid[t], wi), avail, off);
                tt = 0;
                for (let k = 0; k < S; k++) if (lu[k] >= 0) tt += score[off + lu[k]];
                env.memoV[mk] = tt;
                env.memoAt[mk] = env.path;
              }
            }
            if (tt < low || lowT < 0) {
              low = tt;
              lowT = t;
            }
            if (t === meT) mine = tt;
            else if (tt < line) line = tt;
          }
          if (env.rec) recordWeek(env, wi, rid[meT], mine - line);
        }
        let at = 0;
        while (alive[at] !== lowT) at++;
        for (nAlive--; at < nAlive; at++) alive[at] = alive[at + 1];
        if (track) { // the league-wide tallies are only reported for the power-ranking settings
          tot.weeks_by[lowT] += wi;
          tot.burned[wi + 1] += budget[lowT];
        }
        if (lowT === meT) {
          meOut = wi;
          if (!track) break;
        }
        if (nAlive === 1 || wi === W - 1) break;
        auction(env, job, c, wi + 1, poolFor(env, rid[lowT], wi), alive, nAlive, rid, budget, env.futOf[wi], pr, boost, fitted, st, wk, useForce, r4);
        tot.spent += r4[0];
        tot.studs += r4[1];
        if (tot.sets && useForce) won = traceSet(env, tot.sets, r4[0]);
        if (track) {
          tot.league_spend[wi + 1] += r4[2];
          tot.top_price[wi + 1] += r4[3];
        } else if (useForce && open < 0) {
          if ((hit = seasonFrom(cont, nCont, s.cls, pr, wi + 1, alive, nAlive, rid, budget)) >= 0) break;
          open = nCont++;
          wins0 = tot.wins; weeks0 = tot.weeks; spent0 = tot.spent; studs0 = tot.studs;
        }
      }
      if (hit >= 0) { // a setting of this class has been here on this path, in this state: the rest of its season is this one's
        const f = hit * cont.KF + T;
        if (won) won[2] += cont.F[f];
        tot.wins += cont.F[f]; tot.weeks += cont.F[f + 1]; tot.spent += cont.F[f + 2]; tot.studs += cont.F[f + 3];
        continue;
      }
      if (track && nAlive === 1) {
        tot.win_by[alive[0]] += 1;
        tot.weeks_by[alive[0]] += W;
      }
      if (meOut === null) {
        const title = nAlive === 1 && alive[0] === meT ? 1 : 0;
        tot.wins += title;
        if (won) won[2] += title;
        tot.weeks += W;
      } else tot.weeks += meOut;
      if (open >= 0) {
        const f = open * cont.KF + T;
        cont.F[f] = tot.wins - wins0; cont.F[f + 1] = tot.weeks - weeks0; cont.F[f + 2] = tot.spent - spent0; cont.F[f + 3] = tot.studs - studs0;
      }
    }
  }
  return sets.map((s) => s.tot);
}

/** Count what I won in the first auction (env.won) for `spent` dollars. Returns its entry, for the titles. */
function traceSet(env, sets, spent) {
  const x = (sets[[...env.won].sort((a, b) => a - b).join("+")] ??= [0, 0, 0]);
  x[0]++;
  x[1] += spent;
  return x;
}

/** What a pilot keeps of a week I'm in: my margin over the lowest rival, and the weakest starters a player could replace. */
function recordWeek(env, wi, id, margin) {
  env.rec.margins[wi].push(margin, 1);
  const m = weakestFA(env, id, wi, env.fa ? (env.meT + env.faTurn[wi]) % FA_DEPTH : 0);
  for (let P = 0; P < POS.length; P++) env.rec.weak[wi].push(m[P]);
  env.rec.weak[wi].push(1);
}

/** C seasons under one setting, with what the rule is made from: see the interface at the top. */
export function pilotChunk(env, { ci, C, seed, setting, gain, H = null, keep = C }) {
  const weeks = () => Array.from({ length: env.W }, () => []);
  env.rec = { gain, H, until: env.path + keep, auctions: [], margins: weeks(), weak: weeks() };
  try {
    pathsChunk(env, { ci, C, seed, settings: [setting] });
    const { auctions, margins, weak } = env.rec;
    return { auctions, margins, weak };
  } finally {
    env.rec = null;
  }
}

/** The rule in the next auction: the one on waivers, or the one if team `chopped0` goes out this week. */
export function nextAuction(env, st, chopped0 = null) {
  const { T, meT, teams } = env, out = chopped0 === null ? -1 : teams.indexOf(chopped0), ai = out < 0 ? 0 : 1;
  const rid = Int32Array.from(env.baseRosters, (r) => intern(env, r)), budget = Float64Array.from(env.budget0), e = env.scratchSet;
  const alive = Int32Array.from([...Array(T).keys()].filter((t) => t !== out)), pool = out < 0 ? env.pendingPool : poolFor(env, rid[out], 0), fut = out < 0 ? env.fut0 : env.futOf[0];
  if (!pool || !fut || !fut.length) return [];
  budget[meT] = st.budget;
  env.path++;
  setCaps(env, alive, alive.length, budget);
  poolGains(env, rid[meT], pool, fut, env.meG, 0);
  rivalClaims(env, e, pool, alive, alive.length, rid, fut, new Rng(0), st.rival_boost || [0, 0], false, st.budget > 0, null);
  playerWorth(env, rid[meT], pool, fut[0], st.money, env.meV);
  ruleBids(env, e, st.money, ai, st.budget);
  return pool.map((i, j) => { const at = topCdf(env, e, j); return { i, v: env.meV[j], bid: env.meB[j], free: freeChance(env, e, j), win: LADDER.map((_, l) => (l ? 0.5 * (e.F[at + UNDER[l]] + e.F[at + AT[l]]) : e.F[at])) }; });
}

/** What each player would add to my log win chance from week w1 on if he joined my roster now, nobody dropped. */
export const faWorth = (env, st, players, w1 = 0) => playerWorth(env, intern(env, env.baseRosters[env.meT]), players, w1, st.money, new Float64Array(players.length));

/** The n players (indices) of a roster to drop before week w1, in order: each time the one its lineups miss least. */
export function dropOrder(env, roster, n, w1 = 0) {
  let r = [...roster];
  const out = [];
  while (out.length < n) {
    const j = dropFrom(env, intern(env, r), -1, w1);
    if (j < 0) break;
    out.push(r[j]);
    r = r.filter((_, k) => k !== j);
  }
  return out;
}

const MIN_JOBS = 8; // jobs it takes to measure a standard error from their spread

/** Standard error of the mean of the jobs' own means xs, or null from too few jobs. */
export function spreadSE(xs) {
  const J = xs.length, m = xs.reduce((a, x) => a + x, 0) / J;
  return J < MIN_JOBS ? null : Math.sqrt(xs.reduce((a, x) => a + (x - m) ** 2, 0) / (J - 1) / J);
}

/** Per-setting summary rows from every job's sums (parts[job][setting]), without the rule's tables. */
export function summarize(settings, parts) {
  return settings.map(({ money, ...st }, i) => {
    const rows = parts.map((p) => p[i]), n = rows.reduce((a, r) => a + r.n, 0), mean = (get) => rows.reduce((a, r) => a + get(r), 0) / n;
    const p = mean((r) => r.wins), row = { ...st, p_win: p, se: spreadSE(rows.map((r) => r.wins / r.n)) ?? Math.sqrt((p * (1 - p)) / n), e_weeks: mean((r) => r.weeks), avg_spent: mean((r) => r.spent), n };
    if (st.track_all) for (const k of ["win_by", "weeks_by", "league_spend", "top_price", "burned"]) row[k] = rows[0][k].map((_, j) => mean((r) => r[k][j]));
    return row;
  });
}
