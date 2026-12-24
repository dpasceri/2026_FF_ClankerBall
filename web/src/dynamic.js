// Season-with-auctions sims: what is a FAAB dollar worth, what does a claim or a pickup do to my chance to win.
//
// The game (guillotine/dynamic.py played it one path at a time): every week each team sets its lineup from projections
// (known injuries benched), the lowest score is chopped, and the chopped roster goes to a sealed-bid FAAB auction. Rivals
// bid from the fitted bid model; I bid by a rule planned for the league (rule.js), by a multiple of the league's typical
// bid, or, in the first auction, what a setting says. Nobody bids more than it takes to beat the richest other team
// (auction.js's bidCaps). Highest bid wins and pays its bid, claims are processed from the highest bid down, budgets and
// roster spots are enforced, and a team short of a spot drops whoever its lineups miss least (dropFrom). Players nobody
// paid for are then free: any team can take them at $0 (pickups), broke or not. And a lineup may start one free agent per
// position, the way managers cover a bye or an injury (startFA). test/reference-dynamic.js plays it that way, path by
// path; this file gives the same averages for less work.
//
// A path draws what lasts (injuries, how each player's level drifts, every rival's appetite for every player), and then,
// instead of drawing one score per player and week and seeing whether I'm out:
//   1. Every week is scored REPS times on the path. My chance to be in it falls to the share of the samples I survive,
//      and the season goes on from one of those, picked at random. A path so carries a weight, the product of those
//      shares, and never stops at my first bad week. Weeks' scores are independent given what lasts, so the expected
//      weight at the end is exactly my chance to win, for any REPS.
//   2. With one rival or two left to go, the season goes on from every rival who could be next, not from one.
//   3. All settings of a job are played on the path at once, as a tree. Settings whose auctions have all ended the same
//      way (every player to the same team, every rival with the same budget) are on one branch, even when my own bids
//      and budget differ between them: they are scored once, and only my bids are worked out for each. The branch splits
//      where an auction ends differently. A curve over my bid (or a set of bids on several players) costs little more
//      per extra point than the seasons that differ.
//   4. A rival's appetite for a player in a given auction is one uniform number per path, week, team and player,
//      looked up by key, so branches that drifted apart still see the same bidding, and differences between settings
//      are measured on the same luck.
// Injuries, levels, rivals' appetites and the first chop are stratified over a job's paths (Latin hypercube), and so are
// the REPS samples of every player's score; each path's own law stays exact.
//
// The REPS score samples are drawn once per job and every path of it reuses them, each NFL game's samples in its own
// rotation. So paths of one job aren't independent: standard errors come from the spread between jobs (summarize).
//
// ---- The interface (the same as the plain engine's, test/reference-dynamic.js; run.js uses nothing else)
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
// pathsChunk(env, {ci, C, seed, settings}) -> per setting, sums over C seasons, by weight: {wins, weeks, spent, studs, n: C}, with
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
// pathsChunk's job also takes reps (score samples per week, instead of REPS) and onAuction(frame), a look at the rivals' claims
// of every auction as drawn; both are for tests.
//
// ---- Inside
//
// Teams are 0..T-1 in base.teams order, positions are POS indices, rosters are numbered as they come up. What a path works
// out (lives, lineup totals, chop lines, gains, rankings, claims) is kept for the path under what it depends on, so any
// branch or setting that needs it again finds it; every such cache returns exactly what recomputing would.
import { Bids, PICKUP } from "./auction.js";
import { eligible, POS, slotOrder } from "./league.js";
import { Q } from "./model.js";
import { Rng } from "./rng.js";
import { hAt, LADDER, worthOf } from "./rule.js";
import { absence, LEVEL_STEP, uOf } from "./sim.js";
import { ndtr, ndtri0 } from "./stats.js";

export const HORIZON = 4;
export const MIN_GAIN = 2.0; // I don't bid on players worth less than this many lineup points a week
const MIN_PICKUP = 1.0; // ... and pick up an unclaimed one when he adds at least this many
export const FA_DEPTH = 3; // free agents kept per position and week: teams share them out, so not everyone streams the best one (who gets which is drawn, see fa in startPath)
export const REPS = 32; // score samples per path and week; a power of two
const ALL_NEXT = 2; // with this many rivals left (or fewer) the season goes on from each who could be next out
const MAX_ROSTERS = 4000; // rosters kept between paths; what is kept is exact, so this only trades memory for speed
const NP = POS.length + 1; // position index stride; the extra column is for positions without a slot
const N_PERM = 1024; // stratum orders are drawn from this many random permutations, each with its own random shift

// ---- random numbers by key: hash(k0, k1, x) is the x-th 32-bit number of stream (k0, k1)

const fmix = (h) => { // murmur3's finalizer
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35);
  return h ^ (h >>> 16);
};
const hash = (k0, k1, x) => fmix(Math.imul(fmix(x ^ k0), 0x9e3779b1) + k1);
const unit = (h) => ((h >>> 0) + 0.5) * 2.3283064365386963e-10; // uniform on (0, 1)
const TIE = 0x2545f491; // the tie-break draw of a bid is a second hash of its first
// x of a path's stream: bids at (auction * T + team) * n + player; then, by week,
const ROTATE = 0x5000000, PICK = 0x6000000, FIRST = 0x7000000; // a game's rotation, the samples to go on from, the first chop
const LIFE = 0xa000000, FREE = 0x8000000, FREE_TURN = 0x9000000; // 4 per player for his injuries and level; pickups, by auction as bids are: who wants whom, and the order the teams go in
const FA_TURN = 0xb000000; // by week: which free agents a team gets
// x of a job's stream: 4 per player-week of scores, then
const FACTORS = 0x1000000, BID_ROWS = 0x10000000, LIFE_ROWS = 0x20000000, FIRST_ROW = 0x30000000;

/** Random permutations of 0..n-1, `N_PERM` rows of them. */
function permTable(n, seed) {
  const p = new Uint16Array(N_PERM * n), rng = new Rng(seed, n);
  for (let o = 0; o < p.length; o += n) {
    for (let k = 0; k < n; k++) p[o + k] = k;
    for (let k = n - 1; k > 0; k--) {
      const j = Math.floor(rng.random() * (k + 1)), t = p[o + k];
      p[o + k] = p[o + j];
      p[o + j] = t;
    }
  }
  return p;
}
/** A stratum order for C paths out of 32 random bits (row << 16 | shift), and path c's stratum in it (0..C-1). */
const rowOf = (h, C) => ((h & (N_PERM - 1)) << 16) | (((h >>> 10) * C) / 4194304);
function stratum(perm, row, c, C) {
  const s = perm[(row >>> 16) * C + c] + (row & 0xffff);
  return s >= C ? s - C : s;
}

// exp(x) for |x| < 8 by table lookup, linear in between (relative error under 1.2e-7)
const EXP_STEP = 1024, EXP_N = 16 * EXP_STEP, EXP = Float64Array.from({ length: EXP_N + 2 }, (_, i) => Math.exp(i / EXP_STEP - 8));
function expT(x) {
  const y = (x + 8) * EXP_STEP, i = y | 0;
  return i >= 0 && i < EXP_N ? EXP[i] + (y - i) * (EXP[i + 1] - EXP[i]) : Math.exp(x);
}
const ODDS_STEP = 256, ODDS_N = 64 * ODDS_STEP, FREE_K = Math.exp(-PICKUP[0]);
/** (1 + g)^-p for gains g, in steps of 1/ODDS_STEP; powAt looks one up, linear in between. */
const powerTable = (p) => ({ p, v: Float64Array.from({ length: ODDS_N + 2 }, (_, i) => (1 + i / ODDS_STEP) ** -p) });
function powAt(tab, g) {
  const y = g * ODDS_STEP, i = y | 0, { v } = tab;
  return i < ODDS_N ? v[i] + (y - i) * (v[i + 1] - v[i]) : (1 + g) ** -tab.p;
}

// The dollar amounts at which the top rival bid's cdf is needed: every step b of LADDER and b - 1 (a tie is a coin flip).
// AT[l] and UNDER[l]: where they are in STEPS. A rival's bid is a lognormal rounded to whole dollars: at most b when below b + 0.5
const STEPS = [...new Set(LADDER.flatMap((b) => (b ? [b - 1, b] : [0])))].sort((a, b) => a - b), NS = STEPS.length;
const AT = LADDER.map((b) => STEPS.indexOf(b)), UNDER = LADDER.map((b) => STEPS.indexOf(Math.max(0, b - 1))), LN = STEPS.map((b) => Math.log(b + 0.5));
// the normal cdf on [-6, 6], PHI_STEP entries per unit, linear in between (error under 1e-6)
const PHI_N = 3072, PHI_STEP = PHI_N / 12, PHI_MID = PHI_N / 2, PHI = Float64Array.from({ length: PHI_N + 2 }, (_, i) => ndtr((i - PHI_MID) / PHI_STEP));
/** The normal cdf at x table entries. */
function phiAt(x) {
  const i = x | 0;
  return x <= 0 ? 0 : i >= PHI_N ? 1 : PHI[i] + (x - i) * (PHI[i + 1] - PHI[i]);
}

const grown = (a, C, n) => { const b = new C(n); if (a) b.set(a); return b; };

/** Worker-side state for pathsChunk, from the Universe data and run.js's {ctx, base}. */
export function prepDyn(U, { ctx, base }) {
  const { ix } = ctx, n = U.n, W = U.W, S = ctx.slots.length, teams = base.teams, T = teams.length;
  // slotsOf[p]: the slots position p can fill, as bits in bestLineup's fill order; posOf[k]: the positions slot k takes
  const slotsOf = new Int32Array(NP), posOf = new Int32Array(S);
  slotOrder(ctx.slots).forEach((s, k) => POS.forEach((p, pi) => { if (eligible(s, p)) { slotsOf[pi] |= 1 << k; posOf[k] |= 1 << pi; } }));
  const idxOf = (pids) => Int32Array.from(pids, (p) => ix.get(p));
  const baseRosters = teams.map((t) => idxOf(base.rosters[t])), pendingPool = base.pending_pool ? idxOf(base.pending_pool) : null;
  const ahead = (w0) => Array.from({ length: Math.max(0, Math.min(HORIZON, W - w0)) }, (_, k) => w0 + k);
  const futs = Array.from({ length: W + 1 }, (_, ai) => ahead(ai)); // the weeks the ai-th auction looks at (0: the pending one, w + 1: after week w)
  const bm = new Bids(ctx.bm);
  const maxLen = Math.max(ctx.spots + ctx.reserve.length, ...baseRosters.map((r) => r.length)) + 2; // one more while a claim is added, one more for a setting's own extra player
  const parked = Array.from({ length: W + 1 }, () => new Uint8Array(n)); // on injured reserve with no projection yet: he takes no roster spot
  for (const i of idxOf(ctx.reserve)) for (let w = 0; w < W && !(ctx.proj[w][i] > 0); w++) parked[w][i] = 1;
  const maxPool = Math.max(maxLen, pendingPool ? pendingPool.length : 0);
  const projF = new Float64Array(W * n), rosF = new Float64Array((W + 1) * n); // projection and rest-of-season value of player i in week w at w * n + i
  ctx.proj.forEach((x, w) => projF.set(x, w * n));
  ctx.rosVal.forEach((x, w) => rosF.set(x, w * n));
  const mostGain = new Float64Array(W * n); // no more than this can player i add to a lineup, by auction: his projection
  for (let ai = 0; ai < W; ai++)
    for (let i = 0; i < n; i++) mostGain[ai * n + i] = futs[ai].reduce((s, w) => s + projF[w * n + i], 0) / futs[ai].length + 2 / ODDS_STEP;
  // pickups: the odds against one are FREE_K * (1 + gain)^-c1
  const freeOdds = powerTable(PICKUP[1]);
  // faOf[w * FA_DEPTH + k]: the k-th best free agent of each position in week w, best first by projection
  const faOf = base.fa ? Array.from({ length: W * FA_DEPTH }, (_, x) => {
    const w = Math.floor(x / FA_DEPTH), pick = base.fa[w].map((list) => list[x % FA_DEPTH]).filter((i) => i !== undefined);
    return Int32Array.from(pick.map((i, k) => [i, k]).sort((p, q) => projF[w * n + q[0]] - projF[w * n + p[0]] || p[1] - q[1]).map((p) => p[0]));
  }) : null;
  // rotOf[w][i]: which players' scores hang together in week w (an NFL game; teams listed in two games join them)
  const rotOf = Array.from({ length: W }, (_, w) => {
    const g = U.game[w], t = U.team[w], ng = U.n_game[w], up = Int32Array.from({ length: ng + U.n_team[w] }, (_, k) => k);
    const root = (k) => { while (up[k] !== k) k = up[k]; return k; };
    for (let i = 0; i < n; i++) up[root(ng + t[i])] = root(g[i]);
    return Int32Array.from({ length: n }, (_, i) => root(g[i]));
  });
  const env = {
    U, n, W, S, T, teams, meT: teams.indexOf(ctx.me), ix, pos: ctx.posIdx, slotsOf, posOf, projF, rosF, rotOf,
    spots: ctx.spots, parked, weeks: base.weeks, week0Idx: pendingPool ? null : base.week0Idx, baseRosters, pendingPool, futs,
    budget0: Float64Array.from(teams, (t) => base.budget[t]), bids: bidTables(bm, teams, maxPool), mostGain, freeOdds, faOf, nFA: faOf ? FA_DEPTH : 1, maxLen, maxPool,
    // rosters by number, their lineup records, and two open-addressing tables (-1 = free): roster numbers by content,
    // and (roster, player, week) -> the roster a win turns it into
    cap: 0, nR: 0, rost: null, rlen: null, ord: null, olen: null, from: null, added: null, dropped: null, recOf: null, memoAt: null, memoO: null,
    capL: 0, nL: 0, weak: null, lineup: null, best: null, nBest: null, recAt: null, recO: null, recFA: null,
    idTab: new Int32Array(1 << 12).fill(-1), trN: 0, trId: new Int32Array(1 << 12).fill(-1), trAdd: new Int32Array(1 << 12), trVal: new Int32Array(1 << 12),
    // the job: its shared score samples (sampAt, facAt: the job they were drawn for) and stratum orders
    job: 0, C: 0, M: 0, b0: 0, b1: 0, permC: null, permM: null, samp: null, sampAt: new Int32Array(W * n), fac: null, facAt: new Int32Array(W),
    bidRow: new Int32Array((W + 1) * T * n), lifeRow: new Int32Array(3 * n), firstRow: 0, br: new Rng(0), sets: [], boost: null, boostI: 0, rec: null, onAuction: null, ownFA: false,
    // the path: its number, its key, who plays (w * (n + 1) + i) and at what level (w * n + i)
    path: 0, c: 0, k0: 0, k1: 0, pr: new Rng(0), lifeAt: new Int32Array(n + 1), avail: new Uint8Array(W * (n + 1)), level: new Float64Array(W * n), steps: new Float64Array(W + 1), fa: new Int32Array(W),
    // ... its lineup totals (M samples each), chop lines, and teams' gains, rankings and claims by auction so far, all found again by what they depend on
    nTot: 0, tot: null, lnN: 0, lnHead: new Int32Array(W), lnNext: null, lnKey: null, lnV: null,
    gnN: 0, gnHead: new Int32Array((W + 1) * T), gnNext: new Int32Array(256), gnId: new Int32Array(256), gnPool: new Int32Array(256), gnAt: new Int32Array(256), gnClaims: new Int32Array(256), gV: new Float64Array(4096), gVN: 0,
    rkN: 0, rkHead: new Int32Array(W + 1), rkNext: new Int32Array(64), rkPool: new Int32Array(64), rk: new Int32Array(64 * maxPool),
    clN: 0, clNext: new Int32Array(256), clCap: new Float64Array(256), clRank: new Int32Array(256), clBoost: new Int32Array(256), clAt: new Int32Array(256), clCnt: new Int32Array(256),
    qN: 0, qB: new Float64Array(4096), qU: new Float64Array(4096), qG: new Float64Array(4096), qJ: new Int32Array(4096),
    // ... who might take whom for free (bits by team, by auction * n + player) and the order the teams go in (auction * T)
    freeAt: new Int32Array((W + 1) * n), freeBy: new Int32Array((W + 1) * n), turnAt: new Int32Array(W + 1), turn: new Int32Array((W + 1) * T), turnU: new Float64Array(T),
    frames: null,
    // scratch
    picked: new Int32Array(S), at: new Int32Array(S + 4), mul: new Float64Array(S + 4), tmp: new Int32Array(Math.max(maxLen, S + POS.length)), starts: new Int32Array(n + 1), startsNo: 0, el: new Float64Array(HORIZON * NP), fo: new Int32Array(HORIZON),
  };
  growRosters(env, 1024);
  growRecords(env, 4096);
  return env;
}

// ---- rosters

function growRosters(env, cap) {
  const { maxLen, W } = env;
  env.rost = grown(env.rost, Int16Array, cap * maxLen); // the players, in roster order (which breaks ties between equal projections)
  env.rlen = grown(env.rlen, Uint8Array, cap);
  env.from = grown(env.from, Int32Array, cap); // the roster it came from (-1: none), who was added and who was dropped (-1: nobody)
  env.added = grown(env.added, Int16Array, cap);
  env.dropped = grown(env.dropped, Int16Array, cap);
  env.ord = grown(env.ord, Int16Array, cap * W * maxLen); // per week: who has a projection, best first
  env.olen = grown(env.olen, Uint8Array, cap * W); // 0: not worked out yet, else 1 + how many
  env.recOf = grown(env.recOf, Int32Array, cap * W); // 0: not worked out yet, else 1 + its lineup record
  env.memoAt = grown(env.memoAt, Int32Array, cap * W * env.nFA); // the path memoO was filled on, by week and free agents
  env.memoO = grown(env.memoO, Int32Array, cap * W * env.nFA);
  env.cap = cap;
}

// A lineup record: a full-strength lineup and what follows from it. Rosters that differ on the bench share one.
function growRecords(env, cap) {
  env.weak = grown(env.weak, Float64Array, cap * NP); // the weakest starter a player of each position would displace
  env.lineup = grown(env.lineup, Int16Array, cap * env.S); // by slot, in fill order (-1 = empty)
  env.best = grown(env.best, Int16Array, cap * env.S); // the starters, best first
  env.nBest = grown(env.nBest, Uint8Array, cap);
  env.recAt = grown(env.recAt, Int32Array, cap); // the path recO was filled on; minus the path: someone in it is out
  env.recO = grown(env.recO, Int32Array, cap);
  env.recFA = grown(env.recFA, Int32Array, cap * FA_DEPTH); // 0: not worked out yet, else 1 + the record with the k-th free agents to start
  env.capL = cap;
}

/** Empty the roster store; returns the roster numbers of the teams as they are. */
function forgetRosters(env) {
  env.idTab.fill(-1);
  env.trId.fill(-1);
  env.trN = env.nR = env.nL = 0;
  return Int32Array.from(env.baseRosters, (r) => intern(env, r, r.length, -1, -1, -1));
}

function hashRoster(r, o, len) {
  let h = 0x811c9dc5;
  for (let k = 0; k < len; k++) h = Math.imul(h ^ r[o + k], 0x01000193);
  return h ^ (h >>> 15);
}

/** Roster number for the first len entries of r, and how it came about if it is new. */
function intern(env, r, len, from, added, dropped) {
  const { maxLen, W } = env;
  let tab = env.idTab, mask = tab.length - 1, at = hashRoster(r, 0, len) & mask;
  seek: for (let id; (id = tab[at]) >= 0; at = (at + 1) & mask) {
    if (env.rlen[id] !== len) continue;
    const o = id * maxLen, rost = env.rost;
    for (let k = 0; k < len; k++) if (rost[o + k] !== r[k]) continue seek;
    return id;
  }
  if (env.nR === env.cap) growRosters(env, 2 * env.cap);
  const id = env.nR++;
  for (let k = 0; k < len; k++) env.rost[id * maxLen + k] = r[k];
  env.rlen[id] = len;
  env.from[id] = from; env.added[id] = added; env.dropped[id] = dropped;
  for (let x = id * W; x < (id + 1) * W; x++) env.olen[x] = env.recOf[x] = 0; // (memoAt can stay: roster numbers are reused between paths only)
  tab[at] = id;
  if (2 * (id + 1) > tab.length) { // keep the table under half full
    tab = env.idTab = new Int32Array(2 * tab.length).fill(-1);
    mask = tab.length - 1;
    for (let k = 0; k <= id; k++) {
      let a = hashRoster(env.rost, k * maxLen, env.rlen[k]) & mask;
      while (tab[a] >= 0) a = (a + 1) & mask;
      tab[a] = k;
    }
  }
  return id;
}

const trHash = (id, add) => Math.imul(Math.imul(id, 0x9e3779b1) ^ add, 0x85ebca6b) >>> 8;

/** Roster id without player i. */
function without(env, id, i) {
  const { tmp, rost, maxLen } = env, r0 = id * maxLen;
  let len = 0;
  for (let k = 0; k < env.rlen[id]; k++) if (rost[r0 + k] !== i) tmp[len++] = rost[r0 + k];
  return intern(env, tmp, len, id, -1, i);
}

/**
 * Who goes from roster id before week w1 when it is short of a spot, keep (just won, or -1) staying: of the players who
 * would never start in the weeks left, the lowest rest-of-season projection; if everyone would start some week, the one
 * whose loss costs the projected lineups the least. Parked players don't free a spot. -1 if there's nobody to drop.
 */
function dropFrom(env, id, w1, keep) {
  const { W, S, n, rosF, projF, maxLen, starts } = env, r0 = id * maxLen, len = env.rlen[id], v0 = w1 * n, parked = env.parked[w1];
  const no = ++env.startsNo;
  for (let w = w1; w < W; w++) {
    const l = recordOf(env, id, w), { best } = env;
    for (let k = 0; k < env.nBest[l]; k++) starts[best[l * S + k]] = no;
  }
  const { rost } = env;
  let drop = -1;
  for (let k = 0; k < len; k++) {
    const i = rost[r0 + k];
    if (i !== keep && !parked[i] && starts[i] !== no && (drop < 0 || rosF[v0 + i] < rosF[v0 + drop])) drop = i;
  }
  if (drop >= 0) return drop;
  let least = Infinity;
  for (let k = 0; k < len; k++) {
    const i = rost[r0 + k];
    if (i === keep || parked[i]) continue;
    let cost = 0;
    for (let w = w1; w < W; w++) cost += lineupTotal(env, id, w, -1) - lineupTotal(env, id, w, i);
    if (cost < least) { least = cost; drop = i; }
  }
  return drop;
}

/** Projected points of roster id's lineup in week w without player out (-1: at full strength). */
function lineupTotal(env, id, w, out) {
  if (!env.olen[id * env.W + w]) orderOf(env, id, w);
  const { slotsOf, pos, S, ord, projF } = env, o = (id * env.W + w) * env.maxLen, len = env.olen[id * env.W + w] - 1, p0 = w * env.n;
  let open = (1 << S) - 1, tot = 0;
  for (let j = 0; j < len && open !== 0; j++) {
    const i = ord[o + j], fit = i === out ? 0 : open & slotsOf[pos[i]];
    if (fit === 0) continue;
    open ^= fit & -fit;
    tot += projF[p0 + i];
  }
  return tot;
}

/** Roster `id` after winning player i before week w1: appended, and with no spot open dropFrom's choice goes. */
function moveTo(env, id, i, w1) {
  const add = i * env.W + w1;
  let ids = env.trId, mask = ids.length - 1, at = trHash(id, add) & mask;
  for (; ids[at] >= 0; at = (at + 1) & mask) if (ids[at] === id && env.trAdd[at] === add) return env.trVal[at];
  const { tmp, rost, maxLen } = env, r0 = id * maxLen, len = env.rlen[id];
  for (let k = 0; k < len; k++) tmp[k] = rost[r0 + k];
  tmp[len] = i;
  const parked = env.parked[w1];
  let over = -env.spots;
  for (let k = 0; k <= len; k++) if (!parked[tmp[k]]) over++;
  let nid = intern(env, tmp, len + 1, id, i, -1);
  for (; over > 0; over--) { // more than one goes only if someone is back from injured reserve
    const x = dropFrom(env, nid, w1, i);
    if (x < 0) break;
    nid = without(env, nid, x);
  }
  ids[at] = id;
  env.trAdd[at] = add;
  env.trVal[at] = nid;
  if (2 * ++env.trN > ids.length) { // keep the table under half full
    const { trAdd, trVal } = env, old = ids, size = 2 * ids.length;
    ids = env.trId = new Int32Array(size).fill(-1);
    env.trAdd = new Int32Array(size);
    env.trVal = new Int32Array(size);
    mask = size - 1;
    for (let a = 0; a < old.length; a++) {
      if (old[a] < 0) continue;
      let b = trHash(old[a], trAdd[a]) & mask;
      while (ids[b] >= 0) b = (b + 1) & mask;
      ids[b] = old[a];
      env.trAdd[b] = trAdd[a];
      env.trVal[b] = trVal[a];
    }
  }
  return nid;
}

/** Work out who on roster id has a projection in week w, best first (env.ord); ties keep roster order. */
function orderOf(env, id, w) {
  const { n, W, maxLen, projF, ord, olen } = env, x0 = id * W + w, o0 = x0 * maxLen, p0 = w * n, up = env.from[id];
  let m = 0;
  if (up >= 0) { // the order before the last move, without the player dropped and with the new one put in
    if (!olen[up * W + w]) orderOf(env, up, w);
    const u0 = (up * W + w) * maxLen, len = olen[up * W + w] - 1, d = env.dropped[id], i = env.added[id], x = i < 0 ? 0 : projF[p0 + i];
    for (let j = 0; j < len; j++) if (ord[u0 + j] !== d) ord[o0 + m++] = ord[u0 + j];
    if (x > 0) {
      let j = m++;
      for (; j > 0 && projF[p0 + ord[o0 + j - 1]] < x; j--) ord[o0 + j] = ord[o0 + j - 1];
      ord[o0 + j] = i;
    }
  } else {
    const { rost } = env, r0 = id * maxLen, len = env.rlen[id];
    for (let k = 0; k < len; k++) { // stable insertion
      const i = rost[r0 + k], x = projF[p0 + i];
      if (!(x > 0)) continue;
      let j = m++;
      for (; j > 0 && projF[p0 + ord[o0 + j - 1]] < x; j--) ord[o0 + j] = ord[o0 + j - 1];
      ord[o0 + j] = i;
    }
  }
  olen[x0] = m + 1;
}

/**
 * bestLineup's greedy fill in week w from the players of roster id, and the free agents fa, who are available on this
 * path, into env.picked (-1 = empty slot). Best player first (his own before a free agent projected the same), each
 * takes the first open slot he fits. That is the fill slot by slot: the first player who fits slot 0 takes it, and with
 * the two of them set aside the rest is the same problem again.
 */
function fill(env, id, w, fa) {
  if (!env.olen[id * env.W + w]) orderOf(env, id, w);
  if (env.ownFA && fa !== null) fa = fa.filter((i) => !env.rost.subarray(id * env.maxLen, id * env.maxLen + env.rlen[id]).includes(i)); // he's his own already
  const { slotsOf, pos, picked, S, ord, avail, projF, lifeAt, path } = env, o = (id * env.W + w) * env.maxLen, len = env.olen[id * env.W + w] - 1, off = w * (env.n + 1), p0 = w * env.n, nf = fa === null ? 0 : fa.length;
  let open = (1 << S) - 1;
  for (let k = 0; k < S; k++) picked[k] = -1;
  for (let j = 0, q = 0; j + q < len + nf && open !== 0;) {
    const i = q === nf || (j < len && projF[p0 + ord[o + j]] >= projF[p0 + fa[q]]) ? ord[o + j++] : fa[q++], fit = open & slotsOf[pos[i]];
    if (fit === 0) continue;
    if (lifeAt[i] !== path) drawLife(env, i);
    if (avail[off + i] === 0) continue;
    const b = fit & -fit;
    open ^= b;
    picked[31 - Math.clz32(b)] = i;
  }
}

/** The number of roster id's lineup record in week w. */
function recordOf(env, id, w) {
  const x0 = id * env.W + w;
  if (env.recOf[x0]) return env.recOf[x0] - 1;
  const { S, n, projF, pos, tmp } = env, p0 = w * n;
  let len = 0; // the candidates, best first, in tmp
  if (env.from[id] >= 0) {
    const l = recordOf(env, env.from[id], w), i = env.added[id], d = env.dropped[id], o = l * S, x = i < 0 ? 0 : projF[p0 + i], nb = env.nBest[l], { best } = env;
    let kept = true;
    if (d >= 0) for (let k = 0; k < nb; k++) if (best[o + k] === d) kept = false;
    if (kept) {
      if (i < 0 || !(x > env.weak[l * NP + pos[i]])) { // the last move didn't touch the lineup: same record as before it
        env.recOf[x0] = l + 1;
        return l;
      }
      let k = 0; // the new player starts, and nobody comes off the bench for that: it's him and the starters so far
      for (; k < nb && projF[p0 + best[o + k]] >= x; k++) tmp[len++] = best[o + k];
      tmp[len++] = i;
      for (; k < nb; k++) tmp[len++] = best[o + k];
    }
  }
  if (len === 0) {
    if (!env.olen[x0]) orderOf(env, id, w);
    const o = x0 * env.maxLen;
    len = env.olen[x0] - 1;
    for (let k = 0; k < len; k++) tmp[k] = env.ord[o + k];
  }
  const l = newRecord(env, w, len);
  env.recOf[x0] = l + 1;
  return l;
}

/** A new lineup record for week w from the first len players in env.tmp, best first. */
function newRecord(env, w, len) {
  if (env.nL === env.capL) growRecords(env, 2 * env.capL);
  const l = env.nL++, { S, tmp, pos, projF, weak, lineup, best, slotsOf, posOf } = env, l0 = l * S, e0 = l * NP, p0 = w * env.n;
  let open = (1 << S) - 1, nb = 0;
  for (let k = 0; k < S; k++) lineup[l0 + k] = -1;
  for (let p = 0; p < NP; p++) weak[e0 + p] = NaN; // (stays that way for positions without a slot)
  for (let j = 0; j < len && open !== 0; j++) { // as in fill
    const i = tmp[j], fit = open & slotsOf[pos[i]];
    if (fit === 0) continue;
    const b = fit & -fit, k = 31 - Math.clz32(b), x = projF[p0 + i];
    open ^= b;
    lineup[l0 + k] = i;
    best[l0 + nb++] = i;
    for (let ps = posOf[k], p = 0; ps !== 0; ps >>= 1, p++) if (ps & 1) weak[e0 + p] = x; // best first, so the last one in is the weakest
  }
  for (let p = 0; p < POS.length; p++) if (open & slotsOf[p]) weak[e0 + p] = 0; else if (slotsOf[p] === 0) weak[e0 + p] = Infinity;
  env.nBest[l] = nb;
  env.recAt[l] = 0;
  for (let k = 0; k < FA_DEPTH; k++) env.recFA[l * FA_DEPTH + k] = 0;
  return l;
}

/**
 * The record of the lineup in record l (of week w) when the k-th best free agents can start too: l itself if none would. One
 * who starts for the team already is not a free agent (a setting can put one on my roster); on its bench he wouldn't start.
 */
function startFA(env, l, w, k) {
  const at = l * FA_DEPTH + k;
  if (env.recFA[at]) return env.recFA[at] - 1;
  const { S, projF, pos, tmp, weak, best } = env, p0 = w * env.n, o = l * S, nb = env.nBest[l];
  let fa = env.faOf[w * FA_DEPTH + k];
  if (env.ownFA) fa = fa.filter((i) => !best.subarray(o, o + nb).includes(i));
  let r = l, start = false;
  for (let q = 0; q < fa.length; q++) if (projF[p0 + fa[q]] > weak[l * NP + pos[fa[q]]]) start = true;
  if (start) { // nobody comes off the bench for that: it's the starters and the free agents
    let len = 0;
    for (let j = 0, q = 0; j + q < nb + fa.length;) tmp[len++] = q === fa.length || (j < nb && projF[p0 + best[o + j]] >= projF[p0 + fa[q]]) ? best[o + j++] : fa[q++];
    r = newRecord(env, w, len);
  }
  env.recFA[at] = r + 1;
  return r;
}

/** Roster `id`'s weakest starters in the weeks `fut`, and those weeks' offsets into projF, into env.el / env.fo. */
function lookAhead(env, id, fut) {
  const { el, fo, n } = env;
  for (let k = 0; k < fut.length; k++) {
    const l = recordOf(env, id, fut[k]), { weak } = env;
    for (let p = 0; p < NP; p++) el[k * NP + p] = weak[l * NP + p];
    fo[k] = fut[k] * n;
  }
}

/** Average weekly lineup points player i would add, for the roster lookAhead was last called on. */
function gainOf(env, i, F) {
  const { projF, el, fo } = env, P = env.pos[i];
  let g = 0;
  for (let k = 0; k < F; k++) {
    const d = projF[fo[k] + i] - el[k * NP + P];
    if (d > 0) g += d;
  }
  return g / F;
}

// ---- a job's shared draws

function startJob(env, { ci, C, seed, reps: M = REPS }) {
  const { W, n, T, bidRow, lifeRow } = env;
  if (env.M !== M) {
    env.M = M;
    env.permM = permTable(M, 0x5eed);
    env.samp = new Float32Array(2 * W * n * M);
    env.fac = Array.from({ length: W }, (_, w) => new Float64Array((env.U.n_game[w] + env.U.n_team[w]) * M));
    env.tot = new Float64Array(256 * M);
    env.lnNext = new Int32Array(64);
    env.lnKey = new Int32Array(64 * (2 * T + 1));
    env.lnV = new Float64Array(64 * 2 * M);
  }
  if (env.C !== C) {
    env.C = C;
    env.permC = permTable(C, 0x5eee);
  }
  env.job++;
  const r = new Rng(seed, ci, 2), b0 = (env.b0 = r.nextI32()), b1 = (env.b1 = r.nextI32());
  for (let x = 0; x < bidRow.length; x++) bidRow[x] = rowOf(hash(b0, b1, BID_ROWS + x), C);
  for (let x = 0; x < lifeRow.length; x++) lifeRow[x] = rowOf(hash(b0, b1, LIFE_ROWS + x), C);
  env.firstRow = rowOf(hash(b0, b1, FIRST_ROW), C);
}

/** The job's generator for player-week x (or, from FACTORS on, week x's factors), whoever asks first. */
function jobRng(env, x) {
  const { b0, b1, br } = env;
  br.a = hash(b0, b1, 4 * x); br.b = hash(b0, b1, 4 * x + 1); br.c = hash(b0, b1, 4 * x + 2); br.d = hash(b0, b1, 4 * x + 3) | 1;
  return br;
}

/** Player i's M score samples for week w at his level of today: offset into env.samp, where they stand twice in a row. */
function samplesOf(env, w, i) {
  const x = w * env.n + i, o = 2 * x * env.M;
  if (env.sampAt[x] !== env.job) drawSamples(env, w, i, x, o);
  return o;
}

function drawSamples(env, w, i, x, o) {
  const { U, M, permM, samp } = env, fac = env.fac[w], ng = U.n_game[w], mask = M - 1;
  if (env.facAt[w] !== env.job) { // the week's game and team factors, one sample in each stratum of the normal
    env.facAt[w] = env.job;
    const rng = jobRng(env, FACTORS + w), sg = Math.sqrt(U.game_share), st = Math.sqrt(1 - U.game_share);
    for (let j = 0; j < ng + U.n_team[w]; j++) {
      const sc = j < ng ? sg : st, h = rng.nextI32() >>> 0, r = (h & (N_PERM - 1)) * M, sh = h >>> 10;
      for (let m = 0; m < M; m++) fac[j * M + m] = sc * ndtri0((((permM[r + m] + sh) & mask) + rng.random()) / M);
    }
  }
  env.sampAt[x] = env.job;
  const g = U.game[w][i] * M, t = (ng + U.team[w][i]) * M, load = U.load[i], cload = U.cload[i], q = U.qflat[w], qb = i * Q;
  const rng = jobRng(env, x), h = rng.nextI32() >>> 0, r = (h & (N_PERM - 1)) * M, sh = h >>> 10;
  for (let m = 0; m < M; m++) {
    const u = uOf(load * (fac[g + m] + fac[t + m]) + cload * ndtri0((((permM[r + m] + sh) & mask) + rng.random()) / M));
    const i0 = u >= Q - 2 ? Q - 2 : u | 0, fr = u - i0, b = qb + i0;
    samp[o + m] = q[b] + fr * (q[b + 1] - q[b]);
  }
  if (w === 0 && U.anyLocked && U.started[i]) for (let m = 0; m < M; m++) samp[o + m] = U.pts0[i] + U.frac_left[i] * samp[o + m]; // a game under way
  for (let m = 0; m < M; m++) samp[o + M + m] = samp[o + m];
}

// ---- a path

/** Start path c: its key. Everything else about it is drawn when it is first asked for. */
function startPath(env, seed, ci, c) {
  const r = new Rng(seed, ci, c, 1);
  env.path++;
  env.c = c;
  env.k0 = r.nextI32();
  env.k1 = r.nextI32();
  for (let w = 0; w < env.W; w++) env.fa[w] = (hash(env.k0, env.k1, FA_TURN + w) >>> 0) % FA_DEPTH; // team t can start the (t + fa[w])-th best free agents in week w
  env.nTot = env.lnN = env.gnN = env.gVN = env.rkN = env.clN = env.qN = 0;
  env.lnHead.fill(-1);
  env.gnHead.fill(-1);
  env.rkHead.fill(-1);
}

/** Draw what lasts for player i on this path: is he available and at what level, week by week. Same law as sim.js's drawFirst and drawLater. */
function drawLife(env, i) {
  const { U, W, n, level, avail, pr, permC, C, c, lifeRow, steps, k0, k1 } = env, n1 = n + 1, { haz, p_long: pLong, p_geo: pGeo } = U;
  env.lifeAt[i] = env.path;
  const x = LIFE + 4 * i;
  pr.a = hash(k0, k1, x); pr.b = hash(k0, k1, x + 1); pr.c = hash(k0, k1, x + 2); pr.d = hash(k0, k1, x + 3) | 1;
  const spread = (row) => (stratum(permC, row, c, C) + pr.random()) / C;
  level[i] = 1;
  for (let w = 0; w < W; w++) avail[w * n1 + i] = 1;
  // this week an injury tag decides who sits, and sitting starts an absence. After that u falls in the week the next
  // one starts, each week's share being its hazard times the chance he got there
  let w = 1;
  if (haz[0][i] > 0 && !(U.anyLocked && U.started[i]) && spread(lifeRow[n + i]) < haz[0][i]) {
    w = Math.min(W, absence(pr, pLong[i], pGeo[i]));
    for (let x = 0; x < w; x++) avail[x * n1 + i] = 0;
  }
  if (W === 1) return;
  for (let u = spread(lifeRow[i]), stay = 1; ; u = pr.random(), stay = 1) {
    for (; w < W; w++) {
      const share = stay * haz[w][i];
      if (u < share) break;
      u -= share;
      stay -= share;
    }
    if (w >= W) break;
    for (const back = Math.min(W, w + absence(pr, pLong[i], pGeo[i])); w < back; w++) avail[w * n1 + i] = 0;
  }
  // the level is a random walk: its steps, shifted so that where they end is stratified (given their sum, normal
  // steps are what they are around it, so this is still a random walk)
  const drift = -0.5 * LEVEL_STEP * LEVEL_STEP, rW = 1 / Math.sqrt(W - 1);
  let sum = 0, lv = 0;
  for (let x = 1; x < W; x++) sum += steps[x] = pr.normal();
  const shift = (ndtri0(spread(lifeRow[2 * n + i])) - sum * rW) * rW;
  for (let x = 1; x < W; x++) {
    lv += (steps[x] + shift) * LEVEL_STEP;
    level[x * n + i] = expT(lv + drift * x);
  }
}

/** M samples of roster id's lineup total in week w on this path: offset into env.tot. t: the team, which decides
 * the free agents it can start and, in a week under way, its lineup. */
function totals(env, id, w, t) {
  const { S, n, avail, picked, path, week0Idx, faOf } = env, kf = faOf === null ? 0 : (t + env.fa[w]) % FA_DEPTH, x0 = (id * env.W + w) * env.nFA + kf;
  if (w === 0 && week0Idx) { // partly locked lineups: starter, first and second sub by slot
    if (env.memoAt[x0] === path) return env.memoO[x0];
    for (let k = 0, a0 = t * 3 * S; k < S; k++) {
      const a = week0Idx[a0 + k], b1 = week0Idx[a0 + S + k], b2 = week0Idx[a0 + 2 * S + k];
      for (const i of [a, b1, b2]) if (i < n && env.lifeAt[i] !== path) drawLife(env, i);
      picked[k] = a < n && avail[a] ? a : b1 < n && avail[b1] ? b1 : b2 < n && avail[b2] ? b2 : -1;
    }
  } else {
    const l0 = recordOf(env, id, w), l = faOf === null ? l0 : startFA(env, l0, w, kf), { recAt, lineup } = env;
    if (recAt[l] === path) return env.recO[l]; // everyone in it is available
    if (recAt[l] !== -path) {
      let all = 1;
      for (let k = 0; k < S; k++) {
        const i = (picked[k] = lineup[l * S + k]);
        if (i < 0) continue;
        if (env.lifeAt[i] !== path) drawLife(env, i);
        all &= avail[w * (n + 1) + i];
      }
      if (all) {
        recAt[l] = path;
        return (env.recO[l] = addUp(env, w));
      }
      recAt[l] = -path; // someone in it is out, so it depends on the bench
    }
    if (env.memoAt[x0] === path) return env.memoO[x0];
    fill(env, id, w, faOf === null ? null : faOf[w * FA_DEPTH + kf]);
  }
  env.memoAt[x0] = path;
  return (env.memoO[x0] = addUp(env, w));
}

/** M samples of the total of the lineup in env.picked. Each NFL game's samples start at their own random place on this path. */
function addUp(env, w) {
  const { M, S, n, picked, level, k0, k1, at, mul } = env, rot = env.rotOf[w], o = env.nTot++ * M, mask = M - 1;
  if (o + M > env.tot.length) env.tot = grown(env.tot, Float64Array, 2 * env.tot.length);
  const { tot, samp } = env;
  let c = 0;
  for (let k = 0; k < S; k++) {
    const i = picked[k];
    if (i < 0) continue;
    at[c] = samplesOf(env, w, i) + (hash(k0, k1, ROTATE + w * 4096 + rot[i]) & mask);
    mul[c++] = level[w * n + i];
  }
  for (; c === 0 || c & 3; c++) { at[c] = 0; mul[c] = 0; }
  for (let k = 0; k < c; k += 4) {
    const a0 = at[k], a1 = at[k + 1], a2 = at[k + 2], a3 = at[k + 3], f0 = mul[k], f1 = mul[k + 1], f2 = mul[k + 2], f3 = mul[k + 3];
    if (k === 0) for (let m = 0; m < M; m++) tot[o + m] = f0 * samp[a0 + m] + f1 * samp[a1 + m] + f2 * samp[a2 + m] + f3 * samp[a3 + m];
    else for (let m = 0; m < M; m++) tot[o + m] += f0 * samp[a0 + m] + f1 * samp[a1 + m] + f2 * samp[a2 + m] + f3 * samp[a3 + m];
  }
  return o;
}

/**
 * The scores I have to beat, one per sample: the lowest total among the rivals ahead of me in team order (the earliest
 * team goes on a tie, so I survive one with them), then M more for the rivals behind me. Offset into env.lnV.
 */
function linesOf(env, w, nA, al, off) {
  const { M, T, meT, lnHead } = env, K = 2 * T + 1;
  seek: for (let e = lnHead[w]; e >= 0; e = env.lnNext[e]) {
    const o = e * K, key = env.lnKey;
    if (key[o] !== nA) continue;
    for (let a = 0; a < nA; a++) if (key[o + 1 + a] !== off[a] || key[o + 1 + T + a] !== al[a]) continue seek;
    return 2 * M * e;
  }
  const e = env.lnN++;
  if (e === env.lnNext.length) {
    env.lnNext = grown(env.lnNext, Int32Array, 2 * e);
    env.lnKey = grown(env.lnKey, Int32Array, 2 * e * K);
    env.lnV = grown(env.lnV, Float64Array, 4 * e * M);
  }
  const L = env.lnV, X = env.tot, key = env.lnKey, lB = 2 * M * e, lA = lB + M;
  env.lnNext[e] = lnHead[w];
  lnHead[w] = e;
  key[e * K] = nA;
  for (let a = 0; a < nA; a++) { key[e * K + 1 + a] = off[a]; key[e * K + 1 + T + a] = al[a]; }
  for (let m = 0; m < 2 * M; m++) L[lB + m] = Infinity;
  for (let a = 0; a < nA; a++) {
    const o = off[a], q = al[a] < meT ? lB : lA;
    for (let m = 0; m < M; m++) { const x = X[o + m]; if (x < L[q + m]) L[q + m] = x; }
  }
  return lB;
}

/** Which of the nA teams whose totals start at off scores lowest in sample m (the earliest on a tie). */
function lowest(X, off, nA, m) {
  let lo = Infinity, la = 0;
  for (let a = 0; a < nA; a++) {
    const y = X[off[a] + m];
    if (y < lo) { lo = y; la = a; }
  }
  return la;
}

// ---- auctions

/** The players up for auction after team lowT went out in week wi (wi = -1: the pending roster), into f.pool: how many. */
function poolOf(env, f, wi, lowT) {
  const { pool } = f, { pendingPool, rost, rosF } = env;
  if (wi < 0) {
    pool.set(pendingPool);
    return pendingPool.length;
  }
  const id = f.rid[lowT], o = id * env.maxLen, v0 = (wi + 1) * env.n;
  let nPool = 0;
  for (let k = 0; k < env.rlen[id]; k++) if (rosF[v0 + rost[o + k]] > 0) pool[nPool++] = rost[o + k];
  return nPool;
}

/** Average weekly lineup points each player of the pool would add to roster id of team t in the ai-th auction: entry e, gV[gnAt[e] + j]. */
function gainsOf(env, ai, t, id, poolKey, pool, nPool) {
  const h = ai * env.T + t;
  for (let e = env.gnHead[h]; e >= 0; e = env.gnNext[e]) if (env.gnId[e] === id && env.gnPool[e] === poolKey) return e;
  if (env.gnN === env.gnNext.length) for (const k of ["gnNext", "gnId", "gnPool", "gnAt", "gnClaims"]) env[k] = grown(env[k], Int32Array, 2 * env.gnN);
  if (env.gVN + nPool > env.gV.length) env.gV = grown(env.gV, Float64Array, 2 * env.gV.length + nPool);
  const e = env.gnN++, at = env.gVN, fut = env.futs[ai], { gV } = env;
  env.gnNext[e] = env.gnHead[h];
  env.gnHead[h] = e;
  env.gnId[e] = id; env.gnPool[e] = poolKey; env.gnAt[e] = at; env.gnClaims[e] = -1;
  env.gVN += nPool;
  lookAhead(env, id, fut);
  for (let j = 0; j < nPool; j++) gV[at + j] = gainOf(env, pool[j], fut.length);
  return e;
}

// ---- the bid model (auction.js: Bids.q and Bids.m), taken apart into factors that are looked up. What team t bids on a
// player depends on his gain to it, his rank on offer, its cap and who it is:
//   odds against a bid = teamOdds[t] * rankOdds * (1 + gain)^-a1        log bid = m0 + m1 * gain + capLog + rankLog + teamLog[t] + sigma z
// Ranks go by half steps (ties share the average rank): rank r is entry 2r.

function bidTables(bm, teams, maxPool) {
  const { a, beta, sigma, ref } = bm, half = (get) => Float64Array.from({ length: 2 * maxPool + 2 }, (_, k) => get(Math.log(Math.max(k, 1) / 2)));
  const capLog = (cap) => beta[2] * Math.log(Math.max(cap * ref, 1)), caps = Float64Array.from({ length: 1024 }, (_, b) => capLog(b));
  return { sigma, m0: beta[0] + bm.shift, m1: beta[1], gainOdds: powerTable(a[1]), rankOdds: half((l) => Math.exp(-a[2] * l)), rankLog: half((l) => beta[3] * l),
    teamOdds: Float64Array.from(teams, (t) => Math.exp(-(a[0] + (bm.vm.get(t) || 0)))), teamLog: Float64Array.from(teams, (t) => bm.um.get(t) || 0),
    capLog: (cap) => (cap < 1024 && Number.isInteger(cap) ? caps[cap] : capLog(cap)) };
}

/** The most a team with budget b bids when the richest other team has `other` left (auction.js's bidCaps). */
const capOf = (b, other) => Math.min(b, other + 1);

/** A fitted manager's typical bid on a player of this gain and rank, before the cap and who he is count. */
const typicalBid = (bids, g, rank2) => Math.exp(bids.m0 + bids.m1 * g + bids.rankLog[rank2]);

// The two numbers a rival's bid on a player is drawn from, and its exact chances worked out from (claimsOf, topCdf):
/** K and m0 of team t with this cap. */
const teamK = (bids, t, boost) => bids.teamOdds[t] * Math.exp(-boost[0]);
const teamM = (bids, t, cap, boost) => bids.m0 + bids.capLog(cap) + bids.teamLog[t] + boost[1];
/** 1 / P(it bids at all) on a player of gain g and rank2, and its mean log bid if it does. */
const perBid = (bids, K, g, rank2) => 1 + K * bids.rankOdds[rank2] * powAt(bids.gainOdds, g);
const meanLog = (bids, m0, g, rank2) => m0 + bids.m1 * g + bids.rankLog[rank2];

/** Rank the pool by v (auction.js's poolRanks, doubled) and number the ranking: env.rk from r * maxPool. The same ranking of the same pool has one number. */
function rankingOf(env, ai, poolKey, v, nPool) {
  if (env.rkN === env.rkNext.length) {
    for (const k of ["rkNext", "rkPool"]) env[k] = grown(env[k], Int32Array, 2 * env.rkN);
    env.rk = grown(env.rk, Int32Array, 2 * env.rk.length);
  }
  const { rk, maxPool } = env, o = env.rkN * maxPool;
  for (let i = 0; i < nPool; i++) { // 2, and 2 more for each player above him, 1 for each level with him
    const vi = v[i];
    let x = 2;
    for (let j = 0; j < i; j++) {
      const up = v[j] > vi ? 2 : v[j] === vi ? 1 : 0;
      x += up;
      rk[o + j] += 2 - up;
    }
    rk[o + i] = x;
  }
  seek: for (let r = env.rkHead[ai]; r >= 0; r = env.rkNext[r]) {
    if (env.rkPool[r] !== poolKey) continue;
    for (let j = 0; j < nPool; j++) if (rk[r * maxPool + j] !== rk[o + j]) continue seek;
    return r;
  }
  env.rkNext[env.rkN] = env.rkHead[ai];
  env.rkPool[env.rkN] = poolKey;
  return (env.rkHead[ai] = env.rkN++);
}

/**
 * Team t's claims in the ai-th auction if it bids like the fitted model: entry e, claims clAt[e] .. + clCnt[e] in
 * qB (bid), qU (tie-break), qJ (place in the pool), qG (gain). ge: its gains (gainsOf), rank: the ranking (rankingOf). One
 * uniform decides both parts of a bid: under the chance to bid at all it is a bid, and how far under says how high.
 * Kept for the path: the same roster, cap and ranking in the same auction make the same claims on every branch.
 */
function claimsOf(env, ai, t, ge, cap, rank, pool, nPool) {
  const { boost, boostI } = env;
  for (let e = env.gnClaims[ge]; e >= 0; e = env.clNext[e]) if (env.clCap[e] === cap && env.clRank[e] === rank && env.clBoost[e] === boostI) return e;
  if (env.clN === env.clNext.length) for (const k of ["clNext", "clCap", "clRank", "clBoost", "clAt", "clCnt"]) env[k] = grown(env[k], env[k].constructor, 2 * env.clN);
  if (env.qN + nPool > env.qB.length) for (const k of ["qB", "qU", "qG", "qJ"]) env[k] = grown(env[k], env[k].constructor, 2 * env.qB.length + nPool);
  const e = env.clN++, S0 = env.qN;
  env.clNext[e] = env.gnClaims[ge];
  env.gnClaims[ge] = e;
  env.clCap[e] = cap; env.clRank[e] = rank; env.clBoost[e] = boostI; env.clAt[e] = S0;
  const { qB, qU, qJ, qG, gV, rk, n, k0, k1, permC, C, c, bidRow, bids } = env, { sigma } = bids;
  const K = teamK(bids, t, boost), m0 = teamM(bids, t, cap, boost), x0 = (ai * env.T + t) * n, g0 = env.gnAt[ge], r0 = rank * env.maxPool;
  let nq = 0;
  for (let j = 0; j < nPool; j++) {
    const x = x0 + pool[j], r = hash(k0, k1, x), u = (stratum(permC, bidRow[x], c, C) + unit(r)) / C, g = gV[g0 + j];
    const all = perBid(bids, K, g, rk[r0 + j]);
    if (u * all >= 1) continue;
    const b = Math.min(Math.round(expT(meanLog(bids, m0, g, rk[r0 + j]) - sigma * ndtri0(u * all))), cap);
    if (!(b >= 1)) continue;
    const tie = unit(fmix(r ^ TIE));
    let a = S0 + nq++; // best first
    for (; a > S0 && (qB[a - 1] < b || (qB[a - 1] === b && qU[a - 1] < tie)); a--) { qB[a] = qB[a - 1]; qU[a] = qU[a - 1]; qJ[a] = qJ[a - 1]; qG[a] = qG[a - 1]; }
    qB[a] = b; qU[a] = tie; qJ[a] = j; qG[a] = g;
  }
  env.clCnt[e] = nq;
  env.qN += nq;
  return e;
}

/**
 * Bits of the teams that would take player i for free after the ai-th auction if he added every point he's projected
 * for. One uniform per path, auction, team and player says how much he has to add for the team to take him.
 */
function freeTakers(env, ai, i) {
  const x = ai * env.n + i;
  if (env.freeAt[x] === env.path) return env.freeBy[x];
  const { T, n, k0, k1 } = env, most = FREE_K * (1 + env.mostGain[x]) ** -PICKUP[1];
  let by = 0;
  for (let t = 0; t < T; t++) if (unit(hash(k0, k1, FREE + (ai * T + t) * n + i)) * (1 + most) < 1) by |= 1 << t;
  env.freeAt[x] = env.path;
  return (env.freeBy[x] = by);
}

/** Average weekly lineup points player i would add to roster id over the weeks fut. */
function gainFor(env, id, i, fut) {
  const { projF, n } = env, P = env.pos[i];
  let g = 0;
  for (let k = 0; k < fut.length; k++) {
    const d = projF[fut[k] * n + i] - env.weak[recordOf(env, id, fut[k]) * NP + P];
    if (d > 0) g += d;
  }
  return g / fut.length;
}

/**
 * After the paid claims of the ai-th auction: the players of f.pool not in f.taken are free. The teams go in a random
 * order, and each takes the ones it wants, best first, with the chance managers here do (PICKUP); I take any worth
 * MIN_PICKUP to me unless I play like a fitted manager. alive: bits of the teams, mine included. Rosters in rid change.
 * f.gain and f.ge hold what each player adds to the rosters as they were before the auction (mine; rivals with money).
 */
function pickups(env, f, ai, nPool, alive, rid, fittedMe) {
  const { T, n, meT, k0, k1, turn, freeOdds } = env, { pool, taken, free, freeJ } = f, fut = env.futs[ai];
  let me = fittedMe ? 0 : alive & (1 << meT);
  if (me !== 0 && rid[meT] === f.rid[meT]) { // I won nobody: if no free player is worth it now, I'm done
    let want = false;
    for (let j = 0; j < nPool; j++) if (!taken[j] && f.gain[j] >= MIN_PICKUP) want = true;
    if (!want) me = 0;
  }
  if (!fittedMe) alive &= ~(1 << meT);
  let nf = 0, any = 0; // the free players somebody may want
  for (let j = 0; j < nPool; j++) {
    if (taken[j]) continue;
    const i = pool[j], by = (freeTakers(env, ai, i) & alive) | (env.mostGain[ai * n + i] >= MIN_PICKUP ? me : 0);
    if (by === 0) continue;
    freeJ[nf] = j;
    free[nf++] = by;
    any |= by;
  }
  if (any === 0) return;
  const o = ai * T;
  if (env.turnAt[ai] !== env.path) {
    env.turnAt[ai] = env.path;
    for (let t = 0; t < T; t++) {
      const u = (env.turnU[t] = unit(hash(k0, k1, FREE_TURN + o + t)));
      let a = t;
      for (; a > 0 && env.turnU[turn[o + a - 1]] > u; a--) turn[o + a] = turn[o + a - 1];
      turn[o + a] = t;
    }
  }
  for (let a = 0; a < T; a++) {
    const t = turn[o + a], bit = 1 << t;
    if ((any & bit) === 0) continue;
    for (;;) { // the best one he wants, then again with him on the roster
      const known = rid[t] === f.rid[t] && (bit === me || f.bud[t] > 0), at = known && bit !== me ? env.gnAt[f.ge[t]] : 0; // his gains from before the auction still hold
      let best = -1, bg = 0;
      if (bit === me && !known) lookAhead(env, rid[t], fut); // I look at them all
      for (let q = 0; q < nf; q++) {
        if ((free[q] & bit) === 0) continue;
        const j = freeJ[q], i = pool[j], g = known ? (bit === me ? f.gain[j] : env.gV[at + j]) : bit === me ? gainOf(env, i, fut.length) : gainFor(env, rid[t], i, fut);
        if (!(g > bg)) continue;
        if (bit === me) {
          if (g < MIN_PICKUP) continue;
        } else if (unit(hash(k0, k1, FREE + (o + t) * n + i)) * (1 + FREE_K * powAt(freeOdds, g)) >= 1) continue;
        best = q;
        bg = g;
      }
      if (best < 0) break;
      free[best] = 0; // gone
      rid[t] = moveTo(env, rid[t], pool[freeJ[best]], fut[0]);
    }
  }
}

/** A branch of a path as it stands before a week, and scratch for that week and the auction after it. */
class Frame {
  constructor(T, nS, maxPool) {
    const cap = T * maxPool;
    this.nA = 0; // who is alive besides me, in team order (everybody, for a setting that follows every team)
    this.al = new Int32Array(T);
    this.rid = new Int32Array(T); // roster numbers by team, mine too
    this.bud = new Float64Array(T); // their budgets
    this.nm = 0; // the settings on this branch, and my budget under each
    this.mem = new Int32Array(nS);
    this.mb = new Float64Array(nS);
    this.off = new Int32Array(T); // the week: where each team's totals are, and its samples as the lowest
    this.cnt = new Int32Array(T);
    // the auction (market): the pool, my rivals in it, the richest of them and the two largest budgets, everybody alive as bits
    this.ai = 0; this.leg = 0; this.w1 = 0; this.nPool = 0; this.poolKey = 0; this.nR = 0; this.rich = -1; this.top = 0; this.second = 0; this.alive = 0;
    this.pool = new Int32Array(maxPool); this.riv = new Int32Array(T);
    this.ge = new Int32Array(T); this.sum = new Float64Array(maxPool); this.worth = new Float64Array(maxPool); // rivals' gains: gainsOf entries by team, their sum per player, and with mine
    this.gain = new Float64Array(maxPool); this.tie = new Float64Array(maxPool); // my gain per player and my tie-breaks
    this.val = new Float64Array(maxPool); this.valFor = null; this.byVal = new Int32Array(maxPool); this.nVal = 0; // what each is worth to me (valuePool), for which rule, best first
    // the rivals' side of it, given what my budget does to it (rivalSide): ranking, caps, claims best first (bid, tie-break, team, place in the pool, gain), what they clear
    this.r0 = 0; this.nc = 0;
    this.B = new Float64Array(cap); this.Tie = new Float64Array(cap); this.Tm = new Int32Array(cap); this.J = new Int32Array(cap); this.G = new Float64Array(cap); this.capOf = new Float64Array(T);
    this.clearB = new Float64Array(maxPool); this.clearU = new Float64Array(maxPool); this.taken = new Uint8Array(maxPool); this.free = new Int32Array(maxPool); this.freeJ = new Int32Array(maxPool); this.left = new Float64Array(T);
    // ... and its exact chances, as far as asked for: P(top rival bid <= $b) by entry of STEPS, and that I get him for free
    this.cdf = new Float64Array(maxPool * NS); this.cdfN = new Int32Array(maxPool); this.q = new Float64Array(cap); this.m = new Float64Array(cap); this.pFree = new Float64Array(maxPool); this.freeOk = new Uint8Array(maxPool);
    // one setting's bids by player, and its claims best first
    this.bid = new Float64Array(maxPool); this.mc = 0;
    this.mB = new Float64Array(maxPool); this.mU = new Float64Array(maxPool); this.mJ = new Int32Array(maxPool); this.win = new Int32Array(maxPool);
    // the settings by what my budget does to the rivals' bids, and each setting's outcome, price and studs won
    this.xOf = new Int32Array(nS); this.xCap = new Float64Array(nS); this.xIn = new Uint8Array(nS); this.grp = new Int32Array(nS); this.paid = new Float64Array(nS); this.studs = new Int32Array(nS);
    this.gS = new Int32Array(nS + 2); this.gW = new Int32Array((nS + 1) * maxPool); this.gOut = new Int32Array(nS + 1); this.winKey = new Array(nS).fill(""); // the distinct lists of players I win
    // the distinct outcomes: every team's roster and budget, and who is gone from the pool
    this.oRid = new Int32Array(2 * nS * T); this.oBud = new Float64Array(2 * nS * T); this.oTaken = new Uint8Array(2 * nS * maxPool);
  }
}

/** Insert a claim into f's list, best bid first, then the higher tie-break. */
function putClaim(f, b, u, t, j, g) {
  const { B, Tie, Tm, J, G } = f;
  let a = f.nc++;
  for (; a > 0 && (B[a - 1] < b || (B[a - 1] === b && Tie[a - 1] < u)); a--) { B[a] = B[a - 1]; Tie[a] = Tie[a - 1]; Tm[a] = Tm[a - 1]; J[a] = J[a - 1]; G[a] = G[a - 1]; }
  B[a] = b; Tie[a] = u; Tm[a] = t; J[a] = j; G[a] = g;
}

/**
 * Set up the auction after team lowT goes out in week wi (wi = -1: the pending one) in f: who is on offer, my rivals (me
 * too when I bid like a fitted manager), what each player adds to everyone's lineup. mine: I'm in it, bidding my own way.
 */
function market(env, f, wi, lowT, mine) {
  const { T, n, meT, weeks, k0, k1 } = env, { rid, bud, pool, riv, ge, sum, gain, tie } = f, ai = (f.ai = wi + 1);
  f.leg = wi < 0 ? weeks[0] - 1 : weeks[wi];
  f.w1 = ai;
  f.poolKey = wi < 0 ? -1 : rid[lowT];
  const nPool = (f.nPool = poolOf(env, f, wi, lowT));
  let nR = 0, alive = 0, rich = -1, top = 0, second = 0;
  for (let j = 0; j < nPool; j++) sum[j] = 0;
  for (let a = 0; a < f.nA; a++) {
    const t = f.al[a], b = bud[t];
    if (t === lowT) continue;
    alive |= 1 << t;
    if (t === meT && mine) continue;
    riv[nR++] = t;
    if (!(b > 0)) continue;
    if (b > top) { second = top; top = b; rich = t; } else if (b > second) second = b;
    const g0 = env.gnAt[(ge[t] = gainsOf(env, ai, t, rid[t], f.poolKey, pool, nPool))], { gV } = env;
    for (let j = 0; j < nPool; j++) sum[j] += gV[g0 + j];
  }
  f.nR = nR; f.alive = alive; f.rich = rich; f.top = top; f.second = second;
  if (!mine) return;
  const g0 = env.gnAt[gainsOf(env, ai, meT, rid[meT], f.poolKey, pool, nPool)], x0 = (ai * T + meT) * n, { gV } = env;
  for (let j = 0; j < nPool; j++) { gain[j] = gV[g0 + j]; tie[j] = unit(fmix(hash(k0, k1, x0 + pool[j]) ^ TIE)); }
  f.valFor = null;
}

/**
 * The rivals' side of the auction in f, which my budget reaches in two ways: with none left my gains don't count in the
 * ranking (mine), and the richest rival's cap goes by it when I'm the next richest (richCap).
 */
function rivalSide(env, f, richCap, mine) {
  const { nPool, riv, nR, bud, sum, gain, worth, capOf: caps, clearB, clearU, left, B, Tie, Tm, J } = f;
  for (let j = 0; j < nPool; j++) { worth[j] = mine ? sum[j] + gain[j] : sum[j]; clearB[j] = clearU[j] = f.cdfN[j] = f.freeOk[j] = 0; }
  const rank = rankingOf(env, f.ai, f.poolKey, worth, nPool);
  f.r0 = rank * env.maxPool;
  f.nc = 0;
  for (let a = 0; a < nR; a++) {
    const t = riv[a], cap = (caps[t] = t === f.rich ? richCap : bud[t]);
    left[t] = bud[t];
    if (!(bud[t] > 0)) continue;
    const e = claimsOf(env, f.ai, t, f.ge[t], cap, rank, f.pool, nPool), { qB, qU, qJ, qG } = env;
    for (let q = env.clAt[e], z = q + env.clCnt[e]; q < z; q++) putClaim(f, qB[q], qU[q], t, qJ[q], qG[q]);
  }
  for (let q = 0; q < f.nc; q++) { // what clears each player if I win nobody
    const j = J[q], t = Tm[q];
    if (clearB[j] > 0 || left[t] < B[q]) continue;
    clearB[j] = B[q]; clearU[j] = Tie[q];
    left[t] -= B[q];
  }
}

// ---- my bids

/**
 * The cdf of the top rival bid on the j-th player of the auction in f: P(nobody bids more than STEPS[x]) for x <= last, at the
 * offset it returns into f.cdf. Each rival bids or not and how much on his own, so it is a product over them, and each factor
 * comes from the same two numbers claimsOf draws his bid from. Filled as far as anyone has asked (f.cdfN[j] entries).
 */
function topCdf(env, f, j, last) {
  const { cdf, riv, nR, bud, q, m, capOf: caps } = f, { bids, boost } = env, at = j * NS, from = f.cdfN[j];
  if (from > last) return at;
  for (let x = from; x <= last; x++) cdf[at + x] = 1;
  const rk = env.rk[f.r0 + j], per = PHI_STEP / bids.sigma;
  for (let a = 0; a < nR; a++) {
    const t = riv[a], cap = caps[t], k = j * env.T + t;
    if (!(bud[t] > 0)) continue;
    if (from === 0) {
      const g = env.gV[env.gnAt[f.ge[t]] + j];
      q[k] = 1 / perBid(bids, teamK(bids, t, boost), g, rk);
      m[k] = PHI_MID - per * meanLog(bids, teamM(bids, t, cap, boost), g, rk);
    }
    const p = q[k], z = m[k];
    for (let x = from; x <= last && STEPS[x] < cap; x++) cdf[at + x] *= 1 - p + p * phiAt(z + LN[x] * per); // from his cap up it is certain
  }
  f.cdfN[j] = last + 1;
  return at;
}

/** The chance that $b on player j beats every rival, for any b: half of a tie. */
function winAt(env, f, j, b) {
  const { riv, nR, bud, q, m, capOf: caps } = f, per = PHI_STEP / env.bids.sigma, lnU = Math.log(b - 0.5) * per, lnA = Math.log(b + 0.5) * per;
  topCdf(env, f, j, 0); // for f.q and f.m
  let under = 1, upTo = 1;
  for (let a = 0; a < nR; a++) {
    const t = riv[a], cap = caps[t], k = j * env.T + t, p = q[k];
    if (!(bud[t] > 0)) continue;
    if (b - 1 < cap) under *= 1 - p + p * phiAt(m[k] + lnU);
    if (b < cap) upTo *= 1 - p + p * phiAt(m[k] + lnA);
  }
  return 0.5 * (under + upTo);
}

/**
 * The chance I get player j at $0 if I don't bid: nobody pays for him, and in the scramble after (pickups) no rival ahead of
 * me takes him. A rival takes him with chance s; my place in the random order is uniform, so it is the integral over x of
 * the product of (1 - x s), by three-point Gauss-Legendre. 0 if he adds too little for me to pick up.
 */
function freeChance(env, f, j) {
  if (env.faOf === null || !(f.gain[j] >= MIN_PICKUP)) return 0;
  if (f.freeOk[j]) return f.pFree[j];
  const D = Math.sqrt(0.15);
  let p0 = 1, p1 = 1, p2 = 1;
  for (let a = 0; a < f.nR; a++) {
    const t = f.riv[a], g = env.gV[env.gnAt[gainsOf(env, f.ai, t, f.rid[t], f.poolKey, f.pool, f.nPool)] + j];
    if (!(g > 0)) continue;
    const s = 1 / (1 + FREE_K * powAt(env.freeOdds, g));
    p0 *= 1 - (0.5 - D) * s;
    p1 *= 1 - 0.5 * s;
    p2 *= 1 - (0.5 + D) * s;
  }
  f.freeOk[j] = 1;
  const none = f.cdf[topCdf(env, f, j, 0)];
  return (f.pFree[j] = (none * (5 * p0 + 8 * p1 + 5 * p2)) / 18);
}

/**
 * What each player would add to my log win chance from week w1 on, into v: his projected points over the starter he would
 * replace, week by week, at what that many are worth. That starter is the better of today's (a) and the one I would have
 * bought by then (the pilots', in H): E max(0, x - max(a, W)) = H(x) - H(a). Without H, today's alone. Which free agents I
 * could start that week isn't known yet, so it is the average over them.
 */
function playerWorth(env, id, players, nP, w1, { gain, H }, v) {
  const { W, n, projF, pos, faOf, nFA } = env;
  for (let j = 0; j < nP; j++) v[j] = 0;
  for (let w = w1; w < W; w++) {
    const l0 = recordOf(env, id, w), off = w * n;
    for (let k = 0; k < nFA; k++) {
      const l = (faOf === null ? l0 : startFA(env, l0, w, k)) * NP, { weak } = env;
      for (let j = 0; j < nP; j++) {
        const i = players[j], P = pos[i], x = projF[off + i], a = weak[l + P];
        if (x > a) v[j] += worthOf(gain, w, H ? hAt(H, w, P, x) - hAt(H, w, P, a) : x - a) / nFA;
      }
    }
  }
  return v;
}

/** playerWorth for the players on offer in f, into f.val, and those worth something into f.byVal, most first. */
function valuePool(env, f, mo) {
  if (f.valFor === mo) return;
  const { val, byVal, nPool } = f;
  f.valFor = mo;
  playerWorth(env, f.rid[env.meT], f.pool, nPool, f.w1, mo, val);
  let nv = 0;
  for (let j = 0; j < nPool; j++) {
    if (!(val[j] > 1e-4)) continue;
    let a = nv++;
    for (; a > 0 && val[byVal[a - 1]] < val[j]; a--) byVal[a] = byVal[a - 1];
    byVal[a] = j;
  }
  f.nVal = nv;
}

/**
 * My bids by the rule (see rule.js) with bt dollars, into f.bid: on each player worth something, most first, the bid that
 * maximizes the chance to win him times what winning him at that price adds. Not bidding is worth the chance to get him
 * free. Each is planned on the money the ones before him leave on average.
 */
function ruleBids(env, f, mo, bt) {
  const { M, B } = mo, at0 = f.ai * (B + 1), { bid, byVal, val, cdf } = f, cap = capOf(bt, f.top);
  for (let j = 0; j < f.nPool; j++) bid[j] = 0;
  valuePool(env, f, mo);
  let left = bt;
  for (let a = 0; a < f.nVal && left >= 1; a++) {
    const j = byVal[a], cash = Math.min(Math.floor(left), B), most = Math.min(cash, cap), m0 = at0 + cash, v = val[j] - M[m0]; // more than cap can't win more
    let best = 0, score = freeChance(env, f, j) * val[j], odds = 0, last = 0;
    while (last + 1 < LADDER.length && LADDER[last + 1] < most && v + M[m0 - LADDER[last + 1]] > 0) last++; // past that no bid is worth it: M rises with money
    if (last > 0) {
      const at = topCdf(env, f, j, AT[last]);
      for (let l = 1; l <= last; l++) {
        const p = 0.5 * (cdf[at + UNDER[l]] + cdf[at + AT[l]]), x = p * (v + M[m0 - LADDER[l]]);
        if (x > score) { score = x; best = LADDER[l]; odds = p; }
      }
    }
    const adds = v + M[m0 - most];
    if (adds > score) { // (a chance is at most 1)
      const p = winAt(env, f, j, most);
      if (p * adds > score) { best = most; odds = p; }
    }
    bid[j] = best;
    left -= odds * best;
  }
}

/** My claims in the auction in f under setting st with bt dollars, best first, into f.mB / mU / mJ (f.mc of them). Returns whether one tops what clears without me. */
function myClaims(env, f, st, bt, useForce) {
  const { nPool, pool, gain, tie, bid, clearB, clearU, mB, mU, mJ } = f, force = useForce ? st.force : null;
  f.mc = 0;
  if (!(bt > 0)) return false;
  const cap = capOf(bt, f.top); // past it no bid can win more
  if (st.money !== null) ruleBids(env, f, st.money, bt);
  else {
    const { bids, rk } = env, mult = (f.leg < st.switch_week ? st.m_early : st.m_late) * Math.exp(bids.capLog(cap));
    for (let j = 0; j < nPool; j++) bid[j] = gain[j] >= MIN_GAIN ? Math.round(mult * typicalBid(bids, gain[j], rk[f.r0 + j])) : 0;
  }
  let hit = false;
  for (let j = 0; j < nPool; j++) {
    const fb = force === null ? -1 : force[pool[j]], b = fb >= 0 ? Math.min(fb, bt) : Math.min(bid[j], cap), u = tie[j];
    if (!(b >= 1)) continue;
    if (b > clearB[j] || (b === clearB[j] && u > clearU[j])) hit = true;
    let a = f.mc++;
    for (; a > 0 && (mB[a - 1] < b || (mB[a - 1] === b && mU[a - 1] < u)); a--) { mB[a] = mB[a - 1]; mU[a] = mU[a - 1]; mJ[a] = mJ[a - 1]; }
    mB[a] = b; mU[a] = u; mJ[a] = j;
  }
  return hit;
}

// ---- my season: every setting on a path at once

/** Play the branch in frame d from week wi on, at weight wt (the chance I got here). */
function play(env, d, wi, wt, acc) {
  const f = env.frames[d], { M, meT, W, k0, k1 } = env, { al, rid, mem, nm, nA, off, cnt } = f;
  const mo = totals(env, rid[meT], wi, meT);
  for (let a = 0; a < nA; a++) off[a] = totals(env, rid[al[a]], wi, al[a]);
  const lB = linesOf(env, wi, nA, al, off), lA = lB + M, X = env.tot, L = env.lnV;
  if (env.rec !== null) recordWeek(env, wi, wt, rid[meT], mo, lB);
  let live = 0; // the samples I survive
  for (let m = 0; m < M; m++) { const x = X[mo + m]; live += (L[lB + m] <= x) | (L[lA + m] < x); }
  if (live === 0) return;
  wt *= live / M;
  for (let k = 0; k < nm; k++) acc.weeks[mem[k]] += wt;
  if (nA === 1) { // that was the last rival
    for (let k = 0; k < nm; k++) { acc.wins[mem[k]] += wt; acc.weeks[mem[k]] += (W - 1 - wi) * wt; }
    return;
  }
  if (wi === W - 1) return;
  const first = d === 0;
  if (nA <= ALL_NEXT || first) {
    for (let a = 0; a < nA; a++) cnt[a] = 0;
    for (let m = 0; m < M; m++) { const x = X[mo + m]; if (L[lB + m] <= x || L[lA + m] < x) cnt[lowest(X, off, nA, m)]++; }
    if (nA <= ALL_NEXT) {
      for (let a = 0; a < nA; a++) if (cnt[a]) auction(env, d, wi, al[a], wt * cnt[a] / live, false, acc);
      return;
    }
    // the first chop comes before anything the settings could change: who goes is stratified over the job's paths
    let x = (stratum(env.permC, env.firstRow, env.c, env.C) + unit(hash(k0, k1, FIRST))) / env.C * live, a = 0;
    while (x >= cnt[a]) x -= cnt[a++];
    auction(env, d, wi, al[a], wt, false, acc);
    return;
  }
  // a random sample I survive: the first such in a random order, the same order on every branch
  let m = 0;
  for (let j = 0; ; j++) {
    m = hash(k0, k1, PICK + wi * 65536 + j) & (M - 1);
    if (L[lB + m] <= X[mo + m] || L[lA + m] < X[mo + m]) break;
  }
  auction(env, d, wi, al[lowest(X, off, nA, m)], wt, false, acc);
}

/**
 * The auction after rival lowT goes out in week wi (wi = -1: the pending one), and the season from there, once for each
 * distinct outcome among the settings on this branch. Forced bids count when useForce.
 */
function auction(env, d, wi, lowT, wt, useForce, acc) {
  const f = env.frames[d], g2 = env.frames[d + 1], { T, meT, sets, maxPool } = env;
  market(env, f, wi, lowT, true);
  const { rid, bud, mem, mb, nm, nPool, pool, riv, nR, w1, B, Tie, Tm, J, taken, left, gain, mB, mU, mJ, win, xOf, xCap, xIn, grp, paid, studs, gS, gW, gOut, oRid, oBud, oTaken } = f;
  // settings whose budgets do the same to the rivals' bids (rivalSide) see the same bids
  let nX = 0;
  for (let k = 0; k < nm; k++) {
    const bt = mb[k], cap = capOf(f.top, Math.max(f.second, bt)), into = bt > 0 ? 1 : 0;
    let x = 0;
    while (x < nX && (xCap[x] !== cap || xIn[x] !== into)) x++;
    if (x === nX) { xCap[x] = cap; xIn[x] = into; nX++; }
    xOf[k] = x;
  }
  let nO = 0; // outcomes so far
  for (let x = 0; x < nX; x++) {
    rivalSide(env, f, xCap[x], xIn[x] === 1);
    if (env.onAuction !== null) env.onAuction(f); // tests: look at the rivals' claims as drawn
    const { nc } = f;
    let nG = 1; // the distinct lists of players I win here; list 0: nobody
    gS[0] = gS[1] = 0;
    gOut[0] = -1;
    for (let k = 0; k < nm; k++) {
      if (xOf[k] !== x) continue;
      const bt = mb[k], hit = myClaims(env, f, sets[mem[k]], bt, useForce), { mc } = f;
      if (env.rec !== null && bt > 0) recordAuction(env, f, wt);
      let g = 0;
      paid[k] = studs[k] = 0;
      if (hit) { // (otherwise the run goes as it does without me until I win somebody, so none of my claims wins)
        // the run in full, from the highest claim down, until all of mine are settled
        for (let j = 0; j < nPool; j++) taken[j] = 0;
        for (let a = 0; a < nR; a++) left[riv[a]] = bud[riv[a]];
        let mine = bt, nw = 0;
        for (let a = 0, q = 0; a < mc; a++) {
          const b = mB[a], u = mU[a];
          for (; q < nc && (B[q] > b || (B[q] === b && Tie[q] > u)); q++) {
            if (taken[J[q]] || left[Tm[q]] < B[q]) continue;
            taken[J[q]] = 1;
            left[Tm[q]] -= B[q];
          }
          if (taken[mJ[a]] || mine < b) continue;
          taken[mJ[a]] = 1;
          mine -= b;
          win[nw++] = mJ[a];
          if (gain[mJ[a]] >= 8) studs[k]++;
        }
        paid[k] = bt - mine;
        g = 1;
        seek: for (; g < nG; g++) {
          if (gS[g + 1] - gS[g] !== nw) continue;
          for (let a = 0; a < nw; a++) if (gW[gS[g] + a] !== win[a]) continue seek;
          break;
        }
        if (g === nG) {
          for (let a = 0; a < nw; a++) gW[gS[g] + a] = win[a];
          gOut[g] = -1;
          gS[++nG] = gS[g] + nw;
        }
      }
      if (useForce && sets[mem[k]].trace) f.winKey[k] = Array.from(gW.subarray(gS[g], gS[g + 1]), (j) => pool[j]).sort((p, q) => p - q).join("+");
      if (gOut[g] < 0) { // Whom I win settles the rest of the run: the rivals' claims on those players all fail (for money
        // before mine came up, or because they're gone), and the others go as they would without me
        const oT = nO * T, oP = nO * maxPool;
        let me = rid[meT];
        for (let j = 0; j < nPool; j++) oTaken[oP + j] = 0;
        for (let a = 0; a < nR; a++) { const t = riv[a]; oRid[oT + t] = rid[t]; oBud[oT + t] = bud[t]; }
        for (let a = gS[g]; a < gS[g + 1]; a++) { oTaken[oP + gW[a]] = 1; me = moveTo(env, me, pool[gW[a]], w1); }
        oRid[oT + meT] = me;
        for (let q = 0; q < nc; q++) {
          const j = J[q], t = Tm[q];
          if (oTaken[oP + j] || oBud[oT + t] < B[q]) continue;
          oTaken[oP + j] = 1;
          oBud[oT + t] -= B[q];
          oRid[oT + t] = moveTo(env, oRid[oT + t], pool[j], w1);
        }
        let o = 0;
        seek: for (; o < nO; o++) { // it may be one we've had, from slightly different bids
          if (oRid[o * T + meT] !== me) continue;
          for (let a = 0; a < nR; a++) { const t = riv[a]; if (oRid[o * T + t] !== oRid[oT + t] || oBud[o * T + t] !== oBud[oT + t]) continue seek; }
          for (let j = 0; j < nPool; j++) if (oTaken[o * maxPool + j] !== oTaken[oP + j]) continue seek;
          break;
        }
        if (o === nO) nO++;
        gOut[g] = o;
      }
      grp[k] = gOut[g];
    }
  }
  // the season from here, once for each outcome
  for (let o = 0; o < nO; o++) {
    g2.nA = nR;
    for (let a = 0; a < nR; a++) { const t = riv[a]; g2.al[a] = t; g2.rid[t] = oRid[o * T + t]; g2.bud[t] = oBud[o * T + t]; }
    g2.rid[meT] = oRid[o * T + meT];
    if (env.faOf !== null) {
      for (let j = 0; j < nPool; j++) taken[j] = oTaken[o * maxPool + j];
      pickups(env, f, f.ai, nPool, f.alive | (1 << meT), g2.rid, false);
    }
    let nm2 = 0;
    for (let k = 0; k < nm; k++) {
      if (grp[k] !== o) continue;
      const s = mem[k];
      g2.mem[nm2] = s;
      g2.mb[nm2++] = mb[k] - paid[k];
      acc.spent[s] += wt * paid[k];
      acc.studs[s] += wt * studs[k];
      if (useForce && sets[s].trace) { // count the set, and take off the wins so far: play adds this season's
        const x = (acc.sets[s][f.winKey[k]] ??= [0, 0, 0]);
        x[0] += wt; x[1] += wt * paid[k]; x[2] -= acc.wins[s];
      }
    }
    g2.nm = nm2;
    play(env, d + 1, wi + 1, wt, acc);
    if (useForce) for (let k = 0; k < nm; k++) if (grp[k] === o && sets[mem[k]].trace) acc.sets[mem[k]][f.winKey[k]][2] += acc.wins[mem[k]];
  }
}

// ---- everybody's season: a setting that follows every team to the end (track_all), for the power rankings

/**
 * The branch in frame d from week wi on, at weight wt; f.al holds every team alive, mine too. Each team's chance to go out
 * this week counts at once, then one of them goes (or, near the end, each in turn). chopped0: who goes out instead.
 */
function follow(env, d, wi, wt, s, acc, chopped0 = -1) {
  const f = env.frames[d], { M, W, meT, k0, k1 } = env, { al, rid, bud, off, cnt, nA } = f, tr = acc.track[s];
  if (chopped0 >= 0) return clear(env, d, wi, chopped0, wt, s, acc, true);
  for (let a = 0; a < nA; a++) { off[a] = totals(env, rid[al[a]], wi, al[a]); cnt[a] = 0; }
  const X = env.tot, last = nA === 2; // last: whoever survives has won
  for (let m = 0; m < M; m++) cnt[lowest(X, off, nA, m)]++;
  for (let a = 0; a < nA; a++) {
    const t = al[a], out = wt * cnt[a] / M, stays = wt - out;
    tr.weeks_by[t] += wi * out + (last ? W * stays : 0);
    tr.burned[wi + 1] += out * bud[t];
    if (last) tr.win_by[t] += stays;
    if (t !== meT) continue;
    acc.weeks[s] += wi * out + (last || wi === W - 1 ? W * stays : 0);
    if (last) acc.wins[s] += stays;
  }
  if (last || wi === W - 1) return;
  if (nA <= ALL_NEXT + 1) {
    for (let a = 0; a < nA; a++) if (cnt[a]) clear(env, d, wi, al[a], wt * cnt[a] / M, s, acc, false);
    return;
  }
  let a = 0;
  if (d === 0) { // the first chop is stratified over the job's paths, as in play
    let x = (stratum(env.permC, env.firstRow, env.c, env.C) + unit(hash(k0, k1, FIRST))) / env.C * M;
    while (x >= cnt[a]) x -= cnt[a++];
  } else a = lowest(X, off, nA, hash(k0, k1, PICK + wi * 65536) & (M - 1));
  clear(env, d, wi, al[a], wt, s, acc, false);
}

/** The auction after team lowT goes out in week wi (wi = -1: the pending one) when every team is followed, and the season from there. */
function clear(env, d, wi, lowT, wt, s, acc, useForce) {
  const f = env.frames[d], g2 = env.frames[d + 1], { meT } = env, tr = acc.track[s], st = env.sets[s];
  let mine = false; // am I still in, bidding under the setting?
  if (!st.fitted && lowT !== meT) for (let a = 0; a < f.nA; a++) if (f.al[a] === meT) mine = true;
  market(env, f, wi, lowT, mine);
  const { ai, nPool, pool, bud, rid, w1, B, Tm, J, G, taken, alive } = f, bt = mine ? bud[meT] : 0;
  rivalSide(env, f, capOf(f.top, Math.max(f.second, bt)), bt > 0);
  if (bt > 0) {
    myClaims(env, f, st, bt, useForce);
    for (let a = 0; a < f.mc; a++) putClaim(f, f.mB[a], f.mU[a], meT, f.mJ[a], f.gain[f.mJ[a]]);
  }
  let nA2 = 0, total = 0, top = 0;
  for (let a = 0; a < f.nA; a++) {
    const t = f.al[a];
    if (t === lowT) continue;
    g2.al[nA2++] = t;
    g2.rid[t] = rid[t];
    g2.bud[t] = bud[t];
  }
  g2.nA = nA2;
  for (let j = 0; j < nPool; j++) taken[j] = 0;
  for (let q = 0; q < f.nc; q++) {
    const j = J[q], t = Tm[q], b = B[q];
    if (taken[j] || g2.bud[t] < b) continue;
    taken[j] = 1;
    g2.bud[t] -= b;
    g2.rid[t] = moveTo(env, g2.rid[t], pool[j], w1);
    total += b;
    top = Math.max(top, b);
    if (t === meT) { acc.spent[s] += wt * b; acc.studs[s] += G[q] >= 8 ? wt : 0; }
  }
  if (env.faOf !== null) pickups(env, f, ai, nPool, alive, g2.rid, st.fitted);
  tr.league_spend[ai] += wt * total;
  tr.top_price[ai] += wt * top;
  follow(env, d + 1, wi + 1, wt, s, acc);
}

// ---- jobs

function frames(env, nS) {
  if (!env.frames || env.frames[0].mem.length < nS) env.frames = Array.from({ length: env.W + 2 }, () => new Frame(env.T, nS, env.maxPool));
}

/** C paths of every setting: see the interface at the top. */
export function pathsChunk(env, job) {
  const { W, T, meT, n, ix, pendingPool } = env, { ci, C, seed, settings } = job, nS = settings.length;
  frames(env, nS);
  startJob(env, job);
  env.onAuction = job.onAuction ?? null;
  let teamIds = forgetRosters(env);
  const own = settings.map((st) => (st.roster ? Int32Array.from(st.roster, (p) => ix.get(p)) : null)); // my roster to start from, if not the league's
  env.ownFA = env.faOf !== null && own.some((r) => r !== null && env.faOf.some((fa) => fa.some((i) => r.includes(i)))); // is a free agent on somebody's roster?
  env.sets = settings.map((st) => {
    let force = null; // by player index, -1 = not forced
    if (st.force) {
      force = new Float64Array(n).fill(-1);
      for (const [p, b] of Object.entries(st.force)) if (ix.has(p)) force[ix.get(p)] = b;
    }
    return { m_early: st.m_early, m_late: st.m_late, switch_week: st.switch_week, money: st.money ?? null, force, fitted: !!st.fitted_me, trace: !!st.trace };
  });
  // settings that start on one branch: the same rivals' bidding, first chop and roster of mine. A followed setting is on its own.
  const roots = new Map(), boosts = [];
  settings.forEach((st, s) => {
    const boost = st.rival_boost || [0, 0], key = `${boost}|${st.chopped0 ?? ""}|${st.roster ?? ""}|${st.track_all ? s : ""}`;
    if (!roots.has(key)) {
      let boostI = boosts.indexOf(`${boost}`);
      if (boostI < 0) boostI = boosts.push(`${boost}`) - 1;
      roots.set(key, { boost, boostI, chopped0: st.chopped0 != null ? env.teams.indexOf(st.chopped0) : -1, track: !!st.track_all, own: own[s], list: [] });
    }
    roots.get(key).list.push(s);
  });
  const zeros = (k) => new Array(k).fill(0), acc = { wins: zeros(nS), weeks: zeros(nS), spent: zeros(nS), studs: zeros(nS), sets: settings.map(() => ({})),
    track: settings.map((st) => (st.track_all ? { win_by: zeros(T), weeks_by: zeros(T), league_spend: zeros(W + 1), top_price: zeros(W + 1), burned: zeros(W + 1) } : null)) };
  const f = env.frames[0];
  for (let c = 0; c < C; c++) {
    if (env.nR > MAX_ROSTERS) teamIds = forgetRosters(env); // between paths only: nothing holds an old roster number now
    startPath(env, seed, ci, c);
    for (const r of roots.values()) {
      env.boost = r.boost;
      env.boostI = r.boostI;
      f.nA = 0;
      for (let t = 0; t < T; t++) {
        f.rid[t] = teamIds[t];
        f.bud[t] = env.budget0[t];
        if (t !== meT || r.track) f.al[f.nA++] = t;
      }
      if (r.own !== null) f.rid[meT] = intern(env, r.own, r.own.length, -1, -1, -1);
      if (r.track) {
        const s = r.list[0];
        f.bud[meT] = settings[s].budget;
        if (pendingPool) clear(env, 0, -1, -1, 1, s, acc, true);
        else follow(env, 0, 0, 1, s, acc, r.chopped0);
        continue;
      }
      f.nm = r.list.length;
      for (let k = 0; k < f.nm; k++) { f.mem[k] = r.list[k]; f.mb[k] = settings[r.list[k]].budget; }
      if (pendingPool) auction(env, 0, -1, -1, 1, true, acc);
      else if (r.chopped0 >= 0) { // this week is decided: I'm through it, and he's out
        for (const s of r.list) acc.weeks[s] += 1;
        auction(env, 0, 0, r.chopped0, 1, true, acc);
      } else play(env, 0, 0, 1, acc);
    }
  }
  return settings.map((_, s) => ({ wins: acc.wins[s], weeks: acc.weeks[s], spent: acc.spent[s], studs: acc.studs[s], n: C, ...(settings[s].trace ? { sets: acc.sets[s] } : null), ...acc.track[s] }));
}

const MIN_JOBS = 8; // jobs it takes to measure a standard error from their spread

/** Standard error of the mean of the jobs' own means xs, or null from too few jobs. */
export function spreadSE(xs) {
  const J = xs.length, m = xs.reduce((a, x) => a + x, 0) / J;
  return J < MIN_JOBS ? null : Math.sqrt(xs.reduce((a, x) => a + (x - m) ** 2, 0) / (J - 1) / J);
}

/**
 * Per-setting summary rows from every job's accumulators (parts[job][setting]). Paths of one job share draws, so
 * standard errors come from the spread between jobs; from too few jobs (a quick run) they are plain sims', which is more.
 */
export function summarize(settings, parts) {
  return settings.map(({ money, ...st }, i) => {
    const rows = parts.map((p) => p[i]), n = rows.reduce((a, r) => a + r.n, 0), mean = (get) => rows.reduce((a, r) => a + get(r), 0) / n;
    const p = mean((r) => r.wins), row = { ...st, p_win: p, se: spreadSE(rows.map((r) => r.wins / r.n)) ?? Math.sqrt((p * (1 - p)) / n), e_weeks: mean((r) => r.weeks),
      avg_spent: mean((r) => r.spent), n };
    if (st.track_all) for (const k of ["win_by", "weeks_by", "league_spend", "top_price", "burned"]) row[k] = rows[0][k].map((_, j) => mean((r) => r[k][j]));
    return row;
  });
}

// ---- pilots (rule.js), and what the rule does in the next auction

const CLOSE = 40; // margins beyond this many points are all alike

/**
 * What a pilot keeps of a week on a branch: my samples' margins over the lowest rival, and the weakest starters a player
 * could replace, at the branch's weight. Margins go on a grid of whole points, each split between the two around it in
 * proportion, which leaves the mean of any kernel that is straight between whole points as it was; below 0 stays below 0.
 */
function recordWeek(env, w, wt, id, mo, lB) {
  const { rec, M, tot: X, lnV: L } = env, l0 = recordOf(env, id, w), l = env.faOf === null ? l0 : startFA(env, l0, w, (env.meT + env.fa[w]) % FA_DEPTH), o = w * 2 * (CLOSE + 1);
  for (let m = 0; m < M; m++) {
    const x = X[mo + m] - Math.min(L[lB + m], L[lB + M + m]), y = Math.min(Math.abs(x), CLOSE), k = Math.min(y | 0, CLOSE - 1), side = o + (x < 0 ? 0 : CLOSE + 1);
    rec.grid[side + k] += (wt / M) * (1 - (y - k));
    rec.grid[side + k + 1] += (wt / M) * (y - k);
  }
  for (let P = 0; P < POS.length; P++) rec.weak[w].push(env.weak[l * NP + P]);
  rec.weak[w].push(wt);
}

/** What a pilot keeps of an auction, as rule.js's planMoney takes it. */
function recordAuction(env, f, wt) {
  const { rec } = env, items = [];
  if (env.c >= rec.keep) return;
  valuePool(env, f, rec);
  let sure = 1, nl = 1; // the price no rival can match, and the steps of LADDER below it
  for (let a = 0; a < f.nR; a++) sure = Math.max(sure, f.capOf[f.riv[a]] + 1);
  while (nl < LADDER.length && LADDER[nl] < sure) nl++;
  for (let a = 0; a < f.nVal; a++) {
    const j = f.byVal[a], at = topCdf(env, f, j, AT[nl - 1]);
    items.push({ v: f.val[j], free: freeChance(env, f, j), sure, win: Float32Array.from({ length: nl }, (_, l) => (l ? 0.5 * (f.cdf[at + UNDER[l]] + f.cdf[at + AT[l]]) : f.cdf[at])) });
  }
  rec.auctions.push({ ai: f.ai, w: wt, items });
}

/** C seasons under one setting, with what the rule is made from: see the interface at the top. */
export function pilotChunk(env, { ci, C, seed, setting, gain, H = null, keep = C }) {
  const { W } = env, G = CLOSE + 1;
  env.rec = { gain, H, keep, auctions: [], grid: new Float64Array(W * 2 * G), weak: Array.from({ length: W }, () => []) };
  try {
    pathsChunk(env, { ci, C, seed, settings: [setting] });
    const { auctions, grid, weak } = env.rec;
    const margins = Array.from({ length: W }, (_, w) => Array.from(grid.subarray(w * 2 * G, (w + 1) * 2 * G), (x, k) => (x ? [k < G ? -k || -1e-9 : k - G, x] : [])).flat());
    return { auctions, margins, weak };
  } finally {
    env.rec = null;
  }
}

/** The rule in the next auction: the one on waivers, or the one if team `chopped0` goes out this week. */
export function nextAuction(env, st, chopped0 = null) {
  const { T, W, meT, teams, pendingPool } = env, wi = chopped0 === null ? -1 : 0;
  if (wi < 0 ? !pendingPool : W < 2) return [];
  frames(env, 1);
  startJob(env, { ci: 0, C: 1, seed: 0 });
  startPath(env, 0, 0, 0);
  const f = env.frames[0], ids = forgetRosters(env), bt = st.budget;
  env.boost = st.rival_boost || [0, 0];
  env.boostI = 0;
  f.nA = 0;
  for (let t = 0; t < T; t++) {
    f.rid[t] = ids[t];
    f.bud[t] = env.budget0[t];
    if (t !== meT) f.al[f.nA++] = t;
  }
  market(env, f, wi, wi < 0 ? -1 : teams.indexOf(chopped0), true);
  rivalSide(env, f, capOf(f.top, Math.max(f.second, bt)), bt > 0);
  ruleBids(env, f, st.money, bt);
  return Array.from(f.pool.subarray(0, f.nPool), (i, j) => {
    const at = topCdf(env, f, j, NS - 1);
    return { i, v: f.val[j], bid: f.bid[j], free: freeChance(env, f, j), win: LADDER.map((_, l) => (l ? 0.5 * (f.cdf[at + UNDER[l]] + f.cdf[at + AT[l]]) : f.cdf[at])) };
  });
}

/** What each player would add to my log win chance from week w1 on if he joined my roster now, nobody dropped. */
export const faWorth = (env, st, players, w1 = 0) => playerWorth(env, forgetRosters(env)[env.meT], players, players.length, w1, st.money, new Float64Array(players.length));

/** The n players (indices) of a roster to drop before week w1, in order: each time the one its lineups miss least. */
export function dropOrder(env, roster, n, w1 = 0) {
  forgetRosters(env);
  let id = intern(env, roster, roster.length, -1, -1, -1);
  const out = [];
  while (out.length < n) {
    const i = dropFrom(env, id, w1, -1);
    if (i < 0) break;
    out.push(i);
    id = without(env, id, i);
  }
  return out;
}
