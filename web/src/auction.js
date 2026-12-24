// Port of guillotine/auction.py: the rival FAAB bid model, fit from every bid this league has placed on chopped players.
//
//   gain_ji             = lineup points a week j gains by adding player i, over the next 4 weeks
//   rank_i              = where i stands in the chopped roster by gain, averaged over the managers with FAAB left
//   cap_j               = the most j would ever bid: j's budget, or $1 more than the richest other team has left
//   P(bid > 0)          = logistic(a0 + a1 * log(1 + gain) + a2 * log(rank) + v_j)
//   log(bid) | bid > 0  = b0 + b1 * gain + b2 * log(cap_j) + b3 * log(rank) + u_j + e,  e ~ N(0, s^2),  cut off at cap_j
// v_j and u_j are manager effects shrunk toward 0 by N(0, SD_OFTEN^2) and N(0, SD_HARD^2) priors; both sds are
// maximum likelihood estimates over two seasons.
// Why these terms: managers go after the best names on the roster first, so the same lineup gain draws fewer and lower
// bids further down the list. Everyone's remaining FAAB is public, and none of the 427 bids in two seasons of a 17-team
// $200 league went over cap_j, while the richest team often bid exactly that. There is no week trend: prices fall late
// in a season because budgets do, which cap_j carries.
// PRIOR is this model fit on those two seasons. It starts every league off, in units of its starting FAAB (a $1000
// league bids 5x the dollars), and counts as PRIOR.bids bids next to the league's own.
import { bestLineup, eligible, POS } from "./league.js";
import { ndtr, pyRound, solveSPD, variance } from "./stats.js";

export const HORIZON = 4;
export const MIN_BIDS = 20; // under this many bids the sheet says the numbers are mostly the prior's
const SD_OFTEN = 1.0, SD_HARD = 0.37;
// infoA, infoB: the information (X'WX, X'X) in `bids` of the prior's bids and the chances that came with them
export const PRIOR = {
  a: [-1.944, 0.853, -0.887], beta: [0.6127, 0.05411, 0.5028, -0.575], sigma: 0.9845, budget: 200, bids: 50,
  infoA: [[33.04, 45.69, 41.26], [45.69, 83.16, 41.86], [41.26, 41.86, 73.22]],
  infoB: [[50.0, 254.3, 226.1, 50.66], [254.3, 2044.0, 1183.0, 153.1],
    [226.1, 1183.0, 1073.0, 228.7], [50.66, 153.1, 228.7, 81.12]],
};

// $0 pickups: P(a given team takes a given player nobody paid for before the next chop) = logistic(c0 + c1 * log(1 + gain)),
// for gain > 0. Fit on two seasons of a 17-team league (2025 and 2026: 1,114 team-player pairs, 73 taken).
export const PICKUP = [-3.266, 0.705];

/** The most each team would bid, given every alive team's FAAB (a Map): its own, or $1 more than the richest other team has. */
export function bidCaps(budgets) {
  let top = 0, second = 0; // the two largest budgets
  for (const b of budgets.values()) {
    if (b > top) [top, second] = [b, top];
    else if (b > second) second = b;
  }
  return new Map([...budgets].map(([r, b]) => [r, Math.min(b, (b === top ? second : top) + 1)]));
}

/** Ranks of v[0..n) from the highest value (1) down, into out; equal values share the average of their ranks. */
export function poolRanks(v, n = v.length, out = new Float64Array(n)) {
  for (let i = 0; i < n; i++) {
    let above = 0, same = 0;
    for (let j = 0; j < n; j++) {
      if (v[j] > v[i]) above++;
      else if (v[j] === v[i]) same++;
    }
    out[i] = above + (same + 1) / 2;
  }
  return out;
}

/** The fitted parameters and the draws that use them; plain data, so it can go to a worker. */
export class Bids {
  constructor(p) {
    Object.assign(this, p);
    this.vm = new Map(Object.entries(p.v).map(([k, x]) => [+k, x]));
    this.um = new Map(Object.entries(p.u).map(([k, x]) => [+k, x]));
  }

  params() {
    const { a, beta, sigma, v, u, ref, shift } = this;
    return { a, beta, sigma, v, u, ref, shift };
  }

  /** The parts of p_bid and mu that don't depend on the player, for one manager and the most he would bid. */
  terms(rid, cap) {
    return { a0: this.a[0], a1: this.a[1], a2: this.a[2], v: this.vm.get(rid) || 0, b0: this.beta[0] + this.shift, b1: this.beta[1],
      b2: this.beta[2] * Math.log(Math.max(cap * this.ref, 1)), b3: this.beta[3], u: this.um.get(rid) || 0 };
  }

  // Same sums in the same order whether called through p_bid/mu or with precomputed terms, so results are identical.
  // lr is the log of the player's rank in the pool.
  static q(c, g, lr) {
    return 1 / (1 + Math.exp(-(c.a0 + c.a1 * Math.log1p(g) + c.a2 * lr + c.v)));
  }

  static m(c, g, lr) {
    return c.b0 + c.b1 * g + c.b2 + c.b3 * lr + c.u;
  }

  p_bid(rid, g, rank) {
    return Bids.q(this.terms(rid, 1), g, Math.log(rank));
  }

  mu(rid, g, cap, rank) {
    return Bids.m(this.terms(rid, cap), g, Math.log(rank));
  }

  median_bid(rid, g, cap, rank) {
    return Math.min(Math.exp(this.mu(rid, g, cap, rank)), cap);
  }
}

export class BidModel extends Bids {
  constructor(lg) {
    const rows = bidHistory(lg);
    super(fitBids(rows, PRIOR.budget / lg.budget));
    this.lg = lg;
    this.rows = rows;
  }

  summary() {
    const r3 = (x) => pyRound(x, 3);
    return {
      participation: Object.fromEntries(["a0", "a_log1p_gain", "a_log_rank"].map((k, i) => [k, r3(this.a[i])])),
      size: { ...Object.fromEntries(["b0", "b_gain", "b_log_cap", "b_log_rank"].map((k, i) => [k, r3(this.beta[i])])),
        sigma: r3(this.sigma), r2: this.prior ? NaN : r3(this.r2) },
      n_rows: this.rows.length, n_bids: this.rows.filter((r) => (r.bid || 0) > 0).length, prior: this.prior,
    };
  }
}

function counts(rows) {
  const n_bids = {}, n_offered = {};
  for (const r of rows) {
    n_offered[r.rid] = (n_offered[r.rid] || 0) + 1;
    n_bids[r.rid] = (n_bids[r.rid] || 0) + ((r.bid || 0) > 0 ? 1 : 0);
  }
  return { n_bids, n_offered };
}

/** Fit on this league's bid opportunities, starting from PRIOR; ref turns the league's dollars into the prior's. */
function fitBids(rows, ref) {
  const rids = [...new Set(rows.map((r) => r.rid))].sort((a, b) => a - b);
  const ri = new Map(rids.map((r, k) => [r, k]));
  const A0 = PRIOR.a, IA = PRIOR.infoA, K = A0.length, p = K + rids.length, tight = SD_OFTEN ** -2;
  const XA = rows.map((r) => [1, Math.log1p(r.gain), Math.log(r.rank)]);
  const y = rows.map((r) => ((r.bid || 0) > 0 ? 1 : 0)), R = rows.map((r) => K + ri.get(r.rid));

  // how often: logistic regression with Gaussian priors (convex), by Newton's method with step halving
  const etaOf = (th, i) => th[0] + th[1] * XA[i][1] + th[2] * XA[i][2] + th[R[i]];
  const nll = (th) => {
    let s = 0;
    for (let i = 0; i < rows.length; i++) {
      const eta = etaOf(th, i);
      s += (eta > 0 ? eta + Math.log1p(Math.exp(-eta)) : Math.log1p(Math.exp(eta))) - y[i] * eta;
    }
    for (let a = 0; a < K; a++) for (let b = 0; b < K; b++) s += 0.5 * (th[a] - A0[a]) * IA[a][b] * (th[b] - A0[b]);
    for (let k = K; k < p; k++) s += 0.5 * tight * th[k] * th[k];
    return s;
  };
  let th = new Float64Array(p);
  th.set(A0);
  let f = nll(th);
  for (let it = 0; it < 100; it++) {
    const g = new Float64Array(p), H = Array.from({ length: p }, () => new Float64Array(p));
    for (let i = 0; i < rows.length; i++) {
      const mu = 1 / (1 + Math.exp(-etaOf(th, i))), w = mu * (1 - mu), d = mu - y[i], x = XA[i], j = R[i];
      for (let a = 0; a < K; a++) {
        g[a] += d * x[a];
        for (let b = 0; b < K; b++) H[a][b] += w * x[a] * x[b];
        H[a][j] += w * x[a];
        H[j][a] += w * x[a];
      }
      g[j] += d;
      H[j][j] += w;
    }
    for (let a = 0; a < K; a++)
      for (let b = 0; b < K; b++) {
        g[a] += IA[a][b] * (th[b] - A0[b]);
        H[a][b] += IA[a][b];
      }
    for (let k = K; k < p; k++) {
      g[k] += tight * th[k];
      H[k][k] += tight;
    }
    const step = solveSPD(H, g);
    let t = 1, next, fn;
    do {
      next = th.map((v, k) => v - t * step[k]);
      fn = nll(next);
      t /= 2;
    } while (fn > f && t > 1e-10);
    const done = f - fn < 1e-12 * (1 + Math.abs(f));
    th = next;
    f = fn;
    if (done) break;
  }
  const v = Object.fromEntries(rids.map((r) => [r, th[K + ri.get(r)]]));

  // how much: least squares with the prior as extra data, then each manager's mean residual, shrunk
  const pos = rows.filter((r) => (r.bid || 0) > 0), IB = PRIOR.infoB;
  const X = pos.map((r) => [1, r.gain, Math.log(Math.max(r.cap * ref, 1)), Math.log(r.rank)]);
  const Y = pos.map((r) => Math.log(Math.min(r.bid, r.cap) * ref));
  const N = IB.map((row) => Float64Array.from(row)), c = Float64Array.from(IB, (row) => row.reduce((s, x, k) => s + x * PRIOR.beta[k], 0));
  X.forEach((x, i) => x.forEach((xa, a) => {
    c[a] += xa * Y[i];
    x.forEach((xb, b) => { N[a][b] += xa * xb; });
  }));
  const beta = [...solveSPD(N, c)];
  const res = Y.map((yy, i) => yy - X[i].reduce((s, x, k) => s + x * beta[k], 0));
  const rss = res.reduce((s, e) => s + e * e, 0);
  const s2 = (rss + PRIOR.bids * PRIOR.sigma ** 2) / (pos.length + PRIOR.bids);
  const by = new Map();
  pos.forEach((r, i) => {
    const e = by.get(r.rid) || [0, 0];
    e[0] += res[i];
    e[1] += 1;
    by.set(r.rid, e);
  });
  const u = Object.fromEntries([...by].map(([rid, [s, n]]) => [rid, s / (n + s2 / SD_HARD ** 2)]));
  return { prior: pos.length < MIN_BIDS, ref, shift: -Math.log(ref), a: [...th.slice(0, K)], beta, sigma: Math.sqrt(s2), v, u,
    r2: 1 - rss / pos.length / variance(Y), ...counts(rows) };
}

/** Weakest starter a player of each position would displace. */
function minelig(lg, roster, w) {
  const lu = bestLineup(lg.slots, roster.map((p) => [lg.projPts(p, w), p, lg.pos(p)]));
  const out = {};
  for (const P of POS) {
    const v = lu.filter(([s]) => eligible(s, P)).map(([, p]) => (p ? lg.projPts(p, w) : 0));
    out[P] = v.length ? Math.min(...v) : Infinity;
  }
  return out;
}

/** Avg weekly lineup gain from adding pid to roster over weeks w0..w1. cache: a Map, reused per roster object. */
export function gain(lg, roster, pid, w0, w1, cache = null) {
  const last = Math.min(w1, lg.final_week);
  if (last < w0) return 0;
  let tot = 0;
  for (let w = w0; w <= last; w++) {
    let me;
    if (cache) {
      let byW = cache.get(roster);
      if (!byW) cache.set(roster, (byW = new Map()));
      me = byW.get(w);
      if (!me) byW.set(w, (me = minelig(lg, roster, w)));
    } else me = minelig(lg, roster, w);
    tot += Math.max(0, lg.projPts(pid, w) - me[lg.pos(pid)]);
  }
  return tot / (last - w0 + 1);
}

/**
 * Every roster still in as it stood just before time `at`: today's rosters with each later completed transaction undone, newest
 * first. A finished week's matchups can't be used for this: Sleeper lets some of the waiver run that follows the chop
 * into them, so they hold players the auction was still about to sell.
 */
export function rostersAt(lg, at) {
  const ros = new Map([...lg.rosters].map(([r, x]) => [r, new Set(x.players || [])]));
  const done = Object.values(lg.tx).flat().filter((t) => t.status === "complete" && t.status_updated >= at);
  // same time stamp: one waiver run, processed from the highest bid down
  done.sort((a, b) => b.status_updated - a.status_updated || ((b.settings || {}).seq ?? 0) - ((a.settings || {}).seq ?? 0));
  for (const t of done) {
    if (t.type !== "chopped") for (const [p, r] of Object.entries(t.adds || {})) ros.get(r)?.delete(p);
    for (const [p, r] of Object.entries(t.drops || {})) ros.get(r)?.add(p);
  }
  for (const t of Object.values(lg.tx).flat()) if (t.type === "chopped" && t.status_updated < at) ros.delete(t.roster_ids[0]);
  return new Map([...ros].map(([r, s]) => [r, [...s]]));
}

function budgetsAt(lg, log, time) {
  const left = new Map([...lg.rosters.keys()].map((rid) => [rid, lg.budget])), add = (rid, x) => left.set(rid, left.get(rid) + x);
  for (const t of log) {
    if (t.status_updated >= time) break;
    if (t.type === "waiver") add(t.roster_ids[0], -t.settings.waiver_bid);
    else if (t.type === "trade")
      for (const wb of t.waiver_budget || []) {
        add(wb.sender, -wb.amount);
        add(wb.receiver, wb.amount);
      }
  }
  return left;
}

/** One row per chopped roster's auction, manager with FAAB left and player on offer, as things stood just before it. */
export function bidHistory(lg) {
  const weeks = Object.keys(lg.tx).map(Number).sort((a, b) => a - b), every = weeks.flatMap((w) => lg.tx[w]);
  const log = every.filter((t) => t.status === "complete").sort((a, b) => a.status_updated - b.status_updated);
  const chops = weeks.flatMap((w) => lg.tx[w].filter((t) => t.type === "chopped").map((t) => [w, t]));
  const runs = new Map();
  for (const t of every)
    if (t.type === "waiver") {
      if (!runs.has(t.status_updated)) runs.set(t.status_updated, []);
      runs.get(t.status_updated).push(t);
    }
  const times = [...runs.keys()].sort((a, b) => a - b), rows = [], dead = new Set();
  chops.forEach(([leg, chop], k) => {
    const out = chop.roster_ids[0], start = chop.status_updated, end = k + 1 < chops.length ? chops[k + 1][1].status_updated : Infinity;
    dead.add(out);
    const pool = (chop.drops ? Object.keys(chop.drops) : rostersAt(lg, start).get(out)).filter((p) => POS.includes(lg.pos(p)));
    // the run that sold his roster: the first one after the chop with a claim on one of his players
    const run = times.find((r) => r > start && r < end && runs.get(r).some((t) => Object.keys(t.adds || {}).some((p) => pool.includes(p))));
    if (run === undefined) return;
    const bids = new Map();
    for (const t of runs.get(run))
      for (const p of Object.keys(t.adds || {})) {
        const key = `${t.roster_ids[0]}|${p}`;
        bids.set(key, Math.max(bids.get(key) || 0, t.settings.waiver_bid));
      }
    const ros = rostersAt(lg, run), left = budgetsAt(lg, log, run);
    const budgets = new Map([...ros].filter(([rid, r]) => r.length && !dead.has(rid)).map(([rid]) => [rid, left.get(rid)]).sort((a, b) => a[0] - b[0]));
    const caps = bidCaps(budgets), cache = new Map(), gains = new Map(), sum = new Float64Array(pool.length);
    for (const [rid, budget] of budgets) {
      if (budget <= 0) continue;
      const roster = [...ros.get(rid)].sort(), g = pool.map((p) => gain(lg, roster, p, leg + 1, leg + HORIZON, cache));
      gains.set(rid, g);
      g.forEach((x, j) => { sum[j] += x; });
    }
    const rank = poolRanks(sum);
    for (const [rid, g] of gains)
      pool.forEach((pid, j) => rows.push({ leg, run, rid, pid, budget: budgets.get(rid), cap: caps.get(rid), gain: g[j], rank: rank[j],
        bid: bids.get(`${rid}|${pid}`) ?? null }));
  });
  return rows;
}

/**
 * League FAAB by completed week: spent on claims, burned (chopped team's unspent budget), left with alive teams.
 * linear_left is the pace where every team spends its budget evenly over the season's total_rosters - 2 auctions.
 */
export function faabHistory(lg) {
  const N = lg.league.total_rosters, B = lg.budget, nAuctions = N - 2;
  const spent = new Map(), dead = new Set(), rows = [];
  const addS = (r, x) => spent.set(r, (spent.get(r) || 0) + x);
  for (let leg = 1; leg <= lg.leg; leg++) {
    const tx = [...lg.tx[leg]].sort((a, b) => a.status_updated - b.status_updated);
    if (!tx.some((t) => t.type === "chopped")) continue; // week still in progress
    let legSpend = 0, burned = 0, top = 0;
    const buyers = new Set();
    for (const t of tx) {
      const r = t.roster_ids && t.roster_ids.length ? t.roster_ids[0] : null;
      if (t.type === "waiver" && t.status === "complete") {
        const b = t.settings.waiver_bid;
        addS(r, b);
        legSpend += b;
        top = Math.max(top, b);
        if (b > 0) buyers.add(r);
      } else if (t.type === "trade" && t.status === "complete") {
        for (const wb of t.waiver_budget || []) {
          addS(wb.sender, wb.amount);
          addS(wb.receiver, -wb.amount);
        }
      } else if (t.type === "chopped") {
        burned += B - (spent.get(r) || 0);
        dead.add(r);
      }
    }
    const k = dead.size;
    let left = 0;
    for (const r of lg.rosters.keys()) if (!dead.has(r)) left += B - (spent.get(r) || 0);
    rows.push({ leg, spent: legSpend, burned, top_price: top, buyers: buyers.size, alive: N - k, left,
      linear_left: pyRound((N - k) * B * Math.max(0, 1 - k / nAuctions), 1) });
  }
  return rows;
}

/**
 * The highest rival bid's distribution, exactly: cdf[b] = P(top bid <= $b) for b = 0 .. the largest cap (0 = nobody
 * bids), on the player ranked `rank` in the pool. caps: Map rid -> the most he would bid (bidCaps), gains: Map rid ->
 * gain. Each rival bids with probability p_bid, a lognormal amount rounded to whole dollars and cut off at his cap,
 * independently of the others, so the chance that none of them tops $b is a product over rivals. (auction.py draws
 * 200,000 of these instead.)
 */
export function topRivalCdf(bm, caps, gains, rank) {
  let hi = 0;
  for (const cap of caps.values()) hi = Math.max(hi, cap);
  const cdf = new Float64Array(Math.max(0, Math.trunc(hi)) + 1).fill(1);
  for (const [rid, cap] of caps) {
    if (cap <= 0) continue;
    const g = gains.get(rid), q = bm.p_bid(rid, g, rank), m = bm.mu(rid, g, cap, rank), sigma = bm.sigma;
    // round(x) <= b when x < b + 0.5; at b >= cap the cut-off makes it certain
    for (let b = 0; b < cap && b < cdf.length; b++) cdf[b] *= 1 - q + q * ndtr((Math.log(b + 0.5) - m) / sigma);
  }
  return cdf;
}

/** The q-quantile of the top rival bid: the lowest whole-dollar bid that is at least that likely to be enough. */
export function topRivalQuantile(cdf, q) {
  let b = 0;
  while (b < cdf.length - 1 && cdf[b] < q) b++;
  return b;
}

/** P(my bid b beats the top rival bid) for b = 0..maxBid. Ties count half (waiver order). */
export function pWinCurve(cdf, maxBid) {
  const at = (b) => (b < 0 ? 0 : b < cdf.length ? cdf[b] : 1);
  const pw = new Float64Array(maxBid + 1);
  for (let b = 1; b <= maxBid; b++) pw[b] = at(b - 1) + 0.5 * (at(b) - at(b - 1));
  return pw; // pw[0] = 0: a $0 claim never beats a real bid, and only wins uncontested players
}

/** Model's top-rival-bid distribution vs the price that actually cleared, per contested player. */
export function priceBacktest(lg, bm) {
  const byRun = new Map();
  for (const r of bm.rows) {
    const key = `${r.run}|${r.pid}`;
    if (!byRun.has(key)) byRun.set(key, []);
    byRun.get(key).push(r);
  }
  const out = [];
  for (const rs of byRun.values()) {
    const bids = rs.filter((r) => (r.bid || 0) > 0);
    if (!bids.length || Math.max(...bids.map((r) => r.bid)) < (15 * lg.budget) / 200) continue; // contested: $15+ in a $200 league
    const cdf = topRivalCdf(bm, new Map(rs.map((r) => [r.rid, r.cap])), new Map(rs.map((r) => [r.rid, r.gain])), rs[0].rank);
    const actual = Math.max(...bids.map((r) => r.bid)), at = (b) => (b < 0 ? 0 : b < cdf.length ? cdf[b] : 1);
    out.push({ leg: rs[0].leg, player: lg.label(rs[0].pid), actual, p10: topRivalQuantile(cdf, 0.1), median: topRivalQuantile(cdf, 0.5),
      p90: topRivalQuantile(cdf, 0.9), pct_rank: at(actual - 1) + 0.5 * (at(actual) - at(actual - 1)) });
  }
  return out.sort((a, b) => a.leg - b.leg || b.actual - a.actual);
}
