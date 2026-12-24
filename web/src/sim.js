// Drawing players' weeks, and everything about this week's lineups that has to be simulated or listed.
//
// A sim draws every relevant player's week from the fitted distributions, correlated by NFL team and game (drawWeek:
// this week's sims, and the plain season engine the tests hold dynamic.js to). This week's odds are normally worked out instead (week.js);
// late in a week under way they come from plain sims of the week alone (week0Chunk, weekChunk), every lineup on the same
// draws. The Universe is built on the main thread; workers get its plain-data form (`U.data()`).
import { bestLineup, eligible, FLEX_OK, P_OUT, POS } from "./league.js";
import { Q } from "./model.js";
import { Rng } from "./rng.js";
import { ndtr } from "./stats.js";

export const LEVEL_STEP = 0.10; // weekly random-walk sd (log scale) of a player's true level vs today's projection
// Absences after this week (sim.py has the derivation): weekly hazard, share season-long, mean length otherwise
const INJ_HAZARD = { QB: 0.086, other: 0.064 };
const INJ_LONG = { QB: 0.20, other: 0.126 };
const INJ_MEAN_WEEKS = { QB: 1.45, other: 2.07 };
const INJ_LONG_WEEKS = 99;
// A player ruled out now is projected again from some later week on. In that first week he is still out with this
// probability, and a "still out" lasts as long as any other absence. Doubtful/Out regulars in nflverse 2016-2026 (n 1,190)
// played 37/59/68/71/73% of the games 1-5 weeks later; this gives 37/60/70/75/77%. Fit to the Oct 1 or the Nov 4 2026
// snapshot alone it is 0.66 or 0.59 (25 and 26 players), and each beats "back at full strength" on the other.
export const STILL_OUT = 0.63;
const RULED_OUT = new Set(["Out", "IR", "PUP", "NA", "DNR"]); // not Sus: a suspension's last week is known
export const CHUNK = 8000;

// ndtr(z) * (Q - 1) by table lookup on [-8.5, 8.5] in steps of 1/256 (linear interpolation error < 5e-7 in
// probability, far finer than the Q-level quantile tables it indexes)
const NT_LO = -8.5, NT_STEP = 256, NT = Float64Array.from({ length: 17 * NT_STEP + 2 }, (_, i) => ndtr(NT_LO + i / NT_STEP) * (Q - 1));
const NT_MAX = NT.length - 2;
export function uOf(z) {
  const x = (z - NT_LO) * NT_STEP;
  if (x <= 0) return 0;
  if (x >= NT_MAX) return Q - 1;
  const i = x | 0;
  return NT[i] + (x - i) * (NT[i + 1] - NT[i]);
}

/** Every player the sims touch, with per-week projections, quantile tables and NFL team/game ids. */
export class Universe {
  constructor(lg, pm, pids, weeks) {
    this.lg = lg;
    this.pm = pm;
    this.pids = [...new Set(pids)];
    this.ix = new Map(this.pids.map((p, i) => [p, i]));
    this.weeks = [...weeks];
    const n = (this.n = this.pids.length), W = this.weeks.length;
    this.pos = this.pids.map((p) => lg.pos(p));
    this.proj = Array.from({ length: W }, () => new Float64Array(n));
    this.qflat = Array.from({ length: W }, () => new Float32Array(n * Q));
    this.team = Array.from({ length: W }, () => new Int32Array(n));
    this.game = Array.from({ length: W }, () => new Int32Array(n));
    this.n_team = [];
    this.n_game = [];
    this.load = Float32Array.from(this.pos, (p) => pm.loading[p] || 0);
    this.cload = Float32Array.from(this.load, (a) => Math.sqrt(1 - a * a));
    this.p_out = Float32Array.from(this.pids, (p) => {
      const t = (lg.info[p] || {}).inj || "";
      return t === "Questionable" || t === "Doubtful" ? P_OUT[t] : 0;
    });
    // week 0 under way: players whose game has kicked off are locked (in or out of the lineup) and carry their
    // points so far; their score is that plus the unplayed share of a full-game draw
    this.locked = new Set();
    this.starters0 = new Map();
    this.started = new Uint8Array(n);
    this.frac_left = new Float32Array(n).fill(1);
    this.pts0 = new Float32Array(n);
    if (lg.live && W && this.weeks[0] === lg.week) {
      this.pids.forEach((p, i) => {
        const [s, f, a] = lg.gameState(p);
        this.started[i] = s !== "pre" ? 1 : 0;
        this.frac_left[i] = f;
        this.pts0[i] = a;
        if (s !== "pre") this.locked.add(p);
      });
      for (const rid of lg.rosters.keys()) this.starters0.set(rid, lg.starters(rid, lg.week));
    }
    const grp = this.pos.map((p) => (p === "QB" ? "QB" : "other"));
    this.p_long = Float64Array.from(grp, (g) => INJ_LONG[g]);
    this.p_geo = Float64Array.from(grp, (g) => 1 / INJ_MEAN_WEEKS[g]);
    // for filling a lineup by position (WeekFill): each player's position bit, the positions each slot takes, and the
    // order slots are filled in, as bestLineup does it (fixed positions, then flex from most to least restrictive)
    this.posBit = Uint8Array.from(this.pos, (p) => (POS.includes(p) ? 1 << POS.indexOf(p) : 0));
    this.slotBits = Uint8Array.from(lg.slots, (s) => POS.reduce((m, p, i) => m | (eligible(s, p) ? 1 << i : 0), 0));
    const width = (k) => (POS.includes(lg.slots[k]) ? 0 : (FLEX_OK[lg.slots[k]] || POS).length);
    this.fillOrder = Uint8Array.from(lg.slots.map((_, k) => k).sort((a, b) => width(a) - width(b) || a - b));
    const qbuf = new Float64Array(Q);
    this.weeks.forEach((w, wi) => {
      const teams = new Map(), games = new Map();
      this.pids.forEach((p, i) => {
        const x = lg.proj[w][p] || {};
        const pr = lg.projPts(p, w);
        this.proj[wi][i] = pr;
        this.qflat[wi].set(pm.quantiles(this.pos[i], pr, qbuf), i * Q);
        const tk = x.team || `_${i}`, gk = x.game || `_${i}`;
        if (!teams.has(tk)) teams.set(tk, teams.size);
        if (!games.has(gk)) games.set(gk, games.size);
        this.team[wi][i] = teams.get(tk);
        this.game[wi][i] = games.get(gk);
      });
      this.n_team.push(teams.size);
      this.n_game.push(games.size);
    });
    // haz[wi][i]: chance an available player starts an absence in week wi. This week: he sits on his tag (and a sat
    // tag is an absence like any other, so he may miss more weeks). Later: the weekly hazard; for a player ruled out
    // now, nothing until the first week he is projected again, and then the chance he is still out.
    const back = this.pids.map((p, i) => (RULED_OUT.has((lg.info[p] || {}).inj) ? this.proj.findIndex((x) => x[i] > 0) : -1));
    back.forEach((wi, i) => { if (wi === 0) this.p_out[i] = STILL_OUT; });
    this.haz = this.weeks.map((_, wi) => (wi === 0 ? this.p_out
      : Float32Array.from(grp, (g, i) => (wi === back[i] ? STILL_OUT : wi < back[i] ? 0 : INJ_HAZARD[g]))));
  }

  /** What a worker needs to draw paths: typed arrays and numbers only. */
  data() {
    const { n, weeks, qflat, team, game, n_team, n_game, load, cload, p_out, started, frac_left, pts0, haz, p_long, p_geo, proj, posBit, slotBits, fillOrder } = this;
    return { n, W: weeks.length, game_share: this.pm.game_share, anyLocked: this.locked.size > 0,
      qflat, team, game, n_team, n_game, load, cload, p_out, started, frac_left, pts0, haz, p_long, p_geo, proj, posBit, slotBits, fillOrder };
  }

  /**
   * Lineup index rows for a team: Int32Array(3 * S) = starters, first and second bench fallback by slot (n = empty).
   * With `starters` (the team's Sleeper lineup) in a week under way, locked starters keep their slot, locked bench
   * players stay out, and the open slots and their fallbacks go to the best unlocked players.
   */
  lineupIdx(wi, roster, starters = null) {
    const slots = this.lg.slots, S = slots.length;
    const lock = wi === 0 && starters != null ? this.locked : new Set();
    const st = starters || [];
    const fixed = Array.from({ length: S }, (_, k) => (st[k] && lock.has(st[k]) && this.ix.has(st[k]) ? st[k] : null));
    const free = fixed.map((p, k) => (p === null ? k : -1)).filter((k) => k >= 0);
    const cands = roster.filter((p) => this.ix.has(p) && !lock.has(p)).map((p) => [this.proj[wi][this.ix.get(p)], p, this.pos[this.ix.get(p)]]);
    const [lu, subs] = bestLineup(free.map((k) => slots[k]), cands, true);
    const out = new Int32Array(3 * S).fill(this.n);
    fixed.forEach((p, k) => { if (p) out[k] = this.ix.get(p); });
    lu.forEach(([s, p], j) => {
      const k = free.splice(free.findIndex((k) => slots[k] === s), 1)[0];
      if (p) out[k] = this.ix.get(p);
      if (subs[j].length > 0) out[S + k] = this.ix.get(subs[j][0]);
      if (subs[j].length > 1) out[2 * S + k] = this.ix.get(subs[j][1]);
    });
    return out;
  }

  /** This week's call-up order for WeekFill: the roster's players who can still go in, best projection first. */
  callOrder(roster) {
    const v = this.proj[0];
    return Int32Array.from(roster.filter((p) => this.ix.has(p) && !this.locked.has(p)).map((p) => this.ix.get(p)).filter((i) => v[i] > 0).sort((a, b) => v[b] - v[a]));
  }

  /** Index rows for a hand-picked starting lineup (subs = best eligible bench). */
  fixedLineupIdx(wi, starters, roster) {
    const slots = this.lg.slots, S = slots.length;
    const val = (p) => this.proj[wi][this.ix.get(p)];
    const posOf = (p) => this.pos[this.ix.get(p)];
    const left = [...starters].sort((a, b) => val(b) - val(a));
    const assign = new Array(S).fill(null);
    const take = (k, pred) => {
      const j = left.findIndex(pred);
      if (j >= 0) assign[k] = left.splice(j, 1)[0];
    };
    slots.forEach((s, k) => { if (POS.includes(s)) take(k, (p) => posOf(p) === s); }); // fixed positions first
    slots.forEach((s, k) => { if (assign[k] === null) take(k, (p) => eligible(s, posOf(p))); });
    const lock = wi === 0 ? this.locked : new Set(); // a bench player whose game has started can't come in
    const bench = roster.filter((p) => this.ix.has(p) && !starters.includes(p) && !lock.has(p) && val(p) > 0).sort((a, b) => val(b) - val(a));
    const out = new Int32Array(3 * S).fill(this.n);
    slots.forEach((s, k) => {
      if (assign[k]) out[k] = this.ix.get(assign[k]);
      const b = bench.filter((p) => eligible(s, posOf(p)));
      if (b.length > 0) out[S + k] = this.ix.get(b[0]);
      if (b.length > 1) out[2 * S + k] = this.ix.get(b[1]);
    });
    return out;
  }
}

/** Per-sim path state across weeks: drift of each player's level and weeks left on an absence. */
export function pathState(n) {
  return { loglev: new Float32Array(n), outLeft: new Int16Array(n) };
}

/**
 * What this week's sims have to draw for some lineups (sets of [rows, orders, orderOf], as WeekFill takes them): the
 * starters who aren't finished, the bench men of a lineup with a tagged starter (no one else's can come in), and their
 * games and NFL teams. A finished player's points go straight into score, once. Everyone else stays at 0, out.
 */
function drawList(U, S, sets, score, avail) {
  const ids = new Set(), left = [], tagged = (i) => i < U.n && U.p_out[i] > 0 && !(U.anyLocked && U.started[i]);
  for (const [rows, orders, of] of sets)
    for (let r = 0; r < rows.length / S; r++) {
      const row = rows.subarray(r * S, r * S + S);
      for (const i of row) if (i < U.n) ids.add(i);
      if (row.some(tagged)) for (const i of orders[of ? of[r] : r]) ids.add(i);
    }
  for (const i of [...ids].sort((a, b) => a - b)) {
    if (U.anyLocked && U.started[i] && U.frac_left[i] === 0) {
      score[i] = U.pts0[i];
      avail[i] = 1;
    } else left.push(i);
  }
  const of = (ids) => Int32Array.from(new Set(left.map((i) => ids[i])));
  return { who: Int32Array.from(left), games: of(U.game[0]), teams: of(U.team[0]) };
}

/** Draw this week for the players on a drawList, in one fixed order: game factors, team factors, then per player. */
function drawNow(U, list, rng, score, avail, G, T) {
  const { who, games, teams } = list, sg = Math.sqrt(U.game_share), st = Math.sqrt(1 - U.game_share);
  for (let j = 0; j < games.length; j++) G[games[j]] = sg * rng.normal();
  for (let j = 0; j < teams.length; j++) T[teams[j]] = st * rng.normal();
  drawFirst(U, who, rng, null, score, avail, G, T);
}

/**
 * Draw week wi of one sim into score/avail (length n + 1; the last entry is an empty slot), every player in it. The
 * draws happen in one fixed order: game factors, team factors, then per player. The per-player loops live in their own
 * functions so each stays within V8's inlining budget and the random-number methods are inlined at every call site.
 */
export function drawWeek(U, wi, rng, st, score, avail, G, T) {
  const n = U.n, g = U.game_share, sg = Math.sqrt(g), st1 = Math.sqrt(1 - g), ng = U.n_game[wi], nt = U.n_team[wi];
  for (let j = 0; j < ng + nt; j++) {
    const z = rng.normal();
    if (j < ng) G[j] = sg * z;
    else T[j - ng] = st1 * z;
  }
  if (wi === 0) drawFirst(U, (st.all ??= Int32Array.from({ length: n }, (_, i) => i)), rng, st, score, avail, G, T);
  else drawLater(U, wi, rng, st, score, avail, G, T);
  score[n] = 0;
  avail[n] = 0;
}

// This week: known injury tags decide who sits, and (with st) sitting starts an absence; a game under way carries its points so far.
function drawFirst(U, who, rng, st, score, avail, G, T) {
  const game = U.game[0], team = U.team[0], q = U.qflat[0], load = U.load, cload = U.cload;
  const pOut = U.p_out, locked = U.anyLocked, started = U.started, pts0 = U.pts0, fracLeft = U.frac_left;
  const pLong = U.p_long, pGeo = U.p_geo;
  for (let k = 0; k < who.length; k++) {
    const i = who[k], u = uOf(load[i] * (G[game[i]] + T[team[i]]) + cload[i] * rng.normal());
    const i0 = u >= Q - 2 ? Q - 2 : u | 0, fr = u - i0, b = i * Q + i0;
    let s = q[b] + fr * (q[b + 1] - q[b]);
    let a = pOut[i] === 0 || rng.random() >= pOut[i];
    if (locked && started[i]) {
      s = pts0[i] + fracLeft[i] * s;
      a = true;
    }
    if (!a && st !== null) st.outLeft[i] = absence(rng, pLong[i], pGeo[i]) - 1;
    score[i] = s;
    avail[i] = a ? 1 : 0;
  }
}

// Weeks out for a new absence: season-long, or geometric. Out of the hot loop, so it isn't inlined there.
export function absence(rng, pLong, pGeo) {
  return rng.random() < pLong ? INJ_LONG_WEEKS : rng.geometric(pGeo);
}

// Later weeks: the level drifts, and new absences start and run down.
function drawLater(U, wi, rng, st, score, avail, G, T) {
  const n = U.n, game = U.game[wi], team = U.team[wi], q = U.qflat[wi], load = U.load, cload = U.cload;
  const loglev = st.loglev, outLeft = st.outLeft, haz = U.haz[wi], pLong = U.p_long, pGeo = U.p_geo;
  const drift = -0.5 * LEVEL_STEP * LEVEL_STEP * wi;
  for (let i = 0; i < n; i++) {
    const u = uOf(load[i] * (G[game[i]] + T[team[i]]) + cload[i] * rng.normal());
    const i0 = u >= Q - 2 ? Q - 2 : u | 0, fr = u - i0, b = i * Q + i0;
    const s = q[b] + fr * (q[b + 1] - q[b]);
    const lv = Math.fround(loglev[i] + rng.normal() * LEVEL_STEP); // rounds as the Float32Array store does
    loglev[i] = lv;
    let o = outLeft[i];
    if (o === 0 && rng.random() < haz[i]) o = absence(rng, pLong[i], pGeo[i]);
    score[i] = s * Math.exp(lv + drift);
    avail[i] = o === 0 ? 1 : 0;
    outLeft[i] = o > 0 ? o - 1 : o;
  }
}

/** Team total for one lineup: idx is Int32Array(3 * S) at offset off. */
export function teamScore(score, avail, idx, off, S) {
  let tot = 0;
  for (let k = 0; k < S; k++) {
    const a = idx[off + k], b1 = idx[off + S + k], b2 = idx[off + 2 * S + k];
    tot += avail[a] ? score[a] : avail[b1] ? score[b1] : avail[b2] ? score[b2] : 0;
  }
  return tot;
}

/**
 * This week's lineups with absences covered the way a manager covers them: every starter who plays stays in, moving
 * between slots if that helps, and each opening goes to the best man on the bench who fits. (The fixed fallbacks of
 * teamScore can use one bench man for two openings, and can't move a flex starter into the slot that opened.)
 * rows: S starters per lineup, by slot (n = empty); lineup r calls on orders[orderOf[r]] (Universe.callOrder).
 * Who sits this week is known from the injury tags alone, so a lineup set is worked out once per set of absentees.
 */
export class WeekFill {
  constructor(U, S, rows, orders, orderOf) {
    Object.assign(this, { U, S, rows, orders, orderOf, R: rows.length / S, cache: new Map(), mark: new Uint8Array(U.n + 1), key: null, cur: null });
    this.tagged = [...new Set([...rows, ...orders.flatMap((o) => [...o])])].filter((i) => i < U.n && U.p_out[i] > 0 && !(U.anyLocked && U.started[i]));
  }

  /** Int32Array(R * S): who scores for each lineup, given who is available (n = nobody). Valid until the next call. */
  resolve(avail) {
    let key = 0; // the absentees among the tagged, as bits (a roster has far fewer than 53 tags)
    for (const i of this.tagged) key = 2 * key + (avail[i] ? 0 : 1);
    if (key === this.key) return this.cur;
    let out = this.cache.get(key);
    if (!out) {
      if (this.cache.size >= 256) this.cache.clear();
      out = new Int32Array(this.R * this.S);
      for (let r = 0; r < this.R; r++) this._fill(r, avail, out);
      this.cache.set(key, out);
    }
    this.key = key;
    this.cur = out;
    return out;
  }

  _fill(r, avail, out) {
    const { U, S, rows, mark } = this, { n, posBit, slotBits, fillOrder } = U, order = this.orders[this.orderOf[r]], o = r * S;
    const held = (i) => U.anyLocked && i < n && U.started[i]; // his game has begun: he keeps his slot
    mark.fill(0); // 1: a starter still to be placed, 2: placed or out
    for (let k = 0; k < S; k++) {
      const i = rows[o + k];
      out[o + k] = held(i) ? i : n;
      if (i < n) mark[i] = held(i) || !avail[i] ? 2 : 1;
    }
    for (const k of fillOrder) { // starters first ...
      if (held(rows[o + k])) continue;
      for (let j = 0; j < S; j++) {
        const i = rows[o + j];
        if (i < n && mark[i] === 1 && slotBits[k] & posBit[i]) { out[o + k] = i; mark[i] = 2; break; }
      }
    }
    for (const k of fillOrder) { // ... then the bench
      if (out[o + k] !== n) continue;
      for (const i of order) if (!mark[i] && avail[i] && slotBits[k] & posBit[i]) { out[o + k] = i; mark[i] = 2; break; }
    }
  }
}

function scratch(U) {
  const ng = Math.max(1, ...U.n_game), nt = Math.max(1, ...U.n_team);
  return { score: new Float32Array(U.n + 1), avail: new Uint8Array(U.n + 1), G: new Float64Array(ng), T: new Float64Array(nt) };
}

const bin = (x) => Math.trunc(Math.min(Math.max(x * 2, 0), 399));

/**
 * This week alone, plain Monte Carlo, for when week.js can't work it out: sums over C sims of every team's chop with my roster as it is (chops), my chop
 * per roster variant (firstOut) and the histograms of the lowest rival score and mine. plan.now holds the lineups
 * (run.js's weekPlan): every team's, and my best one with each variant's extra player (extra[v], -1 = nobody).
 */
export function week0Chunk(U, plan, ci, C, seed) {
  const { S, T, V, me_t, now } = plan;
  const rng = new Rng(seed, ci), { score, avail, G, T: TT } = scratch(U);
  const list = drawList(U, S, [[now.rows, now.orders], [now.mine, now.mineOrders]], score, avail);
  const chops = new Float64Array(T), firstOut = new Float64Array(V), lineHist = new Float64Array(400), myHist = new Float64Array(400);
  const teams = now.orders.map((o, t) => new WeekFill(U, S, now.rows.subarray(t * S, (t + 1) * S), [o], [0]));
  const total = (rows, o) => { let x = 0; for (let k = 0; k < S; k++) x += score[rows[o + k]]; return x; };
  // my variants: with the same men missing, most extra players change nothing; keep the ones who do, and their lineups
  const mine = new WeekFill(U, S, now.mine, now.mineOrders, now.mineOrders.map((_, v) => v)), base = teams[me_t], changed = new Map();
  mine.tagged = base.tagged; // an extra player's own absence is looked up as it happens
  const all = new Uint8Array(U.n + 1).fill(1);
  all[U.n] = 0;
  const changes = (row) => {
    let ch = changed.get(row);
    if (!ch) {
      for (const i of base.tagged) all[i] = avail[i];
      const rows = mine.resolve(all), sum = (r, o) => Array.from(r.subarray(o, o + S)).sort((a, b) => a - b).join(), key = sum(row, 0);
      ch = [];
      for (let v = 0; v < V; v++) if (now.extra[v] >= 0 && sum(rows, v * S) !== key) ch.push([v, now.extra[v], rows.slice(v * S, (v + 1) * S)]);
      changed.set(row, ch);
    }
    return ch;
  };
  for (let c = 0; c < C; c++) {
    drawNow(U, list, rng, score, avail, G, TT);
    let lo = Infinity, lt = -1, line = Infinity, t1 = -1, m0 = 0; // lowest of all (the earliest team on a tie), lowest rival, mine
    for (let t = 0; t < T; t++) {
      const x = total(teams[t].resolve(avail), 0);
      if (x < lo) { lo = x; lt = t; }
      if (t === me_t) m0 = x;
      else if (x < line) { line = x; t1 = t; }
    }
    chops[lt]++;
    const chopped = (m) => (m < line || (m === line && me_t < t1) ? 1 : 0), c0 = chopped(m0);
    if (c0) for (let v = 0; v < V; v++) firstOut[v]++;
    for (const [v, i, row] of changes(base.cur)) if (avail[i]) firstOut[v] += chopped(total(row, 0)) - c0;
    lineHist[bin(line)]++;
    myHist[bin(m0)]++;
  }
  return { chops, firstOut, lineHist, myHist };
}

/** Totals of R resolved lineups (WeekFill.resolve). */
function rowTotals(score, rows, S, out, R) {
  for (let r = 0; r < R; r++) {
    let x = 0;
    for (let k = 0; k < S; k++) x += score[rows[r * S + k]];
    out[r] = x;
  }
}

/**
 * One-week lineup sims: P(my lineup scores below the lowest rival), mean and sum of squares per lineup.
 * job: {S, T, V, me_t, rows, orders (every team's lineup and call-up order), mine: V * S starters, mineOrders, mineOf}.
 */
export function weekChunk(U, job, ci, C, seed) {
  const { S, T, V, me_t } = job, rng = new Rng(seed, ci);
  const chopped = new Float64Array(V), s1 = new Float64Array(V), s2 = new Float64Array(V);
  const { score, avail, G, T: TT } = scratch(U);
  const list = drawList(U, S, [[job.rows, job.orders], [job.mine, job.mineOrders, job.mineOf]], score, avail);
  const teams = job.orders.map((o, t) => new WeekFill(U, S, job.rows.subarray(t * S, (t + 1) * S), [o], [0]));
  const mine = new WeekFill(U, S, job.mine, job.mineOrders, job.mineOf), total = new Float64Array(V);
  for (let c = 0; c < C; c++) {
    drawNow(U, list, rng, score, avail, G, TT);
    let line = Infinity;
    for (let t = 0; t < T; t++) {
      if (t === me_t) continue;
      const row = teams[t].resolve(avail);
      let x = 0;
      for (let k = 0; k < S; k++) x += score[row[k]];
      if (x < line) line = x;
    }
    rowTotals(score, mine.resolve(avail), S, total, V);
    for (let v = 0; v < V; v++) {
      const m = total[v];
      if (m < line) chopped[v]++;
      s1[v] += m;
      s2[v] += m * m;
    }
  }
  return { chopped, s1, s2 };
}

/**
 * Every legal starting lineup from players projected > 0 (by position counts). In a week under way, `starters`
 * (my Sleeper lineup) pins it: every locked starter is in, no locked bench player is.
 */
export function enumerateLineups(U, wi, roster, slots, starters = null) {
  const lock = wi === 0 && starters != null ? U.locked : new Set();
  const must = new Set((starters || []).filter((p) => p && lock.has(p)));
  const pool = roster.filter((p) => U.ix.has(p) && (must.has(p) || (U.proj[wi][U.ix.get(p)] > 0 && !lock.has(p))));
  const need = Object.fromEntries(POS.map((p) => [p, slots.filter((s) => s === p).length]));
  const nFlex = slots.filter((s) => !POS.includes(s)).length;
  const rest = pool.filter((p) => !must.has(p));
  const mustList = pool.filter((p) => must.has(p));
  const out = [];
  for (const combo of combinations(rest, slots.length - mustList.length)) {
    const lu = [...mustList, ...combo];
    const c = { QB: 0, RB: 0, WR: 0, TE: 0 };
    for (const p of lu) c[U.pos[U.ix.get(p)]]++;
    if (c.QB !== need.QB || ["RB", "WR", "TE"].some((p) => c[p] < need[p])) continue;
    if (["RB", "WR", "TE"].reduce((s, p) => s + c[p] - need[p], 0) !== nFlex) continue;
    if (!flexFits(lu.map((p) => U.pos[U.ix.get(p)]), slots)) continue;
    out.push(lu);
  }
  return out;
}

// Python checks only position counts, which is exact for FLEX-only leagues; with REC_FLEX or WRRB_FLEX the
// extras must also fit the flex slots they'd go in.
function flexFits(posList, slots) {
  const lu = bestLineup(slots, posList.map((p, i) => [1, i, p]));
  return lu.every(([, p]) => p !== null);
}

function* combinations(arr, k) {
  const n = arr.length;
  if (k < 0 || k > n) return;
  const idx = Array.from({ length: k }, (_, i) => i);
  while (true) {
    yield idx.map((i) => arr[i]);
    let i = k - 1;
    while (i >= 0 && idx[i] === n - k + i) i--;
    if (i < 0) return;
    idx[i]++;
    for (let j = i + 1; j < k; j++) idx[j] = idx[j - 1] + 1;
  }
}
