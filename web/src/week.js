// This week's chop odds, worked out instead of simulated.
//
// Given the week's factors (one per NFL team, correlated within a game) every player's score is independent of every
// other's. A lineup's total is then a sum of independent numbers, so its characteristic function is the product of its
// players', and the chance that it lands below every rival is an integral over the score, with nothing drawn:
//   1. each player's characteristic function, at the frequencies k / P (P = the range of totals), is tabulated over his
//      team's factor from the same quantile tables the sims draw from, and interpolated;
//   2. products give every lineup's. Injury tags make a lineup a mixture of the line-ups that could take the field;
//   3. the rivals' go back to scores: each one's chance of beating a score, and their product, the chance that the
//      lowest rival does. Its transform H turns a lineup's chop odds into one dot product of 2K numbers.
// What is left is the average over the factors, a smooth function of about 30 normals. That is done with a randomly
// shifted lattice (rank 1, tent transform): a few thousand points where plain sims took 640,000, and more precise.
// Independent shifts measure the error, and more are added until it is small enough.
//
// The sums converge fast in K when totals are smooth, which they are until most of a week has been played: a team with
// one player left has a lumpy total. So K is chosen by checking it against a finer one, and when nothing up to K_MAX
// passes, thisWeek returns null and the caller simulates (sim.js's week0Chunk and weekChunk), which by then is cheap.
import { Q } from "./model.js";
import { Rng } from "./rng.js";
import { WeekFill } from "./sim.js";
import { ndtr, ndtri, ndtri0 } from "./stats.js";

export const POINTS = 1024; // lattice points per shift
export const SHIFTS = [4, 16]; // at least, at most
export const TARGET_SE = 6e-5; // shifts are added until every team's chop odds have a standard error below this
const K_MIN = 32, K_MAX = 128; // the finer resolution K is checked against, at first and at most
const TOL = 1e-5; // ... and how close to it the odds have to be, on average over PILOT points
const PILOT = 24;
const SPARE = 0.1; // share of the range left empty at the top: see resolution()
const MAX_OUTCOMES = 1e6; // line-ups that injury tags can produce, over all rows; beyond it, simulate
// Generating vector for POINTS points: component-by-component search, product weights 0.05 / j
const GEN = [
  1, 275, 421, 231, 379, 441, 453, 135, 173, 309, 149, 263, 167, 371, 469, 247, 163, 487, 481, 329, 395, 449,
  411, 121, 245, 359, 109, 213, 39, 225, 321, 477, 495, 65, 85, 303, 207, 435, 401, 177, 81, 497, 51, 373, 317,
  155, 355, 169, 369, 361, 119, 219, 417, 353, 365, 29, 471, 457, 261, 23, 105, 311, 253, 295,
];

/**
 * Nodes and weights to integrate over a player's normal: Gauss-Legendre between the levels of his quantile table (his
 * score is smooth there and has a kink at each level), two nodes in the tails' wide gaps and one elsewhere.
 */
const NODES = (() => {
  const z = [], w = [], r = Math.sqrt(1 / 3), at = (k) => (k <= 0 ? -7.5 : k >= Q - 1 ? 7.5 : ndtri(k / (Q - 1)));
  const gap = (a, b, two) => {
    const m = (a + b) / 2, h = (b - a) / 2;
    if (two) { z.push(m - r * h, m + r * h); w.push(h, h); }
    else { z.push(m); w.push(2 * h); }
  };
  for (let k = 0; k < Q - 1; k++) {
    const a = at(k), b = at(k + 1), n = k === 0 || k === Q - 2 ? 16 : 1;
    for (let j = 0; j < n; j++) gap(a + ((b - a) * j) / n, a + ((b - a) * (j + 1)) / n, k < 40 || k > Q - 42);
  }
  return { n: z.length, z: Float64Array.from(z), w: Float64Array.from(w), u: Float64Array.from(z, (x) => ndtr(x) * (Q - 1)) };
})();

/**
 * Everything about the week that doesn't depend on the factors, from what the sims get too (run.js's weekPlan): every
 * team's lineup and call-up order (rows, orders), and mine: V lineups of S, lineup v calling on mineOrders[mineOf[v]].
 */
function prepare(U, { S, T, me_t: me, rows: starters, orders, mine, mineOrders, mineOf }) {
  const { n } = U, q = U.qflat[0], live = (i) => U.anyLocked && U.started[i];
  const scores = Uint8Array.from({ length: n }, (_, i) => { // a player who can't score is an empty slot
    if (live(i) && U.frac_left[i] === 0) return U.pts0[i] !== 0 ? 1 : 0;
    return (live(i) && U.pts0[i] !== 0) || q.subarray(i * Q, i * Q + Q).some((x) => x !== 0) ? 1 : 0;
  });
  const units = [], unitAt = new Map(); // the players who can take the field
  const unit = (i) => {
    if (!unitAt.has(i)) { unitAt.set(i, units.length); units.push({ i }); }
    return unitAt.get(i);
  };
  const fields = [], fieldAt = new Map(); // the distinct line-ups that can, as lists of units
  const field = (players) => {
    const us = players.map(unit).sort((a, b) => a - b), k = us.join();
    if (!fieldAt.has(k)) { fieldAt.set(k, fields.length); fields.push(us); }
    return fieldAt.get(k);
  };
  // Injury tags make a lineup a mixture of line-ups: fill it (WeekFill, as in the sims) as if every tagged player plays.
  // Either all the tagged men that took are indeed there, or one of them is the first who isn't: fill it without him.
  // (A man the fill didn't use can't change it by sitting out, so this covers every case once.)
  let budget = MAX_OUTCOMES;
  const avail = new Uint8Array(n + 1).fill(1), sure = Uint8Array.from({ length: n }, (_, i) => (live(i) || !(U.p_out[i] > 0) ? 1 : 0));
  avail[n] = 0;
  const outcomes = (F, r, out) => {
    const odds = new Map();
    const cases = (w) => {
      if (budget-- < 0) return;
      F._fill(r, avail, out);
      const on = Array.from(out.subarray(r * S, r * S + S)).filter((i) => i < n), open = on.filter((i) => !sure[i]);
      let all = w;
      for (const i of open) {
        const p = U.p_out[i];
        avail[i] = 0;
        cases(all * p);
        avail[i] = sure[i] = 1; // he plays, in the cases still to come
        all *= 1 - p;
      }
      for (const i of open) sure[i] = 0;
      const id = field(on.filter((i) => scores[i]));
      if (all > 0) odds.set(id, (odds.get(id) || 0) + all);
    };
    cases(1);
    return [...odds];
  };
  const sets = (rows, orders, of, R) => { const F = new WeekFill(U, S, rows, orders, of), out = new Int32Array(R * S); return Array.from({ length: R }, (_, r) => outcomes(F, r, out)); };
  const teams = sets(starters, orders, orders.map((_, t) => t), T), rows = sets(mine, mineOrders, mineOf, mine.length / S);
  if (budget < 0) return null;
  const { parent, last, pairs } = halve(fields, units.map((x) => U.posBit[x.i]));

  // each unit's score at the nodes, and its moments
  const { n: M, u, z, w } = NODES;
  for (const x of units) {
    const o = x.i * Q, x0 = live(x.i) ? U.pts0[x.i] : 0, f = live(x.i) ? U.frac_left[x.i] : 1;
    x.x = new Float64Array(M);
    let s0 = 0, s1 = 0, s2 = 0;
    for (let k = 0; k < M; k++) {
      const b = Math.min(Q - 2, u[k] | 0), v = x0 + f * (q[o + b] + (u[k] - b) * (q[o + b + 1] - q[o + b])), p = w[k] * Math.exp(-0.5 * z[k] * z[k]);
      x.x[k] = v;
      s0 += p; s1 += p * v; s2 += p * v * v;
    }
    x.mean = s1 / s0;
    x.var = Math.max(0, s2 / s0 - x.mean * x.mean);
    x.min = x.x[0];
    x.max = x.x[M - 1];
  }
  // every line-up's lowest and highest total, and the range that holds it but for a chance far below TOL
  const stat = parent.map(() => [0, 0, 0, 0]);
  for (let j = 2; j < parent.length; j++) { const p = stat[parent[j]], x = units[last[j]]; stat[j] = [p[0] + x.min, p[1] + x.max, p[2] + x.mean, p[3] + x.var]; }
  const range = pairs.map(([l, r]) => {
    const [a, b, m, v] = stat[l].map((x, k) => x + stat[r][k]), d = 7 * Math.sqrt(1.2 * v); // 1.2: teammates are correlated
    return [a, b, Math.max(a, m - d), Math.min(b, m + d)];
  });
  // a rival whose lowest total is above some other rival's highest can't be the lowest: out of it, as is the range he needs
  const over = (t, k, f) => f(...teams[t].map(([id]) => range[id][k])), rivals = teams.map((_, t) => t).filter((t) => t !== me);
  const cap = Math.min(...rivals.map((t) => over(t, 1, Math.max))), safe = Uint8Array.from(teams, (_, t) => +(t !== me && over(t, 0, Math.min) > cap));
  let lo = Infinity, hi = -Infinity;
  for (const id of new Set([...teams.filter((_, t) => !safe[t]), ...rows].flatMap((r) => r.map(([id]) => id)))) {
    lo = Math.min(lo, range[id][2]);
    hi = Math.max(hi, range[id][3]);
  }
  const P = (hi - lo + 0.2) / (1 - SPARE);
  lo -= 0.1;

  // factors: one per NFL team and game, standard normal, with correlation game_share within a game. The ones that move
  // the odds most come first, where the lattice is best. Each is c * (the sum of its game's earlier ones) + s * normal
  const dimAt = new Map(), dims = [];
  for (const x of units) {
    const k = `${U.game[0][x.i]},${U.team[0][x.i]}`;
    if (!dimAt.has(k)) { dimAt.set(k, dims.length); dims.push({ k, game: U.game[0][x.i], size: 0 }); }
    dims[dimAt.get(k)].size += U.load[x.i] ** 2 * x.var;
  }
  dims.sort((a, b) => b.size - a.size);
  const g = U.game_share, seen = new Map();
  dims.forEach((d, j) => {
    const c = seen.get(d.game) || 0, den = 1 + (c - 1) * g;
    dimAt.set(d.k, j);
    seen.set(d.game, c + 1);
    d.c = c ? g / den : 0;
    d.s = c ? Math.sqrt(Math.max(0, 1 - (c * g * g) / den)) : 1;
  });
  return { U, T, units, parent: Int32Array.from(parent), last: Int32Array.from(last), pairs, teams, safe, rows, lo, P,
    dims, game: Int32Array.from(dims, (d) => d.game), dc: Float64Array.from(dims, (d) => d.c), ds: Float64Array.from(dims, (d) => d.s),
    dim: Int32Array.from(units, (x) => dimAt.get(`${U.game[0][x.i]},${U.team[0][x.i]}`)) };
}

/**
 * Every line-up as a pair of halves, split by position, so that thousands of line-ups are pairs of a few hundred halves:
 * of all ways to split the positions (kind, a bit each), the one with the fewest products to work out.
 * A node is a product of units: its parent times one more. Node 0 starts the first halves and node 1 the second.
 */
function halve(fields, kind) {
  const kinds = [...new Set(kind)];
  let best = null;
  for (let split = 0; split < 1 << Math.max(0, kinds.length - 1); split++) {
    const parent = [-1, -1], last = [-1, -1], nodeAt = new Map(), side = kind.map((a) => (split >> kinds.indexOf(a)) & 1);
    const pairs = fields.map((us) => {
      const at = [0, 1];
      for (const u of us) {
        const s = side[u], k = at[s] * 65536 + u;
        if (!nodeAt.has(k)) { nodeAt.set(k, parent.length); parent.push(at[s]); last.push(u); }
        at[s] = nodeAt.get(k);
      }
      return at;
    });
    if (!best || parent.length < best.parent.length) best = { parent, last, pairs };
  }
  return best;
}

/**
 * Tabulate every unit over his factor eta: per grid point, his mean, variance and characteristic function at k / P for
 * k = 1 .. K (real, imaginary). The grid is as fine as his score given eta needs: a normal with sd c = sqrt(1 - a^2)
 * around a * eta, a being his position's loading.
 */
function tabulate(E, K) {
  const { units, U, P } = E, { n: M, z, w } = NODES, width = 2 * K + 2, kinds = new Map();
  const cr = new Float64Array(M), ci = new Float64Array(M), er = new Float64Array(M), ei = new Float64Array(M);
  E.width = width;
  E.off = new Int32Array(units.length);
  E.inv = new Float64Array(units.length);
  E.ng = new Int32Array(units.length);
  const kindOf = (a) => {
    if (!kinds.has(a)) {
      const c = Math.sqrt(1 - a * a), step = Math.min(1, (0.3 * c) / Math.max(a, 1e-9)), ng = 2 * Math.ceil(5.5 / step) + 1, ws = [];
      for (let g = 0; g < ng; g++) {
        const f = a * (g - (ng - 1) / 2) * step, x = z.map((v, k) => w[k] * Math.exp(-0.5 * ((v - f) / c) ** 2)), s = x.reduce((p, v) => p + v, 0);
        const from = x.findIndex((v) => v > 1e-12 * s), to = x.findLastIndex((v) => v > 1e-12 * s) + 1;
        ws.push({ from, to, w: x.map((v) => v / s) });
      }
      kinds.set(a, { step, ng, ws });
    }
    return kinds.get(a);
  };
  let size = 0;
  units.forEach((x, j) => { const k = kindOf(U.load[x.i]); E.off[j] = size; E.inv[j] = 1 / k.step; E.ng[j] = k.ng; size += k.ng * width; });
  const tab = (E.tab = new Float64Array(size));
  units.forEach((x, j) => {
    const { ng, ws } = kindOf(U.load[x.i]), o = E.off[j], v = x.x;
    for (let m = 0; m < M; m++) {
      er[m] = Math.cos((2 * Math.PI * v[m]) / P);
      ei[m] = Math.sin((2 * Math.PI * v[m]) / P);
      cr[m] = 1;
      ci[m] = 0;
    }
    for (let g = 0; g < ng; g++) {
      const { from, to, w: wt } = ws[g];
      let s1 = 0, s2 = 0;
      for (let m = from; m < to; m++) { s1 += wt[m] * v[m]; s2 += wt[m] * v[m] * v[m]; }
      tab[o + g * width] = s1;
      tab[o + g * width + 1] = s2 - s1 * s1;
    }
    for (let k = 1; k <= K; k++) {
      turn(cr, ci, er, ei, M);
      for (let g = 0; g < ng; g++) {
        const s = ws[g], b = o + g * width + 2 * k;
        tab[b] = dot(s.w, cr, s.from, s.to);
        tab[b + 1] = dot(s.w, ci, s.from, s.to);
      }
    }
  });
}

function turn(cr, ci, er, ei, M) {
  for (let m = 0; m < M; m++) {
    const r = cr[m] * er[m] - ci[m] * ei[m];
    ci[m] = cr[m] * ei[m] + ci[m] * er[m];
    cr[m] = r;
  }
}

function dot(a, b, from, to) {
  let s = 0, t = 0, m = from;
  for (; m + 1 < to; m += 2) { s += a[m] * b[m]; t += a[m + 1] * b[m + 1]; }
  return m < to ? s + t + a[m] * b[m] : s + t;
}

/** My distinct line-ups, by first half: pairs from[f] .. from[f + 1] - 1 start with firsts[f], pair j ends with seconds[ps[j]]. */
function arrange(E) {
  const ids = [...new Set(E.rows.flatMap((r) => r.map(([id]) => id)))].sort((a, b) => E.pairs[a][0] - E.pairs[b][0] || E.pairs[a][1] - E.pairs[b][1]);
  E.pl = Int32Array.from(ids, (id) => E.pairs[id][0]);
  E.pr = Int32Array.from(ids, (id) => E.pairs[id][1]);
  E.firsts = Int32Array.from(new Set(E.pl));
  E.from = Int32Array.from([...E.firsts, -1], (l) => (l < 0 ? ids.length : E.pl.indexOf(l)));
  E.seconds = Int32Array.from(new Set(E.pr));
  E.ps = E.pr.map((r) => E.seconds.indexOf(r));
  E.nGame = Math.max(0, ...E.game) + 1;
  // each row's outcomes, as places in that order
  const at = new Map(ids.map((id, j) => [id, j]));
  E.rowFrom = new Int32Array(E.rows.length + 1);
  E.rows.forEach((r, v) => { E.rowFrom[v + 1] = E.rowFrom[v] + r.length; });
  E.rowPair = Int32Array.from(E.rows.flatMap((r) => r.map(([id]) => at.get(id))));
  E.rowW = Float64Array.from(E.rows.flatMap((r) => r.map(([, w]) => w)));
}

/** Per row of mine, the average of a over its outcomes, over n points. */
function byRow({ rowFrom, rowPair, rowW }, a, n) {
  const out = new Float64Array(rowFrom.length - 1);
  for (let v = 0; v < out.length; v++) {
    let s = 0;
    for (let j = rowFrom[v]; j < rowFrom[v + 1]; j++) s += rowW[j] * a[rowPair[j]];
    out[v] = s / n;
  }
  return out;
}

/**
 * Working arrays for K frequencies (at most the K of the tables) and J = 2K scores. Fourier sums repeat with period P, so
 * the curve they are up against, the chance that all others score more, would jump from 0 at the top of the range back
 * to 1 at the bottom, and jumps cost precision. No total lands in the top SPARE of the range, so there the curve is
 * free: it climbs back to 1 smoothly (wrap).
 */
function resolution(E, K) {
  const { T, P, lo } = E, J = 2 * K, H = J / 2, nNode = E.parent.length;
  const R = { K, J, unit: new Float64Array(E.units.length * J), node: new Float64Array(nNode * J), nm: new Float64Array(nNode), nv: new Float64Array(nNode),
    um: new Float64Array(E.units.length), uv: new Float64Array(E.units.length), cos: new Float64Array(K * H), sin: new Float64Array(K * H), over: new Float64Array(K),
    phi: new Float64Array(J), up: new Float64Array(T * J), pdf: new Float64Array(T * J), pre: new Float64Array((T + 1) * J), post: new Float64Array(J), line: new Float64Array(J), h: new Float64Array(J), wrap: new Float64Array(J), left: new Float64Array(J), right: new Float64Array(E.seconds.length * J) };
  for (let j = 0; j < J; j++) R.wrap[j] = ndtr(((j + 0.5) / J - (1 - SPARE / 2)) / (SPARE / 9));
  for (let k = 0; k < K; k++) {
    const a = (-2 * Math.PI * (k + 1) * lo) / P;
    R.node[2 * k] = Math.cos(a); // node 0 carries the shift of the range to start at 0
    R.node[2 * k + 1] = Math.sin(a);
    R.node[J + 2 * k] = 1;
    R.over[k] = 1 / (Math.PI * (k + 1));
    for (let j = 0; j < H; j++) {
      const b = (2 * Math.PI * (k + 1) * (j + 0.5)) / J;
      R.cos[j * K + k] = Math.cos(b);
      R.sin[j * K + k] = Math.sin(b);
    }
  }
  return R;
}

/** Every unit at its factor: six-point Lagrange interpolation in its table. */
function readUnits(E, R, eta) {
  const { tab, off, inv, ng, dim, width } = E, { J, unit, um, uv } = R, nu = off.length;
  for (let j = 0; j < nu; j++) {
    const x = Math.min(ng[j] - 1, Math.max(0, eta[dim[j]] * inv[j] + (ng[j] - 1) / 2)), i = Math.min(ng[j] - 6, Math.max(0, (x | 0) - 2));
    const s = x - i, s1 = s - 1, s2 = s - 2, s3 = s - 3, s4 = s - 4, s5 = s - 5;
    const w0 = (-s1 * s2 * s3 * s4 * s5) / 120, w1 = (s * s2 * s3 * s4 * s5) / 24, w2 = (-s * s1 * s3 * s4 * s5) / 12;
    const w3 = (s * s1 * s2 * s4 * s5) / 12, w4 = (-s * s1 * s2 * s3 * s5) / 24, w5 = (s * s1 * s2 * s3 * s4) / 120;
    const a = off[j] + i * width, b = a + width, c = b + width, d = c + width, e = d + width, f = e + width, o = j * J - 2;
    um[j] = w0 * tab[a] + w1 * tab[b] + w2 * tab[c] + w3 * tab[d] + w4 * tab[e] + w5 * tab[f];
    uv[j] = w0 * tab[a + 1] + w1 * tab[b + 1] + w2 * tab[c + 1] + w3 * tab[d + 1] + w4 * tab[e + 1] + w5 * tab[f + 1];
    for (let k = 2; k < J + 2; k++) unit[o + k] = w0 * tab[a + k] + w1 * tab[b + k] + w2 * tab[c + k] + w3 * tab[d + k] + w4 * tab[e + k] + w5 * tab[f + k];
  }
}

function multiply(E, R) {
  const { parent, last } = E, { J, unit, node, nm, nv, um, uv } = R, n = parent.length;
  for (let j = 2; j < n; j++) {
    const p = parent[j] * J, u = last[j] * J, o = j * J;
    nm[j] = nm[parent[j]] + um[last[j]];
    nv[j] = nv[parent[j]] + uv[last[j]];
    for (let k = 0; k < J; k += 4) { // two frequencies a turn (K is even)
      const a = node[p + k], b = node[p + k + 1], c = unit[u + k], d = unit[u + k + 1];
      const e = node[p + k + 2], f = node[p + k + 3], g = unit[u + k + 2], h = unit[u + k + 3];
      node[o + k] = a * c - b * d;
      node[o + k + 1] = a * d + b * c;
      node[o + k + 2] = e * g - f * h;
      node[o + k + 3] = e * h + f * g;
    }
  }
}

/** Each team's chance of scoring above the J scores (up) and of landing at each (pdf, times their spacing). */
function teamCurves(E, R) {
  const { T, teams, pairs, safe, lo, P } = E, { K, J, node, nm, phi, cos, sin, over, up, pdf } = R, H = J / 2;
  for (let t = 0; t < T; t++) {
    if (safe[t]) { // never the lowest (pdf stays 0)
      up.fill(1, t * J, t * J + J);
      continue;
    }
    phi.fill(0);
    let mean = 0;
    for (const [id, w] of teams[t]) {
      const l = pairs[id][0] * J, r = pairs[id][1] * J;
      mean += w * (nm[pairs[id][0]] + nm[pairs[id][1]]);
      for (let k = 0; k < J; k += 2) {
        const a = node[l + k], b = node[l + k + 1], c = node[r + k], d = node[r + k + 1];
        phi[k] += w * (a * c - b * d);
        phi[k + 1] += w * (a * d + b * c);
      }
    }
    const flat = 0.5 - (mean - lo) / P, o = t * J; // what the terms im / (pi k) add up to, over every k
    for (let j = 0; j < H; j++) { // scores j and J - 1 - j share cosines, and sines but for the sign
      let pc = 0, ps = 0, uc = 0, us = 0;
      const b = j * K;
      for (let k = 0; k < K; k++) {
        const re = phi[2 * k], im = phi[2 * k + 1], c = cos[b + k], s = sin[b + k], v = over[k];
        pc += re * c;
        ps += im * s;
        uc += im * v * c;
        us += re * v * s;
      }
      const x = (j + 0.5) / J, j1 = J - 1 - j;
      up[o + j] = 1 - x - flat + uc - us;
      up[o + j1] = x - flat + uc + us;
      pdf[o + j] = (1 + 2 * (pc + ps)) / J;
      pdf[o + j1] = (1 + 2 * (pc - ps)) / J;
    }
  }
}

/** Chop odds of every team, the lowest rival's curve and its transform. Returns H's constant term. */
function chopLine(E, R, me, chops, sumLine, sumMine) {
  const { T } = E, { K, J, up, pdf, pre, post, line, h, wrap, cos, sin } = R, H = J / 2;
  for (let j = 0; j < J; j++) pre[j] = post[j] = 1;
  for (let t = 0; t < T; t++) for (let j = 0; j < J; j++) pre[(t + 1) * J + j] = pre[t * J + j] * up[t * J + j];
  for (let t = T - 1; t >= 0; t--) {
    let s = 0;
    for (let j = 0; j < J; j++) {
      const all = pre[t * J + j] * post[j], rest = all + wrap[j] * (1 - all);
      if (t === me) {
        line[j] = rest;
        sumLine[j] += all;
      }
      s += rest * pdf[t * J + j];
      post[j] *= up[t * J + j];
    }
    chops[t] += s;
  }
  let h0 = 0;
  for (let j = 0; j < J; j++) {
    h0 += line[j] / J;
    sumMine[j] += up[me * J + j];
  }
  h.fill(0); // (real, -imaginary) * 2 / J, so that a lineup's odds are h0 + a plain dot product
  for (let j = 0; j < H; j++) {
    const a = ((line[j] + line[J - 1 - j]) * 2) / J, b = ((line[j] - line[J - 1 - j]) * 2) / J, o = j * K;
    for (let k = 0; k < K; k++) {
      h[2 * k] += a * cos[o + k];
      h[2 * k + 1] += b * sin[o + k];
    }
  }
  return h0;
}

/**
 * My line-ups' odds: the first halves take in h, then each pair is a dot product, four pairs of a first half at a time.
 * The second halves are copied side by side first, which the cache likes. Sums into p, s1, s2 by pair.
 */
function myOdds(E, R, h0, p, s1, s2) {
  const { firsts, from, seconds, ps, pl, pr } = E, { J, node, nm, nv, h, left, right } = R, nf = firsts.length;
  for (let s = 0; s < seconds.length; s++) {
    const o = s * J, q = seconds[s] * J;
    for (let k = 0; k < J; k++) right[o + k] = node[q + k];
  }
  for (let f = 0; f < nf; f++) {
    const o = firsts[f] * J, end = from[f + 1];
    for (let k = 0; k < J; k += 2) { // h = 2 conj(H), so Re(x y H) * 2 = Re(y) left[k] + Im(y) left[k + 1]
      const a = node[o + k], b = node[o + k + 1], c = h[k], d = h[k + 1];
      left[k] = a * c + b * d;
      left[k + 1] = a * d - b * c;
    }
    let j = from[f];
    for (; j + 3 < end; j += 4) {
      const r0 = ps[j] * J, r1 = ps[j + 1] * J, r2 = ps[j + 2] * J, r3 = ps[j + 3] * J;
      let a = h0, b = h0, c = h0, d = h0, a1 = 0, b1 = 0, c1 = 0, d1 = 0;
      for (let k = 0; k < J; k += 2) {
        const x = left[k], y = left[k + 1];
        a += x * right[r0 + k];
        b += x * right[r1 + k];
        c += x * right[r2 + k];
        d += x * right[r3 + k];
        a1 += y * right[r0 + k + 1];
        b1 += y * right[r1 + k + 1];
        c1 += y * right[r2 + k + 1];
        d1 += y * right[r3 + k + 1];
      }
      p[j] += a + a1;
      p[j + 1] += b + b1;
      p[j + 2] += c + c1;
      p[j + 3] += d + d1;
    }
    for (; j < end; j++) {
      const r = ps[j] * J;
      let a = h0;
      for (let k = 0; k < J; k++) a += left[k] * right[r + k];
      p[j] += a;
    }
  }
  for (let j = 0; j < pl.length; j++) {
    const m = nm[pl[j]] + nm[pr[j]];
    s1[j] += m;
    s2[j] += m * m + nv[pl[j]] + nv[pr[j]];
  }
}

/** One factor point: adds every quantity at eta to acc. */
function point(E, R, me, eta, acc) {
  readUnits(E, R, eta);
  multiply(E, R);
  teamCurves(E, R);
  const h0 = chopLine(E, R, me, acc.chops, acc.line, acc.mine);
  myOdds(E, R, h0, acc.p, acc.s1, acc.s2);
}

const newSums = (E, J) => ({ chops: new Float64Array(E.T), line: new Float64Array(J), mine: new Float64Array(J), p: new Float64Array(E.pl.length),
  s1: new Float64Array(E.pl.length), s2: new Float64Array(E.pl.length) });

/** Independent normals to correlated factors, in place. */
function toFactors(E, z, sum) {
  const { game, dc, ds } = E;
  sum.fill(0);
  for (let d = 0; d < z.length; d++) sum[game[d]] += z[d] = dc[d] * sum[game[d]] + ds[d] * z[d];
}

/** One shift of the lattice: POINTS factor points, added to acc. */
function shifted(E, R, me, rng, acc) {
  const nd = E.dims.length, z = new Float64Array(nd), sum = new Float64Array(E.nGame), shift = z.map(() => rng.random());
  for (let i = 0; i < POINTS; i++) {
    for (let d = 0; d < nd; d++) {
      let x = d < GEN.length ? (i * GEN[d]) / POINTS + shift[d] : rng.random();
      x = Math.abs(2 * (x - Math.floor(x)) - 1); // the tent
      z[d] = ndtri0(Math.min(1 - 1e-12, Math.max(1e-12, x)));
    }
    toFactors(E, z, sum);
    point(E, R, me, z, acc);
  }
  return acc;
}

/**
 * Tables, and the smallest K whose odds match a finer one's to TOL on a few random points: the working arrays of both,
 * [R, finer]. Null if K_MAX isn't enough.
 */
function resolve(E, me, seed) {
  const nd = E.dims.length, z = new Float64Array(nd), sum = new Float64Array(E.nGame);
  for (let fine = K_MIN; fine <= K_MAX; fine *= 2) {
    tabulate(E, fine);
    const tries = [14, 16, 20, 24].map((x) => ({ R: resolution(E, (x * fine) / 32), off: null })), F = resolution(E, fine);
    for (let i = 0; i < PILOT; i++) {
      const rng = new Rng(seed, 1e6 + i);
      for (let d = 0; d < nd; d++) z[d] = rng.normal();
      toFactors(E, z, sum);
      const want = newSums(E, F.J);
      point(E, F, me, z, want);
      const wantP = byRow(E, want.p, 1);
      for (const t of tries) {
        const got = newSums(E, t.R.J);
        point(E, t.R, me, z, got);
        const p = byRow(E, got.p, 1);
        t.off ??= [new Float64Array(E.T), new Float64Array(p.length)];
        got.chops.forEach((x, k) => { t.off[0][k] += Math.abs(x - want.chops[k]) / PILOT; });
        p.forEach((x, k) => { t.off[1][k] += Math.abs(x - wantP[k]) / PILOT; });
      }
    }
    const off = tries.map((t) => Math.max(...t.off[0], ...t.off[1])), ok = off.findIndex((x) => x < TOL);
    if (ok >= 0) return [tries[ok].R, F];
    if (fine > K_MIN && off[3] > 5 * TOL) return null; // not converging: some totals are lumps, and stay so at any K
  }
  return null;
}

/**
 * This week's odds: {chops: every team's chance of the lowest score, with my lineup being row me_t of rows; p, mean, sd:
 * per row of mine, its chance of landing below every rival, and its score; lineHist, myHist: the lowest rival's and my
 * score by half points, as week0Chunk counts them (with curves); se, seRow: the standard errors of chops and p; points: how many
 * factor points it took; K}, or null when the week is too lumpy for it and has to be simulated.
 */
export function thisWeek(U, week, { seed = 1, target = TARGET_SE, curves = true } = {}) {
  const { T, me_t: me } = week, E = T > 1 ? prepare(U, week) : null; // nobody left to play: week0Chunk knows what to say
  if (!E) return null;
  arrange(E);
  const found = resolve(E, me, seed);
  if (!found) return null;
  const [R, fine] = found, V = E.rows.length, tot = newSums(E, R.J), chops = [], ps = []; // per shift
  const se = (list, n) => Float64Array.from({ length: n }, (_, i) => {
    const m = list.reduce((s, x) => s + x[i], 0) / list.length;
    return Math.sqrt(list.reduce((s, x) => s + (x[i] - m) ** 2, 0) / (list.length * (list.length - 1)));
  });
  for (let r = 0; r < SHIFTS[1] && (r < SHIFTS[0] || Math.max(...se(chops, T)) > target); r++) {
    const acc = shifted(E, R, me, new Rng(seed, r), newSums(E, R.J));
    for (const k of Object.keys(tot)) acc[k].forEach((x, j) => { tot[k][j] += x; });
    chops.push(acc.chops.map((x) => x / POINTS));
    ps.push(byRow(E, acc.p, POINTS));
  }
  const N = chops.length * POINTS, mean = byRow(E, tot.s1, N), m2 = byRow(E, tot.s2, N);
  const clip = (x) => Math.min(1, Math.max(0, x)); // a sure thing can come out a hair outside, up to TOL ("-0.0%")
  tot.chops = tot.chops.map((x) => Math.max(0, x));
  const all = tot.chops.reduce((a, b) => a + b); // N, to within TOL: someone is chopped
  // the score curves want more scores than the odds do: once more over one shift, at the finer resolution
  const cur = curves ? shifted(E, fine, me, new Rng(seed, 0), newSums(E, fine.J)) : null, hist = (a) => (cur ? histogram(E, a.map((x) => x / POINTS)) : null);
  return { chops: tot.chops.map((x) => x / all), p: byRow(E, tot.p, N).map(clip), mean, sd: m2.map((x, v) => Math.sqrt(Math.max(x - mean[v] ** 2, 0))),
    se: se(chops, T), seRow: se(ps, V), lineHist: hist(cur?.line), myHist: hist(cur?.mine), points: N, K: R.K };
}

/** Chances by half point (bins 0 .. 399, the last one open) from the chance of scoring above each of J midpoints. */
function histogram({ lo, P }, up) {
  const J = up.length, K = J / 2, re = new Float64Array(K), im = new Float64Array(K);
  // up less the straight line from 1 to 0 is smooth and periodic, so its Fourier series gives it in between
  for (let k = 0; k < K; k++)
    for (let j = 0; j < J; j++) {
      const a = (2 * Math.PI * (k + 1) * (j + 0.5)) / J, x = up[j] - (1 - (j + 0.5) / J);
      re[k] += (2 / J) * x * Math.cos(a);
      im[k] += (2 / J) * x * Math.sin(a);
    }
  let c0 = 0;
  for (let j = 0; j < J; j++) c0 += (up[j] - (1 - (j + 0.5) / J)) / J;
  const below = (s) => {
    const x = (s - lo) / P;
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    let v = 1 - x + c0;
    for (let k = 0; k < K; k++) v += re[k] * Math.cos(2 * Math.PI * (k + 1) * x) + im[k] * Math.sin(2 * Math.PI * (k + 1) * x);
    return Math.min(1, Math.max(0, 1 - v));
  };
  const c = Float64Array.from({ length: 400 }, (_, b) => (b === 399 ? 1 : below((b + 1) / 2)));
  return c.map((x, b) => x - (b ? c[b - 1] : 0));
}
