// My bidding rule: what to bid on everyone in an auction, worked out for this league at the start of a run.
//
// On a player who adds V to my log win chance, with $B in hand and M(b) = what $b left is worth in the auctions still to
// come (in the same unit), I bid
//   b* = argmax_b  win(b) * [V - (M(B) - M(B - b))]
// where win(b) is the exact chance that b beats every rival (auction.js's bid model). The parts, all from pilot seasons:
//   gain     what x more points are worth in week w: how much they raise log P(I beat the lowest rival)   pointWorth
//   H        whom he would start over by then: today's weakest starter, or a better one bought since       lineupH
//   V        = sum over the weeks left of gain(w, E max(0, his projection - that starter's))              (dynamic.js)
//   M        by backward induction over the auctions the pilots saw, bidding the best response in each     planMoney
// Nothing here is tuned. This file is plain arithmetic: run.js calls it between pilots, and the engine that plays the
// seasons (dynamic.js) follows the rule in every auction.
import { POS } from "./league.js";

/** The bids a best response chooses from: every dollar to $10, then steps of about 7% (being 3% off costs next to nothing). */
export const LADDER = [0];
for (let b = 1; b <= 2000; b = b < 10 ? b + 1 : Math.max(b + 1, Math.round(b * 1.07))) LADDER.push(b);

const P_MAX = 40; // points: a week can't be told apart beyond this many more
export const N_POINTS = P_MAX + 1;

/**
 * What more points are worth: gain[w * N_POINTS + x] = ln P(I'm through week w with x more points) - ln P(I am). It bends: the first
 * points help most, and a week I'd get through nine times in ten has ln(1/0.9) to give, however many I add. margins[w]: my
 * score less the lowest rival's in each pilot season I was still in, as [margin, weight, ...].
 */
export function pointWorth(margins) {
  const gain = new Float64Array(margins.length * N_POINTS);
  margins.forEach((m, w) => {
    const more = new Float64Array(N_POINTS + 1); // more[x]: the seasons that x more points win and x - 1 don't
    let win = 0, n = 0;
    for (let k = 0; k < m.length; k += 2) {
      if (m[k] >= 0) win += m[k + 1];
      else more[Math.min(N_POINTS, Math.max(1, Math.ceil(-m[k])))] += m[k + 1];
      n += m[k + 1];
    }
    if (!(n > 0)) return;
    win = Math.max(win, n * 1e-3);
    for (let x = 1, now = win; x < N_POINTS; x++) gain[w * N_POINTS + x] = Math.log((now += more[x]) / win);
  });
  return gain;
}

/** gain at (w, x more points), linear in between. */
export function worthOf(gain, w, x) {
  const y = Math.min(x, P_MAX - 1e-9), k = y | 0, at = w * N_POINTS + k;
  return gain[at] + (y - k) * (gain[at + 1] - gain[at]);
}

const H_STEP = 4, H_MAX = 40, NH = H_STEP * H_MAX + 1; // H by quarter points, up to 40

/**
 * H[w][P][x] = integral from 0 to x of P(the weakest starter a position-P player could replace in week w <= y) dy, so that
 * E max(0, x - max(a, that starter)) = H(x) - H(a). weak[w]: those starters' projections by season, as [QB, RB, WR, TE, weight, ...].
 */
export function lineupH(weak) {
  const nP = POS.length, H = new Float64Array(weak.length * nP * NH);
  weak.forEach((xs, w) => {
    for (let P = 0; P < nP; P++) {
      const at = (w * nP + P) * NH, share = new Float64Array(NH + 1);
      let n = 0;
      for (let k = 0; k < xs.length; k += nP + 1) {
        share[Math.min(NH, Math.max(0, Math.ceil(xs[k + P] * H_STEP)))] += xs[k + nP];
        n += xs[k + nP];
      }
      let below = n > 0 ? share[0] / n : 1;
      for (let k = 1; k < NH; k++) {
        const prev = below;
        if (n > 0) below += share[k] / n;
        H[at + k] = H[at + k - 1] + (prev + below) / 2 / H_STEP;
      }
    }
  });
  return H;
}

/** H at (w, P, x), linear in between. */
export function hAt(H, w, P, x) {
  const at = (w * POS.length + P) * NH, y = Math.min(x, H_MAX - 1e-9) * H_STEP, k = y | 0;
  return H[at + k] + (y - k) * (H[at + k + 1] - H[at + k]);
}

/**
 * The money curve: M[a * (B + 1) + b] = what $b left after the a-th auction is worth. auctions: what the pilots saw,
 * [{ai, w: weight, items: [{v, free, win, sure}]}] with ai the auction's number, and per player who adds something, best
 * first: v his worth, free the chance I get him at $0 if I don't bid, win[l] the chance LADDER[l] beats every rival, sure
 * the price no rival can match. In each auction a win pays v and leaves the bid less for the players after him:
 *   J(b) = J'(b) + max(free * v, max over bids x of win(x) * (v + J'(b - x) - J'(b))),  J' = J of the players after him.
 * With $300 or more, money is priced at 200 levels, every dollar to $100 (the first ones matter most) and 100 even steps
 * from there, straight in between: the work doesn't grow with a league's FAAB. Bids are in whole dollars all the same.
 */
export function planMoney(auctions, nAuctions, B) {
  const every = B < 300, step = every ? 1 : (B - 100) / 100, N = every ? B + 1 : 201, M = new Float64Array(nAuctions * N); // after the last auction money is worth nothing
  const dollars = (k) => (k <= 100 || every ? k : 100 + (k - 100) * step), level = (b) => (b <= 100 || every ? b : 100 + (b - 100) / step); // level(dollars(k)) = k
  // paying LADDER[l] at level k leaves level DOWN + PART (a whole number and the rest), at k * NL + l
  const NL = LADDER.length, DOWN = new Int32Array(N * NL).fill(-1), PART = new Float64Array(N * NL);
  for (let k = 0; k < N; k++) for (let l = 1; l < NL && LADDER[l] <= dollars(k); l++) {
    const y = level(dollars(k) - LADDER[l]), at = Math.min(Math.floor(y), N - 2);
    DOWN[k * NL + l] = at;
    PART[k * NL + l] = y - at;
  }
  const by = Array.from({ length: nAuctions }, () => []);
  for (const x of auctions) by[x.ai].push(x);
  for (let a = nAuctions - 1; a > 0; a--) { // the auctions numbered a give what money is worth after a - 1
    const next = M.subarray(a * N, (a + 1) * N), out = M.subarray((a - 1) * N, a * N);
    let J = new Float64Array(N), K = new Float64Array(N), n = 0;
    for (const { w, items } of by[a]) {
      J.set(next);
      for (let q = items.length - 1; q >= 0; q--) {
        const { v, free, win, sure } = items[q];
        for (let k = 0; k < N; k++) {
          const j0 = J[k], o = k * NL;
          let best = free * v;
          for (let l = 1; l < win.length && DOWN[o + l] >= 0 && LADDER[l] < sure; l++) {
            const at = DOWN[o + l], gain = v + J[at] + PART[o + l] * (J[at + 1] - J[at]) - j0;
            if (gain <= 0) break;
            best = Math.max(best, win[l] * gain);
          }
          if (sure <= dollars(k)) {
            const y = level(dollars(k) - sure), at = Math.min(Math.floor(y), N - 2);
            best = Math.max(best, v + J[at] + (y - at) * (J[at + 1] - J[at]) - j0);
          }
          K[k] = j0 + best;
        }
        [J, K] = [K, J];
      }
      for (let k = 0; k < N; k++) out[k] += w * J[k];
      n += w;
    }
    if (n > 0) for (let k = 0; k < N; k++) out[k] /= n;
    else out.set(next);
  }
  if (every) return M;
  return Float64Array.from({ length: nAuctions * (B + 1) }, (_, i) => {
    const y = level(i % (B + 1)), at = Math.min(Math.floor(y), N - 2), o = Math.floor(i / (B + 1)) * N + at;
    return M[o] + (y - at) * (M[o + 1] - M[o]);
  });
}
