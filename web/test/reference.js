// Drawn versions of what the web app works out.
/**
 * Draws of the highest rival bid, as auction.py's top_rival_bids makes them (the web app used to as well; it now
 * works the distribution out exactly, see auction.js's topRivalCdf). caps: Map rid -> the most he would bid, gains: Map rid -> gain.
 */
export function topRivalBidsMC(bm, caps, gains, rank, rng, n) {
  const top = new Float64Array(n);
  for (const [rid, cap] of caps) {
    if (cap <= 0) continue;
    const g = gains.get(rid), q = bm.p_bid(rid, g, rank), m = bm.mu(rid, g, cap, rank), sigma = bm.sigma;
    for (let i = 0; i < n; i++) {
      const bids = rng.random() < q, z = rng.normal();
      if (bids) top[i] = Math.max(top[i], Math.min(Math.round(Math.exp(m + sigma * z)), cap));
    }
  }
  return top;
}
