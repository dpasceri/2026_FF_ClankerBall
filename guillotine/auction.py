"""Rival FAAB bid model, fit from every bid this league has placed on chopped players (winning and losing).

At each waiver run that sells a chopped roster, for each alive manager j with FAAB left and each player i of
that roster, compute
    gain_ji = average weekly lineup points j gains by adding i over the next 4 weeks
            = mean_w max(0, proj_iw - weakest starter i could replace in j's lineup)
    rank_i  = where i stands in that roster by gain, averaged over the managers with FAAB left (ties share a rank)
    cap_j   = the most j would ever bid: j's budget, or $1 more than the richest other team has left
and fit a hurdle model
    P(bid > 0)          = logistic(a0 + a1 * log(1 + gain) + a2 * log(rank) + v_j)
    log(bid) | bid > 0  = b0 + b1 * gain + b2 * log(cap_j) + b3 * log(rank) + u_j + e,  e ~ N(0, s^2),  bids cut off at cap_j
v_j (how often j bids) and u_j (how hard j bids) are manager effects shrunk toward 0 by N(0, SD_OFTEN^2) and
N(0, SD_HARD^2) priors; both sds are maximum likelihood estimates over two seasons.

Why these terms: managers go after the best names on the roster first, so the same lineup gain draws fewer and lower
bids further down the list. Everyone's remaining FAAB is public, and none of the 427 bids in two seasons of a 17-team
$200 league went over cap_j, while the richest team often bid exactly that. There is no week trend: prices fall late in
a season because budgets do, which cap_j carries.

PRIOR is this model fit on those two seasons. It starts every league off, in units of its starting FAAB (a $1000
league bids 5x the dollars), and counts as PRIOR["bids"] bids next to the league's own.
"""
from common import *  # noqa: F401,F403
from common import League, POS, best_lineup, eligible, np

HORIZON = 4
MIN_BIDS = 20  # under this many bids the sheet says the numbers are mostly the prior's
SD_OFTEN, SD_HARD = 1.0, 0.37
# info_a, info_b: the information (X'WX, X'X) in "bids" of the prior's bids and the chances that came with them
PRIOR = {"a": [-1.944, 0.853, -0.887], "beta": [0.6127, 0.05411, 0.5028, -0.575], "sigma": 0.9845, "budget": 200, "bids": 50,
         "info_a": [[33.04, 45.69, 41.26], [45.69, 83.16, 41.86], [41.26, 41.86, 73.22]],
         "info_b": [[50.0, 254.3, 226.1, 50.66],
                    [254.3, 2044.0, 1183.0, 153.1],
                    [226.1, 1183.0, 1073.0, 228.7],
                    [50.66, 153.1, 228.7, 81.12]]}


def bid_caps(budgets):
    """The most each team would bid, given every alive team's FAAB: its own, or $1 more than the richest other team has."""
    return {r: min(b, max((x for q, x in budgets.items() if q != r), default=0) + 1) for r, b in budgets.items()}


def pool_ranks(v):
    """Ranks from the highest value (1) down; equal values share the average of their ranks."""
    return [sum(y > x for y in v) + (sum(y == x for y in v) + 1) / 2 for x in v]


def _minelig(lg, roster, w, val=None):
    val = val or (lambda p: lg.proj_pts(p, w))
    lu = best_lineup(lg.slots, [(val(p), p, lg.pos(p)) for p in roster])
    out = {}
    for P in POS:
        v = [val(p) if p else 0.0 for s, p in lu if eligible(s, P)]
        out[P] = min(v) if v else np.inf
    return out


def gain(lg, roster, pid, w0, w1, cache=None):
    """Avg weekly lineup gain from adding pid to roster over weeks w0..w1."""
    weeks = [w for w in range(w0, min(w1, lg.final_week) + 1)]
    if not weeks:
        return 0.0
    tot = 0.0
    for w in weeks:
        key = (id(roster), w)
        if cache is not None and key in cache:
            me = cache[key]
        else:
            me = _minelig(lg, roster, w)
            if cache is not None:
                cache[key] = me
        tot += max(0.0, lg.proj_pts(pid, w) - me[lg.pos(pid)])
    return tot / len(weeks)


def _rosters_at(lg, log, time):
    """Every roster just before `time`: today's, with each completed transaction since then rolled back."""
    ros = {rid: set(r.get("players") or []) for rid, r in lg.rosters.items()}
    for t in reversed(log):
        if t["status_updated"] < time:
            break
        for p, rid in (t.get("adds") or {}).items():
            ros[rid].discard(p)
        for p, rid in (t.get("drops") or {}).items():
            ros[rid].add(p)
    return ros


def _budgets_at(lg, log, time):
    left = {rid: lg.budget for rid in lg.rosters}
    for t in log:
        if t["status_updated"] >= time:
            break
        if t["type"] == "waiver":
            left[t["roster_ids"][0]] -= t["settings"]["waiver_bid"]
        elif t["type"] == "trade":
            for wb in t.get("waiver_budget") or []:
                left[wb["sender"]] -= wb["amount"]
                left[wb["receiver"]] += wb["amount"]
    return left


def bid_history(lg):
    """One row per chopped roster's auction, manager with FAAB left and player on offer, as things stood just before it."""
    every = [t for w in sorted(lg.tx) for t in lg.tx[w]]
    log = sorted((t for t in every if t["status"] == "complete"), key=lambda t: t["status_updated"])
    chops = [(w, t) for w in sorted(lg.tx) for t in lg.tx[w] if t["type"] == "chopped"]
    runs = {}
    for t in every:
        if t["type"] == "waiver":
            runs.setdefault(t["status_updated"], []).append(t)
    rows, dead = [], set()
    for k, (leg, chop) in enumerate(chops):
        out, start = chop["roster_ids"][0], chop["status_updated"]
        end = chops[k + 1][1]["status_updated"] if k + 1 < len(chops) else np.inf
        dead.add(out)
        pool = [p for p in (chop.get("drops") or _rosters_at(lg, log, start)[out]) if lg.pos(p) in POS]
        # the run that sold his roster: the first one after the chop with a claim on one of his players
        run = min((r for r, cl in runs.items() if start < r < end and any(p in pool for t in cl for p in t["adds"] or {})), default=None)
        if run is None:
            continue
        bids = {}
        for t in runs[run]:
            for p in t["adds"] or {}:
                bids[t["roster_ids"][0], p] = max(bids.get((t["roster_ids"][0], p), 0), t["settings"]["waiver_bid"])
        ros, left = _rosters_at(lg, log, run), _budgets_at(lg, log, run)
        budgets = {rid: left[rid] for rid in sorted(ros) if ros[rid] and rid not in dead}
        caps, cache = bid_caps(budgets), {}
        bidders = {rid: sorted(ros[rid]) for rid, b in budgets.items() if b > 0}
        gains = {rid: [gain(lg, r, p, leg + 1, leg + HORIZON, cache) for p in pool] for rid, r in bidders.items()}
        rank = pool_ranks([sum(g) for g in zip(*gains.values())])
        for rid, g in gains.items():
            for j, p in enumerate(pool):
                rows.append({"leg": leg, "run": run, "rid": rid, "pid": p, "budget": budgets[rid], "cap": caps[rid], "gain": g[j],
                             "rank": rank[j], "bid": bids.get((rid, p))})
    return rows


class BidModel:
    def __init__(self, lg):
        self.lg = lg
        rows = self.rows = bid_history(lg)
        self.ref = PRIOR["budget"] / lg.budget  # this league's dollars -> the prior's
        self.shift = -float(np.log(self.ref))
        rids = sorted({r["rid"] for r in rows})
        ri = {rid: k for k, rid in enumerate(rids)}
        R = np.array([ri[r["rid"]] for r in rows], int)
        n, m = len(rows), len(rids)
        y = np.array([1.0 if (r["bid"] or 0) > 0 else 0.0 for r in rows])
        self.n_bids = {rid: int(y[R == ri[rid]].sum()) for rid in rids}
        self.n_offered = {rid: int((R == ri[rid]).sum()) for rid in rids}
        self.prior = y.sum() < MIN_BIDS

        # how often: logistic regression with Gaussian priors (convex), by Newton's method with step halving
        M = np.zeros((n, 3 + m))
        M[:, 0], M[:, 1], M[:, 2] = 1.0, np.log1p([r["gain"] for r in rows]), np.log([r["rank"] for r in rows])
        M[np.arange(n), 3 + R] = 1.0
        prec = np.diag(np.r_[0.0, 0.0, 0.0, np.full(m, SD_OFTEN ** -2.0)])
        prec[:3, :3] = PRIOR["info_a"]
        th0 = np.r_[PRIOR["a"], np.zeros(m)]

        def nll(th):
            eta = M @ th
            return np.sum(np.logaddexp(0, eta) - y * eta) + 0.5 * (th - th0) @ prec @ (th - th0)

        th, f = th0, nll(th0)
        for _ in range(100):
            q = 1 / (1 + np.exp(-(M @ th)))
            step = np.linalg.solve((M * (q * (1 - q))[:, None]).T @ M + prec, M.T @ (q - y) + prec @ (th - th0))
            t = 1.0
            while (fn := nll(th - t * step)) > f and t > 1e-10:
                t /= 2
            th, done, f = th - t * step, f - fn < 1e-12 * (1 + abs(f)), fn
            if done:
                break
        self.a = th[:3]
        self.v = {rid: float(th[3 + ri[rid]]) for rid in rids}

        # how much: least squares with the prior as extra data, then each manager's mean residual, shrunk
        pos = [r for r in rows if (r["bid"] or 0) > 0]
        k0, info = PRIOR["bids"], np.array(PRIOR["info_b"])
        X = np.array([[1.0, r["gain"], np.log(max(r["cap"] * self.ref, 1)), np.log(r["rank"])] for r in pos]).reshape(-1, 4)
        Y = np.array([np.log(min(r["bid"], r["cap"]) * self.ref) for r in pos])
        self.beta = np.linalg.solve(X.T @ X + info, X.T @ Y + info @ PRIOR["beta"])
        res = Y - X @ self.beta
        s2 = (res @ res + k0 * PRIOR["sigma"] ** 2) / (len(pos) + k0)
        prid = np.array([r["rid"] for r in pos], int)
        self.u = {rid: float(res[prid == rid].sum() / ((prid == rid).sum() + s2 / SD_HARD ** 2)) for rid in sorted(set(prid.tolist()))}
        self.sigma = float(np.sqrt(s2))
        self.r2 = float("nan") if self.prior else float(1 - res @ res / len(pos) / Y.var())

    def p_bid(self, rid, g, rank):
        return 1 / (1 + np.exp(-(self.a[0] + self.a[1] * np.log1p(g) + self.a[2] * np.log(rank) + self.v.get(rid, 0.0))))

    def mu(self, rid, g, cap, rank):
        return (self.beta[0] + self.shift + self.beta[1] * g + self.beta[2] * np.log(max(cap * self.ref, 1))
                + self.beta[3] * np.log(rank) + self.u.get(rid, 0.0))

    def median_bid(self, rid, g, cap, rank):
        return min(float(np.exp(self.mu(rid, g, cap, rank))), cap)

    def sample(self, rid, g, cap, rank, rng, size):
        """Rival bids in whole dollars (0 = no bid)."""
        if cap <= 0:
            return np.zeros(size)
        bid = rng.random(size) < self.p_bid(rid, g, rank)
        amt = np.minimum(np.round(np.exp(self.mu(rid, g, cap, rank) + self.sigma * rng.standard_normal(size))), cap)
        return np.where(bid, amt, 0.0)

    def summary(self):
        return {
            "participation": {k: round(float(x), 3) for k, x in zip(("a0", "a_log1p_gain", "a_log_rank"), self.a)},
            "size": {k: round(float(x), 3) for k, x in zip(("b0", "b_gain", "b_log_cap", "b_log_rank"), self.beta)}
            | {"sigma": round(self.sigma, 3), "r2": round(self.r2, 3)},
            "n_rows": len(self.rows), "n_bids": int(sum(1 for r in self.rows if (r["bid"] or 0) > 0)),
            "prior": bool(self.prior),
        }


def faab_history(lg):
    """League FAAB by completed week: spent on claims, burned (chopped team's unspent budget), left with alive teams.

    linear_left is the pace where every team spends its budget evenly over the season's auctions
    (one per chop, total_rosters - 2 of them): after k chops, (N - k) teams x B x (1 - k / (N - 2)).
    """
    N, B = lg.league["total_rosters"], lg.budget
    n_auctions = N - 2
    spent, dead, rows = {}, set(), []
    for leg in range(1, lg.leg + 1):
        tx = sorted(lg.tx[leg], key=lambda t: t["status_updated"])
        if not any(t["type"] == "chopped" for t in tx):
            continue  # week still in progress
        leg_spend, burned, top, buyers = 0, 0, 0, set()
        for t in tx:
            r = t["roster_ids"][0] if t.get("roster_ids") else None
            if t["type"] == "waiver" and t["status"] == "complete":
                b = t["settings"]["waiver_bid"]
                spent[r] = spent.get(r, 0) + b
                leg_spend += b
                top = max(top, b)
                if b > 0:
                    buyers.add(r)
            elif t["type"] == "trade" and t["status"] == "complete":
                for wb in t.get("waiver_budget") or []:  # FAAB can ride along in trades
                    spent[wb["sender"]] = spent.get(wb["sender"], 0) + wb["amount"]
                    spent[wb["receiver"]] = spent.get(wb["receiver"], 0) - wb["amount"]
            elif t["type"] == "chopped":
                burned += B - spent.get(r, 0)
                dead.add(r)
        k = len(dead)
        rows.append({"leg": leg, "spent": leg_spend, "burned": burned, "top_price": top, "buyers": len(buyers),
                     "alive": N - k, "left": sum(B - spent.get(r, 0) for r in lg.rosters if r not in dead),
                     "linear_left": round((N - k) * B * max(0.0, 1 - k / n_auctions), 1)})
    return rows


def top_rival_bids(bm, caps, gains, rank, rng, n=200000):
    """Draws of the highest rival bid on the player ranked `rank` in the pool. caps: {rid: the most he would bid}, gains: {rid: gain}."""
    top = np.zeros(n)
    for rid, cap in caps.items():
        top = np.maximum(top, bm.sample(rid, gains[rid], cap, rank, rng, n))
    return top


def p_win_curve(top, max_bid):
    """P(my bid b beats the top rival bid) for b = 0..max_bid. Ties count half (waiver order)."""
    n = len(top)
    cnt = np.bincount(top.astype(int), minlength=max_bid + 2)
    lt = np.concatenate([[0], np.cumsum(cnt)])[: max_bid + 1] / n
    pw = lt + 0.5 * cnt[: max_bid + 1] / n
    pw[0] = 0.0  # a $0 claim never beats a real bid, and only wins uncontested players
    return pw


def price_backtest(lg, bm, seed=5):
    """Model's top-rival-bid distribution vs the price that actually cleared, per contested player."""
    rng = np.random.default_rng(seed)
    out = []
    by_run = {}
    for r in bm.rows:
        by_run.setdefault((r["run"], r["pid"]), []).append(r)
    for (run, pid), rs in by_run.items():
        bids = [r for r in rs if (r["bid"] or 0) > 0]
        if not bids or max(r["bid"] for r in bids) < 15 * lg.budget / 200:  # contested: $15+ in a $200 league
            continue
        top = top_rival_bids(bm, {r["rid"]: r["cap"] for r in rs}, {r["rid"]: r["gain"] for r in rs}, rs[0]["rank"], rng, 40000)
        actual = max(r["bid"] for r in bids)
        out.append({"leg": rs[0]["leg"], "player": lg.label(pid), "actual": actual,
                    "p10": float(np.quantile(top, 0.1)), "median": float(np.median(top)), "p90": float(np.quantile(top, 0.9)),
                    "pct_rank": float((top < actual).mean() + 0.5 * (top == actual).mean())})
    return sorted(out, key=lambda r: (r["leg"], -r["actual"]))


if __name__ == "__main__":
    lg = League()
    bm = BidModel(lg)
    print(json.dumps(bm.summary(), indent=1))
    for rid in sorted(bm.v, key=lambda r: -bm.v[r]):
        print(f"  {lg.owner(rid):18s} bids-often {bm.v[rid]:+.2f}  bids-hard {bm.u.get(rid, 0):+.2f}  "
              f"({bm.n_bids[rid]} bids / {bm.n_offered[rid]} chances)  faab now {lg.faab(rid)}")
    bt = price_backtest(lg, bm)
    for r in bt:
        print(f"  leg {r['leg']} {r['player']:34s} cleared ${r['actual']:3d}  model p10/med/p90 {r['p10']:5.0f} {r['median']:5.0f} {r['p90']:5.0f}  pct {r['pct_rank']:.2f}")
    print("mean PIT", np.mean([r['pct_rank'] for r in bt]).round(3), " share inside p10-p90", np.mean([r['p10'] <= r['actual'] <= r['p90'] for r in bt]).round(3))
