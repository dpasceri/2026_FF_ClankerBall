# Fantasy 2026

Fantasy football tools for [Sleeper](https://sleeper.com) leagues.

**[dpasceri.github.io/2026_FF_ClankerBall](https://dpasceri.github.io/2026_FF_ClankerBall/)**: paste a Sleeper league ID, pick your team, hit run. Monte Carlo sims of the rest of a guillotine league's season, run in your browser on all your cores: who gets chopped, what lineup to start, which free agents matter and what to bid in each FAAB auction. A full-precision run takes 4 to 5 s on a desktop and about 7 s on three cores.

When a week is all but decided early (a rival 95% or more likely to be chopped with games still to play), the sheet offers a peek at next week: it treats that team as chopped, so you get next week's chop odds and lineup, and bid advice for that one roster's auction.

Supported: guillotine leagues with FAAB waivers and QB / RB / WR / TE / FLEX slots. Not supported: kicker and defense slots, superflex and 2-QB, IDP, best ball.

What's here:

- **Web app** (`web/`): the simulator in plain JavaScript, served as a static site.
- **Guillotine simulator in Python** (`guillotine/`): the original, plus a backtest bench for model research.
- **Trade tools** (top level): a deterministic trade calculator and a brute-force search for win-win trades.

## How the sims work

Each player's weekly score comes from distributions fit to projected-vs-actual history in the league's own scoring, correlated by NFL team and game (a Gaussian copula). Every manager plays the lineup they'd set from projections, the lowest alive team is chopped, and the chopped roster is auctioned. Whoever nobody pays for is free to pick up.

- **This week is worked out, not simulated.** Given how each NFL game and team does, players' scores are independent, so every lineup's total has an exact distribution (`week.js`, by Fourier transform). Only the average over the games is sampled, on a lattice. Every legal lineup gets its chop odds to about 0.003 points, for a twentieth of the work of the sims it replaced. Late in a week under way, when a team's total hangs on one player, it goes back to plain sims.
- **The rest of the season is simulated with every auction in it** (`dynamic.js`). My chance of surviving each week is carried along a season as a weight, so no season ends early, and options are compared on the same seasons with the same rival bids. A season is worth 14 or more plain ones per unit of CPU. Each run measures its own error and draws more seasons if it falls short.
- **Rival bids** (`auction.js`) come from a model fit to the league's own FAAB history, starting from two seasons of a 17-team league. Nobody bids more than $1 over what the richest other team has left, and the best names on a chopped roster draw the money.
- **My bids** (`rule.js`) come from a rule planned for the league at the start of a run: bid *b* to maximize win(*b*) × [what he's worth − what the money would still buy later]. It bids on a whole roster at once and has no tuned constants.
- **Free agents** are tried as moves, "add X, drop Y", with the auctions played out.

What has been checked against real seasons, and what hasn't, is in [`guillotine/bench/RESULTS.md`](guillotine/bench/RESULTS.md). In short: this week's chop odds are well calibrated, the bid model predicts prices better than the one before it, and the bidding rule's edge over a sensible fixed style is so far only shown in simulation.

## Web app

```bash
python3 -m http.server 8790 --directory web     # then open http://localhost:8790
cd web && node --test test/*.test.js            # tests (Node 22+)
```

No build step and no dependencies: plain ES modules, one Web Worker per core the browser reports, less one for the page and at most 10 (Safari reports 4 for anything under 8 cores, so an iPhone gets 3). Add `?cores=N` to the URL to set the number of workers and time one count against another: the sheet's top bar shows the sim time and the count, and the numbers on the sheet are the same on any count. The browser pulls league data, projections and stats straight from Sleeper's public API and caches last season's files in IndexedDB.

It began as a port of the Python version and has moved past it: the exact weekly odds, the bidding rule, $0 pickups and add/drop moves exist only here. The tests hold every shortcut to a plain version of itself: the fast auction engine against a plain one that plays seasons one at a time (`test/reference-dynamic.js`), and the weekly odds against plain sims.

Pushing to `main` runs the tests, stamps every file link with the commit (so browsers never mix cached old files with new ones) and deploys to GitHub Pages.

## Guillotine simulator (Python)

```bash
python3 -m venv guillotine/.venv
guillotine/.venv/bin/pip install -r requirements.txt
cp config.example.json config.json   # then put your league IDs in it
```

Your league ID is the number in the league's URL on sleeper.com. `config.json` stays on your machine (it's in `.gitignore`), and so does all the league data the tools download.

```bash
cd guillotine
.venv/bin/python fetch.py       # pull league, projections and live scores into data/
.venv/bin/python model.py       # fit player score distributions (data/model.npz)
.venv/bin/python run.py         # run every sim, write out/cheatsheet.html (~7 min on 10 cores)
.venv/bin/python run.py --quick # 1/8 of the sims, for a fast look
.venv/bin/python live.py        # local page at http://localhost:8765 that re-runs everything on demand
```

`GSIM_THREADS=4` caps the number of cores used. `--me <sleeper username>` picks your team.

`guillotine/bench/` is a backtest harness for testing model changes against past weeks; see its README.

## Trade tools

```bash
python3 sleeper_import.py       # league data into data/
python3 fantasycalc_import.py   # market values into data/market/
python3 trade_calc.py league                    # every team's projected lineup strength
python3 trade_calc.py report <team>             # one team's roster and weak spots
python3 trade_calc.py eval <team> --give "Player A" --get "Player B"
python3 find_trades.py                          # search for trades that help both sides
```

The trade tools use only the Python standard library.

## Data sources

Sleeper's public API (league data and projections), FantasyCalc (trade values), ESPN (live game clocks) and nflverse (historical rates). These are third-party services; use them within their terms and rate limits.

## License

MIT
