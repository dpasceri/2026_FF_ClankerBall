// The rules of the game: the auction sims must not lose players nobody bid on, a bye must not leave a hole a free agent
// would fill, and the bid history must use the rosters as they stood when the bids were made.
import { test } from "node:test";
import assert from "node:assert/strict";
import { bidHistory, rostersAt } from "../src/auction.js";
import { auction, pathsChunk, prepDyn } from "./reference-dynamic.js"; // (one auction at a time; auctions.test.js holds src/dynamic.js to it)
import { League } from "../src/league.js";
import { render } from "../src/report.js";
import { Rng } from "../src/rng.js";
import { InlinePool } from "../src/pool.js";
import { runAll } from "../src/run.js";
import { HAVE_DATA, loadLocal } from "./local-data.js";
import { liveRaw, syntheticRaw } from "./synthetic.js";
import { tapRun } from "./tap.js";

const POL = { m_early: 0.75, m_late: 0.75, switch_week: 12 };
const setup = async () => {
  const { sent } = await tapRun(syntheticRaw(), 5);
  return (edit = () => {}) => { const d = structuredClone(sent.dyn); edit(d.base); return prepDyn(sent.U, d); };
};

test("players nobody paid for go to teams that want them, at $0, broke or not", async () => {
  const env = await setup(), run = (edit) => {
    const e = env(edit), { T, meT } = e;
    e.path = 1;
    e.claimNext.fill(0);
    e.rosterOf.push(...e.baseRosters);
    const rid = Int32Array.from({ length: T }, (_, t) => t), alive = Int32Array.from(rid), budget = new Float64Array(T); // everybody is broke
    auction(e, { seed: 3, ci: 0 }, 0, 0, e.pendingPool, alive, T, rid, budget, e.fut0, new Rng(1), [0, 0], false, { ...POL, budget: 0 }, 2, false, [0, 0, 0, 0]);
    const got = e.pendingPool.map((i) => [...rid].filter((r) => e.rosterOf[r].includes(i)).length);
    return { got, mine: e.pendingPool.filter((i) => e.rosterOf[rid[meT]].includes(i)).length, budget };
  };
  const off = run((b) => { b.fa = null; }), on = run();
  assert.equal(off.got.reduce((a, b) => a + b, 0), 0, "without pickups an unclaimed roster disappears");
  assert.ok(on.mine > 0, "I take the ones that help me");
  assert.ok(on.got.every((n) => n <= 1), "a player goes to one team only");
  assert.ok(on.budget.every((b) => b === 0), "and costs nothing");
});

test("a team whose only quarterback is off starts a free agent, not nobody", async () => {
  const env = await setup();
  const lasts = (edit) => { // rival 0's quarterbacks have no projection in the first week
    const e = env(edit), qbs = e.baseRosters[0].filter((i) => e.pos[i] === 0);
    e.pendingPool = null;
    e.proj[0] = Float64Array.from(e.proj[0]);
    for (const i of qbs) e.proj[0][i] = 0;
    const [r] = pathsChunk(e, { ci: 0, C: 2000, seed: 2, settings: [{ ...POL, budget: 100, track_all: true, fitted_me: true }] });
    return r.weeks_by[0] / r.n;
  };
  const without = lasts((b) => { b.fa[0][0] = []; }), withFa = lasts();
  assert.ok(withFa > without + 0.1, `lasts ${without} weeks without a quarterback to pick up, ${withFa} with`);
});

test("rostersAt undoes later moves, and chopped teams are out", () => {
  const raw = syntheticRaw(), lg = new League(raw, 5), chop = Object.values(lg.tx).flat().find((t) => t.type === "chopped");
  const before = rostersAt(lg, chop.status_updated), after = rostersAt(lg, chop.status_updated + 1);
  assert.ok(before.has(chop.roster_ids[0]) && !after.has(chop.roster_ids[0]));
  for (const p of Object.keys(chop.drops)) assert.ok(before.get(chop.roster_ids[0]).includes(p));
});

test("every bid on a chopped roster is in the bid history: no winner is taken for a player his team already had", { skip: !HAVE_DATA && "no guillotine/data" }, () => {
  const lg = new League(loadLocal(), "dpasceri"), rows = bidHistory(lg), all = Object.values(lg.tx).flat(), placed = new Set();
  const runs = new Set(rows.map((r) => r.run)), offered = new Set(rows.map((r) => `${r.run}|${r.pid}`));
  for (const t of all) {
    const p = t.type === "waiver" && Object.keys(t.adds)[0];
    if (p && t.settings.waiver_bid > 0 && runs.has(t.status_updated) && offered.has(`${t.status_updated}|${p}`)) placed.add(`${t.status_updated}|${t.roster_ids[0]}|${p}`);
  }
  const have = new Set(rows.filter((r) => r.bid > 0).map((r) => `${r.run}|${r.rid}|${r.pid}`));
  assert.ok(placed.size > 100, `only ${placed.size} bids`);
  assert.deepEqual([...placed].filter((k) => !have.has(k)), []);
});

test("the last week of the season, two teams left: the sheet renders for the favourite too", async () => {
  const raw = syntheticRaw({ waived: true });
  const lg0 = new League(raw, 5), keep = [5, lg0.alive().find((t) => t !== 5)];
  raw.meta.final_week = raw.meta.leg;
  for (const r of raw.rosters) if (!keep.includes(r.roster_id)) r.players = [];
  for (const me of keep) {
    const html = render(await runAll(new League(raw, me), new InlinePool(), { k: 160 }));
    assert.doesNotMatch(html, /undefined|NaN%|\[object Object\]/);
  }
});

test("this week is played with the rosters as they are: the season sims' chop odds are the week's own, and an add is worth what they say", async () => {
  // the last week of the season, two teams left: winning the league is not being chopped this week
  const raw = syntheticRaw({ waived: true }), lg0 = new League(raw, 5), keep = [5, lg0.alive().find((t) => t !== 5)];
  raw.meta.final_week = raw.meta.leg;
  for (const r of raw.rosters) if (!keep.includes(r.roster_id)) r.players = [];
  const roster = raw.rosters.find((r) => r.roster_id === 5), week = raw.proj.season[raw.meta.leg];
  for (const p of roster.players) if (week[p].pos === "QB") week[p].stats = {}; // my quarterbacks are all off
  const odds = async (players) => {
    const c = structuredClone(raw);
    c.rosters.find((r) => r.roster_id === 5).players = players;
    const r = await runAll(new League(c, 5), new InlinePool(), { k: 4 });
    return { r, week: 1 - r.standings.find((s) => s.me).p_chop_now, season: r.power.find((p) => p.me).p_win };
  };
  const now = await odds(roster.players), best = now.r.moves[0], then = await odds([...roster.players.filter((p) => p !== best.drop), best.add]);
  for (const x of [now, then]) assert.ok(Math.abs(x.season - x.week) < 0.02, `season sims ${x.season}, this week's odds ${x.week}`);
  assert.ok(best.player.includes("QB") && best.gain > 0.05, `best move: ${best.player} ${best.gain}`);
  assert.ok(Math.abs(best.gain - (then.week - now.week)) < 0.02, `the move ${best.gain}, this week's odds ${then.week - now.week}`);
});

test("a rostered player Sleeper has no projections for doesn't stop the run", async () => {
  const raw = syntheticRaw({ waived: true });
  raw.rosters.find((r) => r.roster_id === 5).players.push("99999"); // he changed position, say, and left the lists we download
  const r = await runAll(new League(raw, 5), new InlinePool(), { k: 160 });
  assert.ok(r.roster.some((p) => p.pid === "99999" && p.inj === null));
  assert.doesNotMatch(render(r), /undefined|NaN|\bnull\b/);
});

test("with a spot nobody on my roster can fill, the sheet says so and lists the best I can start", async () => {
  const raw = syntheticRaw({ waived: true }), roster = raw.rosters.find((r) => r.roster_id === 5), week = raw.proj.season[raw.meta.leg];
  for (const p of roster.players) if (week[p].pos === "TE") week[p].stats = {};
  const r = await runAll(new League(raw, 5), new InlinePool(), { k: 160 }), best = r.lineups.find((l) => l.is_proj_opt);
  assert.equal(r.can_fill, false);
  assert.ok(best.players.length < 8);
  assert.ok(Math.abs(best.p_chop - r.standings.find((s) => s.me).p_chop_now) < 0.01);
  assert.match(render(r), /You can't fill every starting spot this week from your roster/);
});

test("in a week under way nobody is told to add a player whose game has started", async () => {
  const lg = new League(liveRaw(), 5), r = await runAll(lg, new InlinePool(), { k: 160 });
  assert.ok(r.moves.length > 0);
  for (const m of r.moves) assert.equal(lg.gameState(m.add)[0], "pre", m.player);
});
