// The sheet, end to end: a league through the whole pipeline (at a fraction of the sims) and onto the page, for every
// kind of week. What it says has to follow from the results, and its sections have to be the ones the page's rail knows.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { League } from "../src/league.js";
import { InlinePool } from "../src/pool.js";
import { pct, pp, render, short } from "../src/report.js";
import { runAll } from "../src/run.js";
import { HAVE_DATA, loadLocal } from "./local-data.js";
import { liveRaw, syntheticRaw } from "./synthetic.js";

const app = readFileSync(new URL("../src/app.js", import.meta.url), "utf8");
const RULES = [...app.slice(app.indexOf("const RULES"), app.indexOf("];", app.indexOf("const RULES"))).matchAll(/\[\/(.+?)\/, "([a-z-]+)"/g)].map((m) => [new RegExp(m[1]), m[2]]);
const LINKS = new Map([...app.slice(app.indexOf("const CALLS"), app.indexOf("};", app.indexOf("const CALLS"))).matchAll(/"?([A-Z][A-Za-z ]+)"?: "([a-z-]+)"/g)].map((m) => [m[1], m[2]]));
const text = (html) => html.replace(/<[^>]+>/g, "").replaceAll("&#x27;", "'").replaceAll("&amp;", "&");

const broke = () => { const raw = syntheticRaw({ budget: 200 }); raw.rosters.find((r) => r.roster_id === 5).settings.waiver_budget_used = 200; return raw; };
const CASES = { "on waivers now": [() => syntheticRaw({ budget: 200 }), 5], "mid-week": [() => syntheticRaw({ waived: true, budget: 200 }), 6], "a week under way": [liveRaw, 5], "no FAAB left": [broke, 5],
  "a peek": [() => syntheticRaw({ waived: true }), 5, { assumeChopped: { rid: 3, p_chop: 0.97 } }], ...(HAVE_DATA ? { "the league snapshot": [loadLocal, "dpasceri"] } : {}) };

for (const [name, [raw, me, opts]] of Object.entries(CASES))
  test(`the sheet for ${name}`, async () => {
    const lg = new League(raw(), me, opts), r = await runAll(lg, new InlinePool(), { k: 160 }), html = render(r), page = text(html);
    assert.doesNotMatch(html, /undefined|NaN|[Ii]nf\b|Infinity|\[object Object\]|null/);
    assert.equal(render(JSON.parse(JSON.stringify(r))), html, "a saved run renders the same");

    // titles: plain, and known to the page's rail; a line under one only for a count, a unit or a time
    const heads = [...html.matchAll(/<h2>([^<]*)(?:<small>(.*?)<\/small>)?<\/h2>/g)].map((m) => [m[1].trim(), m[2]]), ids = heads.map(([t]) => RULES.find(([re]) => re.test(t))?.[1]);
    assert.equal(heads.length, (html.match(/<h2/g) || []).length);
    heads.forEach(([t, line], i) => {
      assert.ok(ids[i], `no entry in the rail for "${t}"`);
      assert.doesNotMatch(t, /·|—|^\d/, t);
      if (line !== undefined) assert.match(line, /\d/, `the line under "${t}" gives no number: ${line}`);
    });
    for (const m of html.matchAll(/<h3>([^<]*)<\/h3>/g)) assert.doesNotMatch(m[1], /^\d|·/, m[1]);
    for (const [re, id] of RULES) if (id !== "live" || r.live) assert.ok(id === "auction" ? !r.scenarios.some((s) => s.claims) || ids.includes(id) : ids.includes(id), `the rail has ${re}, the sheet doesn't`);
    assert.doesNotMatch(page, /[Ff]rozen|if free|walk away|How hard to bid|median manager|sweep/);

    // the calls: each links to a section, and says what the results say
    const calls = [...html.matchAll(/<span class="k">([^<]*)<\/span><span class="v">(.*?)<\/span><\/div><\/li>/g)].map((m) => [m[1], text(m[2])]);
    for (const [k] of calls) assert.ok(k === "Auction" || ids.includes(LINKS.get(k)), `call "${k}" has no section behind it`);
    const auctions = calls.filter(([k]) => k === "Auction").map(([, v]) => v), claimed = r.scenarios.filter((s) => s.claims).slice(0, 3);
    assert.equal(auctions.length, claimed.length);
    claimed.forEach((sc, i) => {
      assert.match(auctions[i], sc.known ? /was chopped/ : /^If .+ is chopped/);
      if (!sc.claims.bids.length) return assert.match(auctions[i], /no claims/);
      for (const b of sc.claims.bids) assert.ok(auctions[i].includes(`${short(b.player)} $${b.bid}`), `${b.player} at $${b.bid} in: ${auctions[i]}`);
      assert.ok(auctions[i].includes(`Together ${pp(sc.claims.gain)}`));
      for (const d of sc.claims.drops) assert.ok(auctions[i].includes(short(d.player)));
    });
    if (r.moves.length) assert.ok(calls.find(([k]) => k === "Free agents")[1].includes(r.moves[0].gain < 0.0005 ? "none of the ones tried" : pp(r.moves[0].gain)));
    const mine = r.standings.find((s) => s.me);
    assert.ok(calls.find(([k]) => k === "This week")[1].includes(`Chop risk ${pct(mine.p_chop_now)}`));
    for (const m of r.moves) assert.ok(page.includes(m.player));
    assert.match(html, /<h1>[^<]+<\/h1>\s*<div class="sub">/, "the title comes first");
  });

test("without css the <style> element is left out (the page uses sheet.css)", async () => {
  const r = await runAll(new League(syntheticRaw(), 5), new InlinePool(), { k: 160 });
  assert.doesNotMatch(render(r), /<style>/);
  assert.match(render(r, { css: "b{}" }), /<style>b\{\}<\/style>/);
});
