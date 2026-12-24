// The cheat sheet: the results object (run.js) as one HTML string. Number formats follow Python's (pyfmt.js), from when a
// Python script rendered it.
import {
  esc, fmtComma, fmtE, fmtFixed, fmtG, fmtPct, minBy, pyFloat, pyFloatSigned, pyRound, pySum,
  sortedBy, strftime, truthy,
} from "./pyfmt.js";

const JS = `
(function(){
  var tip=document.getElementById('tip');
  function show(e){var t=e.target.closest('[data-tip]'); if(!t){tip.classList.remove('on');return;}
    tip.textContent=t.getAttribute('data-tip'); tip.classList.add('on');
    var x=e.clientX+14, y=e.clientY+14, w=tip.offsetWidth, h=tip.offsetHeight;
    if(x+w>innerWidth-8) x=e.clientX-w-14; if(y+h>innerHeight-8) y=e.clientY-h-14;
    tip.style.left=x+'px'; tip.style.top=y+'px';}
  document.addEventListener('pointermove',show);
  document.addEventListener('pointerleave',function(){tip.classList.remove('on')});
  document.addEventListener('focusin',function(e){var t=e.target.closest('[data-tip]'); if(!t)return; var r=t.getBoundingClientRect();
    tip.textContent=t.getAttribute('data-tip'); tip.classList.add('on'); tip.style.left=(r.left)+'px'; tip.style.top=(r.bottom+6)+'px';});
  document.addEventListener('focusout',function(){tip.classList.remove('on')});
})();
`;

const f1 = (v) => fmtFixed(v, 1);
const f0 = (v) => fmtFixed(v, 0);

export const pct = (x, d = 1) => fmtFixed(100 * x, d) + "%";
export const pp = (x, d = 1) => fmtFixed(100 * x, d, { sign: "+" }) + " pts";

/** 'Bijan Robinson (RB, ATL)' -> 'B. Robinson' */
export function short(label) {
  const name = label.split(" (")[0];
  const parts = name.split(/\s+/).filter(Boolean);
  return parts.length < 2 ? name : `${[...parts[0]][0]}. ${parts.slice(1).join(" ")}`;
}

function riskChip(p) {
  const [cls, word] = p < 0.08 ? ["good", "low"] : p < 0.15 ? ["warn", "watch"] : ["crit", "high"];
  return `<span class="chip ${cls}"><i></i>${pct(p)} ${word}</span>`;
}

export function niceTicks(lo, hi, n = 4) {
  const span = hi - lo;
  const raw = span / n;
  // 10 ** int(f"{raw:e}".split("e")[1]): the exponent after rounding to 7 significant digits
  const e = Math.trunc(Number(fmtE(raw).split("e")[1]));
  const mag = e >= 0 ? 10 ** e : 1 / 10 ** -e;
  const step = minBy([1, 2, 2.5, 5, 10].map((s) => s * mag), (s) => Math.abs(s - raw));
  let t = lo > 0 ? (Math.trunc(lo / step) + (lo % step ? 1 : 0)) * step : 0;
  const out = [];
  while (t <= hi + 1e-9) {
    out.push(pyRound(t, 6));
    t += step;
  }
  return out;
}

// ------------------------------------------------------------------ charts (inline SVG)
/** rows: [label, quantiles, color var, tip] -> horizontal p10..p90 ranges, p25..p75 thick, median tick. */
function rangeChart(rows, lo, hi) {
  const [W, H, L, R] = [620, 40 + 34 * rows.length, 128, 16];
  const x = (v) => L + (v - lo) / (hi - lo) * (W - L - R);
  const out = [`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Score ranges">`];
  for (const t of niceTicks(lo, hi, 6)) {
    out.push(`<line x1="${f1(x(t))}" x2="${f1(x(t))}" y1="8" y2="${H - 22}" stroke="var(--grid)" stroke-width="1"/>`
      + `<text x="${f1(x(t))}" y="${H - 8}" text-anchor="middle">${fmtG(t)}</text>`);
  }
  rows.forEach(([label, q, color, tip], i) => {
    const y = 24 + 34 * i;
    out.push(`<g data-tip="${esc(tip)}" tabindex="0">`
      + `<rect x="${L - 120}" y="${y - 14}" width="${W - L + 120}" height="28" fill="transparent"/>`
      + `<text x="${L - 10}" y="${y + 4}" text-anchor="end" class="lbl">${esc(label)}</text>`
      + `<line x1="${f1(x(q["0.1"]))}" x2="${f1(x(q["0.9"]))}" y1="${y}" y2="${y}" stroke="${color}" stroke-width="2" stroke-linecap="round"/>`
      + `<rect x="${f1(x(q["0.25"]))}" y="${y - 6}" width="${f1(x(q["0.75"]) - x(q["0.25"]))}" height="12" rx="3" fill="${color}" opacity=".9"/>`
      + `<line x1="${f1(x(q["0.5"]))}" x2="${f1(x(q["0.5"]))}" y1="${y - 10}" y2="${y + 10}" stroke="var(--ink)" stroke-width="2"/>`
      + `<text x="${f1(x(q["0.5"]))}" y="${y - 13}" text-anchor="middle" class="lbl-strong">${fmtG(q["0.5"])}</text></g>`);
  });
  out.push("</svg>");
  return out.join("");
}

/** series: [name, color var, [[x, y, tip]]]. 2px lines, 8px dots with a surface ring, hover tips. */
function lineChart(series, xlab, ylab, xDom, yDom, {
  W = 560, H = 250, marks = null, fmtY = (v) => fmtFixed(100 * v, 0) + "%", fmtX = (v) => "$" + fmtG(v), xticks = 5,
} = {}) {
  const [L, R, T, B] = [46, 14, 14, 34];
  const x = (v) => L + (v - xDom[0]) / (xDom[1] - xDom[0]) * (W - L - R);
  const y = (v) => T + (1 - (v - yDom[0]) / (yDom[1] - yDom[0])) * (H - T - B);
  const o = [`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(ylab)} by ${esc(xlab)}">`];
  for (const t of niceTicks(yDom[0], yDom[1], 4)) {
    o.push(`<line x1="${L}" x2="${W - R}" y1="${f1(y(t))}" y2="${f1(y(t))}" stroke="var(--grid)"/>`
      + `<text x="${L - 6}" y="${f1(y(t) + 4)}" text-anchor="end">${fmtY(t)}</text>`);
  }
  for (const t of niceTicks(xDom[0], xDom[1], xticks)) {
    o.push(`<text x="${f1(x(t))}" y="${H - 16}" text-anchor="middle">${fmtX(t)}</text>`);
  }
  o.push(`<line x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}" stroke="var(--rule)"/>`);
  o.push(`<text x="${f0((L + W - R) / 2)}" y="${H - 2}" text-anchor="middle" class="lbl">${esc(xlab)}</text>`);
  for (const m of marks || []) {
    if (m[0] === "h") {
      o.push(`<line x1="${L}" x2="${W - R}" y1="${f1(y(m[1]))}" y2="${f1(y(m[1]))}" stroke="var(--ink-2)" stroke-width="1"/>`
        + `<text x="${W - R}" y="${f1(y(m[1]) - 4)}" text-anchor="end" class="lbl">${esc(m[2])}</text>`);
    }
  }
  for (const [, color, pts] of series) {
    const d = pts.map(([a, b], i) => `${i === 0 ? "M" : "L"}${f1(x(a))},${f1(y(b))}`).join(" ");
    o.push(`<path d="${d}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`);
    for (const [a, b, tip] of pts) {
      o.push(`<g data-tip="${esc(tip)}" tabindex="0"><circle cx="${f1(x(a))}" cy="${f1(y(b))}" r="11" fill="transparent"/>`
        + `<circle cx="${f1(x(a))}" cy="${f1(y(b))}" r="4" fill="${color}" stroke="var(--sheet)" stroke-width="2"/></g>`);
    }
  }
  for (const m of marks || []) {
    if (m[0] === "pt") {
      o.push(`<circle cx="${f1(x(m[1]))}" cy="${f1(y(m[2]))}" r="6.5" fill="none" stroke="var(--ink)" stroke-width="2"/>`
        + `<text x="${f1(x(m[1]))}" y="${f1(y(m[2]) - 11)}" text-anchor="middle" class="lbl-strong">${esc(m[3])}</text>`);
    }
  }
  o.push("</svg>");
  return o.join("");
}

const meSq = (on) => (truthy(on) ? " class='me'" : "");
const arrEq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

// ------------------------------------------------------------------ page
/** The cheat sheet HTML. Pass `css` to inline it in a <style>; without it the page relies on sheet.css. */
export function render(r, { css } = {}) {
  const me = r.me;
  const st = r.standings;
  const mine = st.find((s) => truthy(s.me));
  const byChop = sortedBy(st, (s) => s.p_chop_now);
  const safeRank = byChop.map((s) => s.owner).indexOf(me) + 1;
  const wk = r.week;
  const lab = r.labels;
  const bud = sortedBy(r.budgets, (d) => d.budget);
  const lus = r.lineups;
  const cur = lus.find((l) => truthy(l.is_current)) ?? null;
  const bestLu = lus[0];
  const bestNoFa = lus.find((l) => !truthy(l.uses_fa)) ?? null;
  const scen = r.scenarios;
  const sims = r.sims;

  // ---- power + league money
  const pw = r.power;
  const mePw = pw.find((x) => truthy(x.me));
  const meRank = pw.indexOf(mePw) + 1;
  const pace = r.faab_pace;
  const hist = pace.history;
  const fc = pace.forecast;
  const B0 = Math.floor(pace.start_total / (pace.n_auctions + 2)); // per-team starting budget
  const usd = (x) => pyRound((x * B0) / 200); // a $200-league dollar amount, in this league's FAAB
  const last = hist.length ? hist[hist.length - 1] : null;
  const burnedTot = pySum(hist.map((h) => h.burned));
  const diedFull = hist.filter((h) => h.burned >= B0).length;
  const waiting = truthy(r.pending) && !truthy(r.pending.assumed) ? 1 : 0; // the last chop is in the history, its auction hasn't run
  const spentHist = hist.slice(0, hist.length - waiting).map((h) => h.spent);
  const nLeftAuctions = pace.n_auctions - hist.length + waiting;
  const iNext = truthy(r.pending) ? 0 : 1; // forecast index of the next waiver run
  const nxt = fc.top_price[iNext];
  const ahead = Math.min(3, r.weeks.length - 1 - iNext), later = fc.top_price[iNext + ahead]; // (no waiver run after the last week)

  // ---- the calls
  const calls = [];
  const others = pw.filter((x) => !truthy(x.me)).slice(0, 2);
  let lead;
  if (meRank === 1) {
    lead = `<b>You.</b> ${pct(mePw.p_win, 0)} to win the league if everyone, you included, keeps bidding the way they have; `
      + `next ${others.length === 1 ? "is" : "are"} ${others.map((x) => `${esc(x.owner)} (${pct(x.p_win, 0)})`).join(" and ")}.`;
  } else {
    lead = `<b>${esc(pw[0].owner)}</b> (${pct(pw[0].p_win, 0)} to win if everyone keeps bidding the way they have). `
      + `You're #${meRank} at ${pct(mePw.p_win, 0)}.`;
  }
  calls.push(["Best shape", lead + ` Bid the recommended way and the sims have you at <b>${pct(mePw.p_win_policy, 0)}</b>.`]);
  calls.push(["This week", `Chop risk <b>${pct(mine.p_chop_now)}</b>, #${safeRank} safest of ${st.length}. `
    + `The score to beat (lowest rival) has a median of <b>${fmtG(r.chop_line["0.5"])}</b> `
    + `(9 weeks in 10 under ${fmtG(r.chop_line["0.9"])}). Your median is <b>${fmtG(r.my_score["0.5"])}</b>.`]);
  if (!lus.length) calls.push(["Lineup", `You can't fill every starting spot this week from your roster. Start a free agent or put in a claim for the spot that's open.`]);
  const hole = r.can_fill === false ? "You can't fill every starting spot this week from your roster. " : "";
  if (hole && lus.length && !cur) calls.push(["Lineup", `${hole}Start a free agent or put in a claim for the spot that's open.`]);
  if (cur && bestNoFa) {
    let txt;
    if (arrEq(cur.players, bestNoFa.players) || Math.abs(cur.p_chop - bestNoFa.p_chop) < 0.002) {
      txt = hole ? `${hole}Your current lineup is the safest you have (${pct(cur.p_chop)} chop).`
        : `Your current lineup is already the safest of the ${r.n_lineups} legal lineups from your roster (${pct(cur.p_chop)} chop).`;
    } else {
      const ins = bestNoFa.players.filter((p) => !cur.players.includes(p)).map((p) => short(lab[p]));
      const outs = cur.players.filter((p) => !bestNoFa.players.includes(p)).map((p) => short(lab[p]));
      txt = `${hole}Start <b>${ins.join(", ")}</b>${outs.length ? ` over ${outs.join(", ")}` : ""}: chop risk ${pct(cur.p_chop)} → <b>${pct(bestNoFa.p_chop)}</b>.`;
    }
    if (truthy(bestLu.uses_fa) && bestLu.p_chop < bestNoFa.p_chop - 0.002) {
      // (with him in, the rest of the best lineup can change too)
      const ins = bestLu.players.filter((p) => !bestNoFa.players.includes(p) && !bestLu.uses_fa.includes(p)).map((p) => short(lab[p]));
      const outs = bestNoFa.players.filter((p) => !bestLu.players.includes(p)).map((p) => short(lab[p]));
      txt += ` Adding <b>${short(lab[bestLu.uses_fa[0]])}</b> and starting ${["him", ...ins].join(ins.length > 1 ? ", " : " and ")}${outs.length ? ` over ${outs.join(", ")}` : ""} gets it to <b>${pct(bestLu.p_chop)}</b>.`;
    }
    const day = new Map(r.roster.map((p) => [p.pid, p.day]));
    const lockedNow = (truthy(r.live) ? r.live : {}).locked ?? [];
    const early = bestLu.players.filter((p) => day.get(p) === "Thu" && !lockedNow.includes(p)).map((p) => short(lab[p]));
    if (early.length) {
      txt += ` ${early.join(", ")} play${early.length === 1 ? "s" : ""} Thursday and lock${early.length === 1 ? "s" : ""} at kickoff.`;
    }
    calls.push(["Lineup", txt]);
  }
  const m0 = r.moves[0];
  if (m0) {
    const sure = m0.gain >= 0.002 && (m0.se === null || m0.gain > 2 * m0.se);
    calls.push(["Free agents", sure ? `Add <b>${esc(m0.player)}</b>${m0.drop_player ? ` and drop ${esc(short(m0.drop_player))}` : ", no drop needed"}: <b>${pp(m0.gain)}</b> to win the league, later auctions included.`
      : `No add is worth a roster move now: ${m0.gain < 0.0005 ? "none of the ones tried raises your win chance" : `the best, ${esc(short(m0.player))}, moves your win chance by ${pp(m0.gain)}`}. Pick one up the week you have a hole.`]);
  }
  if (last && nLeftAuctions > 0) {
    const even = last.linear_left + (waiting * last.alive * B0) / pace.n_auctions, gap = even - last.left; // even pace after the auctions run so far
    calls.push(["League pace",
      `${gap > 0 ? "Ahead of" : "Behind"} the expected burn: the ${last.alive} alive teams hold <b>$${fmtComma(last.left)}</b>, `
      + `$${fmtFixed(Math.abs(gap), 0, { comma: true })} (${fmtPct(Math.abs(gap) / even, 0)}) ${gap > 0 ? "below" : "above"} an even-spending pace. `
      + `Chopped teams took <b>$${fmtComma(burnedTot)}</b> out unspent (${diedFull} of ${hist.length} with their full budget). `
      + `$${fmtComma(pace.left_now)} over ${nLeftAuctions} auction${nLeftAuctions === 1 ? "" : "s"} is $${f0(pace.left_now / nLeftAuctions)} each`
      + `${spentHist.length ? ` vs $${f0(pySum(spentHist) / spentHist.length)} spent per auction so far` : ""}. Forecast top price: `
      + `<b>$${f0(nxt)}</b> at the next run${ahead > 0 ? `, about $${f0(later)} ${["one run", "two runs", "three runs"][ahead - 1]} later` : ""}.`]);
  }
  const minBid = usd(5); // claims under this are listed after the ones that matter
  for (const sc of scen.filter((x) => x.claims).slice(0, 3)) {
    const c = sc.claims, head = truthy(sc.known) ? `${esc(sc.owner)} was chopped` : `If ${esc(sc.owner)} is chopped (${pct(sc.p_chop, 0)})`;
    if (!c.bids.length) {
      calls.push(["Auction", `${head}: no claims. ${r.faab_me ? "Nobody there is worth your FAAB" : "You have no FAAB left"}; pick up whoever helps for $0 if he's left.`]);
      continue;
    }
    const list = c.bids.map((b) => (b.bid >= minBid ? `<b>${esc(short(b.player))} $${b.bid}</b>` : `${esc(short(b.player))} $${b.bid}`)).join(", ");
    calls.push(["Auction", `${head}: claim ${list}. ${c.se !== null && c.gain < 2 * c.se ? "That's about as good as no claims at all" : `Together ${pp(c.gain)} to win the league over no claims`}. You'd spend $${f0(c.spend)} of your $${r.faab_me} on average.`
      + `${c.drops.length ? ` Drop, in this order as claims go through: ${c.drops.map((d) => esc(short(d.player))).join(", ")}.` : ""}`]);
  }
  const callHtml = calls.map(([k, v]) => `<li><div><span class="k">${esc(k)}</span><span class="v">${v}</span></div></li>`).join("");

  // ---- week box
  const [qMe, qLine] = [r.my_score, r.chop_line];
  const lo = Math.max(0, Math.min(qLine["0.1"], qMe["0.1"]) - 10);
  const hi = Math.max(qLine["0.9"], qMe["0.9"]) + 10;
  const rc = rangeChart([
    [`${me} (you)`, qMe, "var(--you)", `Your week ${wk} score\n10th pct ${fmtG(qMe["0.1"])} · median ${fmtG(qMe["0.5"])} · 90th ${fmtG(qMe["0.9"])}`],
    ["Lowest rival", qLine, "var(--rival)", `Lowest rival score = the chop line\n10th pct ${fmtG(qLine["0.1"])} · median ${fmtG(qLine["0.5"])} · 90th ${fmtG(qLine["0.9"])}`],
  ], lo, hi);

  const lv = r.live;
  const locked = new Set(truthy(lv) ? lv.locked : []);
  const luRow = (l, i) => {
    const tags = [];
    if (truthy(l.is_current)) tags.push('<span class="tag you">current</span>');
    if (truthy(l.is_proj_opt)) tags.push('<span class="tag">max points</span>');
    if (truthy(l.uses_fa)) tags.push(`<span class="tag">adds ${esc(short(lab[l.uses_fa[0]]))}</span>`);
    const names = l.players.map((p) => (locked.has(p) ? `<b>${esc(short(lab[p]))}</b>` : esc(short(lab[p])))).join(", ");
    const cls = truthy(l.is_current) ? ' class="me"' : "";
    return `<tr${cls}><td class="num">${i}</td><td class="num r">${pct(l.p_chop, 2)}</td>`
      + `<td class="num r">${f1(l.mean)} ± ${f0(l.sd)}</td><td style="min-width:260px">${names}</td><td>${tags.join(" ")}</td></tr>`;
  };
  let liveBox = "";
  if (truthy(lv)) {
    const n = lv.n;
    const asOf = strftime(lv.as_of, "%a %-I:%M %p");
    const prog = truthy(lv.in_progress) ? ` (${esc(lv.in_progress.join(", "))})` : "";
    const liveRows = lv.teams.map((t) => `<tr${meSq(t.me)}><td>${esc(t.owner)}</td><td class="num r">${f1(t.pts)}</td>`
      + `<td class="num r">${t.left}</td><td class="num r">${pct(t.p_chop)}</td></tr>`).join("");
    liveBox = `<section class="box"><h2>Week ${wk} so far <small>scores as of ${asOf}</small></h2><div class="inner">`
      + `<p class="note">${n.post} of ${pySum(Object.values(n))} games final, ${n.in} in progress${prog}. Everything below starts from these scores: `
      + "finished players keep their points, players in a live game add the unplayed share of a full-game draw, and lineups are locked "
      + "the way Sleeper locks them (bold in the lineup table).</p>"
      + '<div class="tbl"><table><thead><tr><th>Team</th><th class="r">Pts so far</th><th class="r">Starters left</th>'
      + `<th class="r">Chop risk</th></tr></thead><tbody>${liveRows}</tbody></table></div></div></section>`;
  }
  const luHtml = lus.map((l, i) => luRow(l, i + 1 <= 10 ? i + 1 : "—")).join("");

  const rosterRows = sortedBy(r.roster, (p) => -pySum(p.proj)).map((p) =>
    `<tr><td>${esc(p.player)}${truthy(p.ir) ? " <span class='tag'>IR</span>" : ""}</td>`
    + `<td>${esc(p.inj || "")}</td><td>${esc(p.day || "bye")}</td>`
    + p.proj.map((v) => `<td class="num r">${fmtG(v)}</td>`).join("") + "</tr>").join("");

  const moveRows = r.moves.map((m) =>
    `<tr><td>${esc(m.player)}${truthy(m.inj) ? " · " + esc(m.inj) : ""}</td><td>${m.drop_player ? esc(short(m.drop_player)) : "nobody"}</td>`
    + `<td class="num r">${fmtG(m.proj_now)}</td><td class="num r">${fmtG(m.ros_avg)}</td><td class="num r">${pp(m.gain)}${m.se === null ? "" : ` ± ${f1(100 * m.se)}`}</td></tr>`).join("");

  // ---- auction board
  const auctionNote = (known) => '<p class="note">Put in all the bids: they are chosen as a set. Each is as high as the player is worth to you against what the money '
    + "buys in later auctions, and no higher than it takes to beat these rivals. <b>Gain to you</b> is lineup points per week over the next 4 weeks. "
    + "Players without a bid aren't worth a claim: take them for $0 if they're left. Hover a player for who else wants him."
    + (known ? "" : " Run the sheet again on Tuesday after the chop, before bids lock: it then has the one roster that is really on waivers.") + "</p>";
  const scenHtml = (sc, first) => {
    const c = sc.claims, get = new Map(c.bids.map((b) => [b.pid, b.p_get])), rows = sc.players.slice(0, Math.max(7, c.bids.length));
    const trs = rows.map((p) => {
      const rg = p.rival_gains.slice(0, 3).map((g) => `${g.owner} ${fmtG(g.gain)}/wk ($${g.faab})`).join("; ");
      return `<tr><td data-tip="${esc("Top rival gains: " + rg)}" tabindex="0">${esc(p.player)}${truthy(p.inj) ? " · " + esc(p.inj) : ""}</td>`
        + `<td class="num r">${p.bid > 0 ? `<b>$${p.bid}</b>` : "—"}</td><td class="num r">${p.bid > 0 ? pct(get.get(p.pid), 0) : ""}</td>`
        + `<td class="num r">${fmtG(p.gain_me)}</td><td class="num r">$${f0(p.rival_top["0.5"])} / $${f0(p.rival_top["0.9"])}</td><td class="num r">${pct(p.p_no_rival_bid, 0)}</td></tr>`;
    });
    const likely = truthy(sc.known) ? "" : truthy(sc.assumed) ? `${pct(sc.p_chop)} likely in week ${wk - 1}, assumed chopped · ` : `${pct(sc.p_chop)} likely this week · `;
    const head = `Auction: ${truthy(sc.known) ? "" : "if "}${esc(sc.owner)} ${truthy(sc.known) ? "was" : "is"} chopped`;
    return `<section class="box"><h2>${head} <small>${likely}${fmtComma(sims.claims)} seasons</small></h2><div class="inner">${first ? auctionNote(truthy(sc.known)) : ""}`
      + '<div class="tbl"><table><thead><tr><th>Player</th><th class="r">Bid</th><th class="r">You get him</th><th class="r">Gain to you /wk</th>'
      + `<th class="r">Top rival bid med / p90</th><th class="r">No rival bids</th></tr></thead><tbody>${trs.join("")}</tbody></table></div></div></section>`;
  };
  const scenBlocks = scen.filter((sc) => sc.claims).map((sc, i) => scenHtml(sc, i === 0)).join("\n");

  // ---- money chart
  const bmax = Math.max(...bud.map((d) => d.budget));
  const moneyChart = lineChart([["you", "var(--you)", bud.map((d) => [d.budget, d.p_win, `$${d.budget} left\nP(win league) ${pct(d.p_win)} ± ${pct(d.se)}`])]],
    "FAAB you start the auctions with", "P(win league)", [0, Math.max(bmax, 1)], [0, Math.min(1, Math.max(...bud.map((d) => d.p_win)) + 0.05)], { W: 560, H: 260 });

  // ---- rivals
  const bmr = r.bid_model;
  const rivRows = sortedBy(bmr.managers, (m) => -m.faab).map((m) =>
    `<tr${meSq(m.owner === me)}><td>${esc(m.owner)}</td><td class="num r">$${m.faab}</td>`
    + `<td class="num r">${m.n_bids} / ${m.n_chances}</td><td class="num r">${fmtFixed(m.bids_often, 2, { sign: "+" })}</td>`
    + `<td class="num r">${fmtFixed(m.bids_hard, 2, { sign: "+" })}</td></tr>`).join("");
  const pb = r.price_backtest;
  const pbIn = pb.filter((x) => x.p10 <= x.actual && x.actual <= x.p90).length;
  const pbRows = sortedBy(pb, (x) => -x.actual).slice(0, 8).map((x) =>
    `<tr><td class="num">${x.leg}</td><td>${esc(x.player)}</td><td class="num r">$${x.actual}</td>`
    + `<td class="num r">$${f0(x.median)}</td><td class="num r">$${f0(x.p10)}–$${f0(x.p90)}</td></tr>`).join("");

  // ---- math / model card
  const mr = r.model_report;
  const cop = mr.copula;
  const bt = r.backtest;
  let btTxt = "";
  if (truthy(bt)) {
    const W = bt.weeks;
    const hits = W.filter((w) => w.model_rank_of_chopped === 1).length;
    const avgP = pySum(W.map((w) => w.p_model_actual_starters)) / W.length;
    const avgU = pySum(W.map((w) => w.p_uniform)) / W.length;
    btTxt = `Replaying weeks 1–${W.length} with the rosters and starters each team actually used, the model gave the team that really got `
      + `chopped ${pct(avgP)} on average (a uniform guess gives ${pct(avgU)}) and ranked them most likely ${hits} of ${W.length} weeks. `
      + `Log-loss ${fmtFixed(bt.logloss_model, 3)} vs ${fmtFixed(bt.logloss_uniform, 3)} for uniform. Chops are noisy; this is an edge, not a crystal ball.`;
  }
  const [sz, pa] = [bmr.size, bmr.participation];
  let fitSrc, r2Txt;
  if (truthy(bmr.prior)) {
    fitSrc = `This league has only ${bmr.n_bids} bids so far, too few to fit alone, so these lean on two seasons of another `
      + "league's bids, with budgets scaled to this league's FAAB.";
    r2Txt = "";
  } else {
    fitSrc = "Fit on every bid this league has placed on chopped players, winners and losers, with every team's roster and budget "
      + "at the time, plus 50 bids' worth of another league's two seasons.";
    r2Txt = ` R² = ${pyFloat(sz.r2)}.`;
  }
  const gen = strftime(r.generated_at, "%a %b %-d, %-I:%M %p");
  const fet = strftime(r.fetched_at, "%a %b %-d, %-I:%M %p");
  const pend = !truthy(r.pending) ? ""
    : truthy(r.pending.assumed) ? ` · peek: assumes ${esc(r.pending.owner)} is chopped in week ${wk - 1}`
    : ` · auction pending for ${esc(r.pending.owner)}`;
  const weeks = r.weeks;
  const wRange = `${weeks[0]}–${weeks[weeks.length - 1]}`;

  // ---- power rankings box
  const pwRows = pw.map((x, i) =>
    `<tr${meSq(x.me)}><td class="num">${i + 1}</td><td>${esc(x.owner)}`
    + `${truthy(x.me) ? `<br><small class=sub>${pct(x.p_win_policy)} with the recommended bids</small>` : ""}</td>`
    + `<td class="num r"><b>${pct(x.p_win)}</b></td>`
    + `<td class="num r">$${x.faab}</td>`
    + `<td class="num r">${fmtG(x.ros_proj)}</td>`
    + `<td class="num r" data-tip="${esc(`Weakest projected lineup: week ${x.worst_week}, ${fmtG(x.worst_proj)} pts (byes/injuries)`)}" tabindex="0">wk ${x.worst_week} · ${f0(x.worst_proj)}</td>`
    + `<td>${riskChip(x.p_chop_now)}</td><td class="num r">${f1(x.e_weeks)}</td></tr>`).join("");
  const powerBox = `<section class="box"><h2>Power rankings <small>${fmtComma(sims.power)} seasons</small></h2><div class="inner">
  <div class="tbl"><table><thead><tr><th>#</th><th>Team</th><th class="r">Win league</th><th class="r">FAAB</th><th class="r">Lineup proj /wk</th><th class="r">Weakest week</th><th>Chop wk ${wk}</th><th class="r">Weeks survived of ${weeks.length}</th></tr></thead><tbody>${pwRows}</tbody></table></div>
  <p class="note"><b>Win league</b> plays every remaining week and auction, with every manager, you included, bidding the way they have all season. That's the fair ranking; under your name is your chance if you bid the recommended way instead. Lineup proj is the average projected best lineup over weeks ${wRange}; the weakest week is the bye-week hole most likely to get them chopped.</p>
</div></section>`;

  // ---- FAAB pace box
  const nTeams = pace.n_auctions + 2;
  const act = [[0, pace.start_total, `Season start\n${nTeams} teams · $${fmtComma(pace.start_total)}`]];
  for (const h of hist) {
    act.push([h.leg, h.left, `After week ${h.leg}\n${h.alive} alive hold $${fmtComma(h.left)}\nspent $${h.spent} · burned $${h.burned} · top price $${h.top_price}`]);
  }
  const lin = [];
  for (let kk = 0; kk <= pace.n_auctions; kk++) {
    const v = (nTeams - kk) * B0 * Math.max(0.0, 1 - kk / pace.n_auctions);
    lin.push([kk, v, `Even pace after ${kk} auctions\n$${fmtFixed(v, 0, { comma: true })}`]);
  }
  const fpts = [];
  if (last) {
    let curLeft = pace.left_now;
    fpts.push([last.leg, curLeft, `Now\n$${fmtComma(curLeft)}`]);
    if (truthy(r.pending)) curLeft -= fc.league_spend[0];
    for (let i = 1; i < weeks.length; i++) {
      curLeft -= fc.burned[i] + fc.league_spend[i];
      const left = curLeft < 0 ? 0 : curLeft; // max(cur_left, 0) keeps cur_left on a tie, like Python
      fpts.push([weeks[i - 1], left,
        `Forecast after week ${weeks[i - 1]}\n$${fmtFixed(left, 0, { comma: true })} left\nspend $${f0(fc.league_spend[i])} · burned $${f0(fc.burned[i])} · top $${f0(fc.top_price[i])}`]);
    }
  }
  const paceChart = lineChart([["actual", "var(--s3)", act], ["even-spending pace", "var(--muted)", lin], ["forecast", "var(--s4)", fpts]],
    "week", "FAAB held by alive teams", [0, r.final_week], [0, pace.start_total], {
      W: 560, H: 260, fmtY: (v) => (v >= 1000 ? `$${fmtG(v / 1000)}K` : `$${fmtG(v)}`), fmtX: (v) => fmtG(v),
    });
  const paceRows = hist.map((h) =>
    `<tr><td class="num">${h.leg}</td><td class="num r">${h.alive}</td><td class="num r">$${h.spent}</td>`
    + `<td class="num r">$${h.burned}</td><td class="num r">$${h.top_price}</td><td class="num r">${h.buyers}</td>`
    + `<td class="num r">$${fmtComma(h.left)}</td><td class="num r">$${fmtFixed(h.linear_left, 0, { comma: true })}</td></tr>`).join("");
  const tn = pace.trade_net_me ?? 0;
  const traded = tn > 0 ? ` (you received $${tn})` : tn < 0 ? ` (you sent $${-tn})` : "";
  const paceBox = `<section class="box"><h2>League FAAB pace <small>$${fmtComma(pace.start_total)} at the start</small></h2><div class="inner">
  <div class="legend"><span><i style="background:var(--s3)"></i>actual</span><span><i style="background:var(--muted)"></i>even-spending pace</span><span><i style="background:var(--s4)"></i>model forecast</span></div>
  ${paceChart}
  <div class="tbl"><table><thead><tr><th>Wk</th><th class="r">Alive</th><th class="r">Spent</th><th class="r">Burned</th><th class="r">Top price</th><th class="r">Buyers</th><th class="r">Left</th><th class="r">Even pace</th></tr></thead><tbody>${paceRows}</tbody></table></div>
  <p class="note"><b>Burned</b> is the unspent FAAB a team takes with it when it's chopped. <b>Even pace</b> means every team spends its $${B0} evenly over the season's ${pace.n_auctions} auctions. FAAB sent in trades is counted${traded}. The forecast comes from the power-ranking sims.</p>
</div></section>`;

  const L = cop.loadings, sameC = cop.same_team_corr, oppC = cop.opp_team_corr;
  // this week's numbers are worked out (sims.week and sims.lineups are null then) or, late in the week, simulated
  const pts = (se) => `±${fmtFixed(100 * se, 3)} pts`;
  const chopSims = sims.week === null ? "" : ` <small>${fmtComma(sims.week)} sims</small>`;
  const lineupSims = sims.lineups === null ? "" : ` · ${fmtComma(sims.lineups)} sims each`;
  const lineupNote = !lus.length ? "No legal lineup: some starting spot has nobody with a projection." : sims.lineups === null ? `Every lineup's risk is worked out against the same rivals, to ${pts(sims.lineups_se)}, so even small gaps between rows are real differences.`
    : "Every lineup is scored on the same simulated weeks, so even small gaps between rows are real differences, not noise.";
  const whyMc = sims.week === null
    ? "This week's chop odds are worked out, not simulated. Given how each game and each NFL team goes, every player's score is independent of the rest, so a "
      + `lineup's total has an exact distribution, and what's left is an average over how the games go (standard error ${pts(sims.week_se)}). `
    : `Too little of this week is left to work its chop odds out, so they come from ${fmtComma(sims.week)} simulated weeks. `;
  const timings = Object.entries(r.timings).map(([k, v]) => `${k} ${pyFloat(v)}s`).join(", ");
  const style = css === undefined ? "" : `<style>${css}</style>\n`;

  return `<title>${esc(me)} Chop Sheet</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=Barlow:wght@400;500;600&family=IBM+Plex+Mono:wght@400;600&display=swap">
${style}<div class="wrap">
<header class="top">
  <div><h1>${esc(me)} chop sheet</h1>
  <div class="sub">${esc(r.league)} · week ${wk} of ${r.final_week}${pend}</div></div>
  <div class="meta">FAAB $${r.faab_me} · data pulled ${fet}<br>sims run ${gen} on ${r.threads} threads</div>
</header>

<div class="board">
${liveBox}
<section class="box"><h2>The calls</h2><div class="inner"><ol class="calls">${callHtml}</ol></div></section>

${powerBox}

<section class="box"><h2>Week ${wk}: the chop line${chopSims}</h2><div class="inner">
  <div class="legend"><span><i style="background:var(--you)"></i>you</span><span><i style="background:var(--rival)"></i>lowest of the other ${st.length - 1}</span><span>bar = middle half, line = 10th–90th pct, tick = median</span></div>
  ${rc}
  <p class="note">You're chopped when your score falls below the lowest rival's. Your chop risk this week: ${riskChip(mine.p_chop_now)}</p>
</div></section>
<section class="box"><h2>Week ${wk}: lineup <small>${r.n_lineups} legal lineups${lineupSims}</small></h2><div class="inner">
  <div class="tbl"><table><thead><tr><th>#</th><th class="r">Chop risk</th><th class="r">Pts ± sd</th><th>Starters</th><th></th></tr></thead><tbody>${luHtml}</tbody></table></div>
  <p class="note">${lineupNote} Inactive starters are covered by your best eligible bench player.</p>
</div></section>

<section class="box"><h2>Free agents</h2><div class="inner">
  <div class="tbl"><table><thead><tr><th>Add</th><th>Drop</th><th class="r">Wk ${wk}</th><th class="r">ROS /wk</th><th class="r">Win league</th></tr></thead><tbody>${moveRows}</tbody></table></div>
  <p class="note">What making that move now does to your chance to win the league, over ${fmtComma(sims.claims)} seasons with every later auction played, and with anyone who has a hole free to start a free agent. These are the ones who add most to your lineups. Players dropped since the last waiver run${truthy(lv) ? ", and those whose game has started," : ""} need a claim, so they are left out.</p>
</div></section>
<section class="box"><h2>Your roster <small>projected points, weeks ${wRange}</small></h2><div class="inner">
  <div class="tbl"><table><thead><tr><th>Player</th><th>Status</th><th>Wk ${wk}</th>${weeks.map((w) => `<th class="r">${w}</th>`).join("")}</tr></thead><tbody>${rosterRows}</tbody></table></div>
</div></section>

${scenBlocks}

<section class="box"><h2>What a FAAB dollar is worth <small>${fmtComma(sims.budgets)} seasons per point</small></h2><div class="inner">
  ${moneyChart}
  <p class="note">The same seasons with a different starting budget, bidding by the same rule. The bids above already count this. Use it for trades that include FAAB.</p>
</div></section>

${paceBox}
<section class="box"><h2>Rival bidders <small>${bmr.n_bids} bids over ${fmtComma(bmr.n_rows)} chances</small></h2><div class="inner">
  <div class="tbl"><table><thead><tr><th>Manager</th><th class="r">FAAB</th><th class="r">Bids / chances</th><th class="r">Bids often</th><th class="r">Bids hard</th></tr></thead><tbody>${rivRows}</tbody></table></div>
  <p class="note"><b>Bids often</b> and <b>bids hard</b> are each manager's fitted effects (log-odds and log-dollars vs league average, shrunk toward 0). The dangerous ones have money <i>and</i> a positive score. Price check: ${pbIn} of ${pb.length} contested players this season cleared inside the model's 10th–90th range.</p>
  <div class="tbl"><table><thead><tr><th>Wk</th><th>Player</th><th class="r">Cleared</th><th class="r">Model median</th><th class="r">Model 80% range</th></tr></thead><tbody>${pbRows}</tbody></table></div>
</div></section>

<section class="box"><h2>The math: scores</h2><div class="inner math">
  <h3>The chop</h3>
  <p>Each week, the lowest score among the alive teams is chopped. Your weekly risk is the probability that your total is below the minimum of the others, which depends on the whole joint distribution, not just averages:</p>
  <div class="eq">P(chop) = P( S_you &lt; min_j S_j )
S_team  = Σ_slots score(starter, or first available bench sub)</div>
  <h3>One player's week</h3>
  <p>Fitted on ${fmtComma(cop.n_obs)} projected-vs-actual player weeks (last season plus this one). For each position and projection level, the empirical distribution of actual ÷ projected gives the quantile function, so busts, in-game injuries and boom weeks all come straight from data. Projections were unbiased in every bucket.</p>
  <div class="eq">score_i = proj_i · R_pos(u_i ; proj_i)
          R = empirical quantiles of actual ÷ projected
u_i     = Φ( a_pos · F_team + √(1 − a_pos²) · ε_i )
F_team  = √g · G_game + √(1 − g) · T_team
a = QB ${pyFloat(L.QB)}, RB ${pyFloat(L.RB)}, WR ${pyFloat(L.WR)}, TE ${pyFloat(L.TE)}     g = ${pyFloat(cop.game_share)}</div>
  <p>Measured residual correlations: QB–WR ${pyFloat(sameC["QB-WR"])}, QB–TE ${pyFloat(sameC["QB-TE"])}, RB–RB ${pyFloat(sameC["RB-RB"])} (committees cannibalize), opposing QBs ${pyFloat(oppC["QB-QB"])} (shootouts). Future weeks add a random-walk drift in each player's level (sd 0.10 per week, log scale) and a 6.4% weekly chance of a new absence (QB 8.6%): one in eight lasts the season (QB one in five), the rest two weeks on average (QB a week and a half).</p>
</div></section>

<section class="box"><h2>The math: bids</h2><div class="inner math">
  <h3>Rivals' bids</h3>
  <div class="eq">gain_ji = mean over the next 4 wks of
          max(0, proj_iw − weakest starter i could replace on team j)
rank_i         = i's place in the chopped roster by average gain
cap_j          = min(j's FAAB, richest other team's FAAB + $1)
P(j bids)      = logistic(${pyFloat(pa.a0)} + ${pyFloat(pa.a_log1p_gain)}·ln(1+gain) ${pyFloatSigned(pa.a_log_rank)}·ln(rank) + v_j)
ln(bid | bids) = ${pyFloat(sz.b0)} + ${pyFloat(sz.b_gain)}·gain + ${pyFloat(sz.b_log_cap)}·ln(cap_j) ${pyFloatSigned(sz.b_log_rank)}·ln(rank) + u_j + e
                 never above cap_j
                 sd(e) = ${pyFloat(sz.sigma)}</div>
  <p>${fitSrc} Each extra lineup point a week raises a typical bid by about ${f0(100 * (2.71828 ** sz.b_gain - 1))}%, and the best player on the roster draws about ${f1(2 ** -sz.b_log_rank)}× what the second best does. Everyone can see what the others have left, so nobody bids more than it takes to beat the richest of them.${r2Txt}</p>
  <h3>Your bids</h3>
  <p>Sleeper FAAB is a sealed first-price auction, run from the highest bid down until your money is gone. Each bid is the best answer to F(b), the exact chance that b beats every rival, with the player's worth and the money's worth in one unit, your log chance to win the league:</p>
  <div class="eq">b* = argmax_b  F(b) · [ V − (M(B) − M(B − b)) ]
V  = Σ_weeks  g_w( E max(0, proj_w − the starter he'd replace by then) )
M  = what the money buys in the auctions still to come, bidding this way there too</div>
  <p>g_w(x) is how much x more points raise the log chance to get through week w: the first points help most, and a week you'd survive anyway has little to give. It, the starters you'd have by then and M come from pilot seasons of this league. Not bidding is worth the chance that he's left for $0.</p>
</div></section>

<section class="box"><h2>The math: checks</h2><div class="inner math">
  <h3>What is worked out and what is simulated</h3>
  <p>${whyMc}The rest of the season is simulated: rosters, lineups, chops and auctions feed on each other. Every set of claims and every free-agent move is scored on the same seasons, which makes the differences between them sharper than more seasons would.</p>
${btTxt ? `  <h3>Past weeks</h3>\n  <p>${btTxt}</p>\n` : ""}  <h3>Known gaps</h3>
  <p>The bidding rule beats every fixed multiple of a typical bid in these sims. Replayed against the real bids of two seasons of a 17-team league, its teams outscored ones bidding 1.5× typical and did about as well as ones bidding 0.75×: two seasons can't separate those. So read a gain in win chance as the sims' answer, not a measured one.</p>
  <p>The chance to get a player is a guide too. In those auctions bids it gave 50–75% won 44% of the time, and long shots it gave under 25% won 35%.</p>
  <p>Rivals are assumed to start their max-projection lineup and to keep bidding the way they have. When someone wins a player without a spot for him, the sims drop whoever his lineups would miss least. Projections for later weeks are today's.</p>
  <p>Timings for this run: ${timings}.</p>
</div></section>

</div>
</div>
<div id="tip" role="tooltip"></div>
<script>${JS}</script>
`;
}
