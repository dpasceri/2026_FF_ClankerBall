// This week's lineups when starters sit (sim.js's WeekFill), against the plain definition: a manager who sees who is
// out plays his best legal lineup, keeps the starters he picked, and uses nobody twice.
import { test } from "node:test";
import assert from "node:assert/strict";
import { bestLineup, eligible } from "../src/league.js";
import { Rng } from "../src/rng.js";
import { WeekFill, week0Chunk } from "../src/sim.js";
import { liveRaw, syntheticRaw } from "./synthetic.js";
import { tapRun } from "./tap.js";

const POS = ["QB", "RB", "WR", "TE"];

/** A league-free universe: n players with random positions and projections, slots as given, some tagged. */
function universe(rng, slots, n) {
  const pos = Array.from({ length: n }, (_, i) => (i < 8 ? ["QB", "RB", "RB", "WR", "WR", "TE", "RB", "WR"][i] : POS[Math.floor(rng.random() * 4)]));
  const width = (s) => (POS.includes(s) ? 0 : s === "FLEX" ? 3 : 4);
  return { n, pos, proj: pos.map(() => 1 + 19 * rng.random()), p_out: Float32Array.from(pos, () => (rng.random() < 0.6 ? 0.3 : 0)), started: new Uint8Array(n), anyLocked: false,
    posBit: Uint8Array.from(pos, (p) => 1 << POS.indexOf(p)), slotBits: Uint8Array.from(slots, (s) => POS.reduce((m, p, i) => m | (eligible(s, p) ? 1 << i : 0), 0)),
    fillOrder: Uint8Array.from(slots.map((_, k) => k).sort((a, b) => width(slots[a]) - width(slots[b]) || a - b)) };
}

for (const slots of [["QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "FLEX"], ["SUPER_FLEX", "FLEX", "QB", "RB", "WR", "TE"]]) {
  test(`with starters missing, a lineup is refilled as a manager would (${slots.join(" ")})`, () => {
    const rng = new Rng(8), S = slots.length;
    for (let rep = 0; rep < 60; rep++) {
      const U = universe(rng, slots, 15), ids = U.pos.map((_, i) => i), order = Int32Array.from([...ids].sort((a, b) => U.proj[b] - U.proj[a]));
      const best = (ok) => bestLineup(slots, ids.filter(ok).map((i) => [U.proj[i], i, U.pos[i]]));
      const bySlot = (lu) => { const free = slots.map((_, k) => k), row = new Int32Array(S).fill(U.n); for (const [s, i] of lu) { const k = free.splice(free.findIndex((k) => slots[k] === s), 1)[0]; if (i !== null) row[k] = i; } return row; };
      // the projection-optimal lineup, and one a manager got wrong (best lineup without three random players)
      const skip = new Set([0, 1, 2].map(() => Math.floor(rng.random() * U.n))), rows = new Int32Array([...bySlot(best(() => true)), ...bySlot(best((i) => !skip.has(i)))]);
      const F = new WeekFill(U, S, rows, [order], [0, 0]);
      for (let d = 0; d < 40; d++) {
        const avail = Uint8Array.from([...U.p_out, 1], (p) => (rng.random() < p ? 0 : 1));
        avail[U.n] = 0;
        const out = F.resolve(avail), sum = (r) => [...r].reduce((t, i) => t + (i < U.n ? U.proj[i] : 0), 0);
        const want = best((i) => avail[i]).reduce((t, [, i]) => t + (i === null ? 0 : U.proj[i]), 0);
        assert.ok(Math.abs(sum(out.subarray(0, S)) - want) < 1e-9, "the best lineup stays the best lineup of those available");
        for (let r = 0; r < 2; r++) {
          const row = [...out.subarray(r * S, (r + 1) * S)], men = row.filter((i) => i < U.n);
          assert.equal(new Set(men).size, men.length, "nobody plays twice");
          row.forEach((i, k) => assert.ok(i === U.n || (avail[i] && eligible(slots[k], U.pos[i])), "everyone plays, where he may"));
          for (const i of rows.subarray(r * S, (r + 1) * S)) if (i < U.n && avail[i]) assert.ok(men.includes(i), "a starter who plays stays in");
        }
      }
    }
  });
}

test("this week's sims: shared bookkeeping for my variants equals scoring each one on its own", async () => {
  for (const raw of [syntheticRaw(), liveRaw()]) {
    const { sent } = await tapRun(raw, 5), U = { ...sent.U, p_out: sent.U.p_out.map((_, i) => (i % 3 ? 0 : 0.4)) }, P = sent.now, S = P.S;
    const a = week0Chunk(U, P, 1, 3000, 9);
    assert.equal(a.chops.reduce((x, y) => x + y), 3000, "one team is chopped per sim");
    for (const v of [0, 1, 2, Math.floor(P.V / 2), P.V - 1]) { // the same sims with variant v as my roster
      const n = P.now, rows = n.rows.slice(), orders = [...n.orders];
      rows.set(n.mine.subarray(v * S, (v + 1) * S), P.me_t * S);
      orders[P.me_t] = n.mineOrders[v];
      const b = week0Chunk(U, { ...P, now: { ...n, rows, orders, extra: new Int32Array(P.V).fill(-1) } }, 1, 3000, 9);
      assert.equal(a.firstOut[v], b.chops[P.me_t], `variant ${v}`);
    }
  }
});
