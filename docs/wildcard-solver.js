// Wildcard solver for wildcard.html. Runs as a Web Worker so the page stays responsive while HiGHS works.
//
// Model (the same one used for the GW17 wildcard study): pick a fixed 15 for the next H gameweeks and,
// jointly, the best legal XI and captain in each of those weeks.
//   maximise  Σ_t w_t · Σ_i P_it · (b·x_i + (1−b)·y_it + c_it)
//   x_i  in the 15        (2 GKP, 5 DEF, 5 MID, 3 FWD, at most 3 per club, cost ≤ budget)
//   y_it starts in week t (11 a week, 1 GKP, 3–5 DEF, 2–5 MID, 1–3 FWD, y ≤ x)
//   c_it captain in week t (1 a week, c ≤ y)
// b is a small bench weight so the solver still cares a little about the four subs; w_t discounts later weeks.
// Kept players cost their selling price, new ones the current price; the page works that out and sends `cost`.

const HIGHS_VERSION = "1.16.1";
const HIGHS_CDN = `https://cdn.jsdelivr.net/npm/highs@${HIGHS_VERSION}/build/`;
const SHAPE = { GKP: [2, 1, 1], DEF: [5, 3, 5], MID: [5, 2, 5], FWD: [3, 1, 3] };

// players: [{id, pos, team, cost, pts:[per week]}]; opts: {budget, lock:[ids], benchW, disc}
function buildLP(players, opts) {
  const H = players[0].pts.length, b = opts.benchW ?? 0.1, disc = opts.disc ?? 1;
  const w = Array.from({ length: H }, (_, t) => Math.pow(disc, t));
  const x = i => `x${i}`, y = (i, t) => `y${i}_${t}`, c = (i, t) => `c${i}_${t}`;
  const term = (k, v) => `${k >= 0 ? "+" : "-"} ${Math.abs(k).toFixed(4)} ${v}`;
  const obj = [], rows = [], bin = [];
  players.forEach((p, i) => {
    let kx = 0;
    for (let t = 0; t < H; t++) {
      const v = (p.pts[t] || 0) * w[t];
      kx += b * v;
      obj.push(term((1 - b) * v, y(i, t)), term(v, c(i, t)));
      bin.push(y(i, t), c(i, t));
    }
    obj.push(term(kx, x(i))); bin.push(x(i));
  });
  const sumOf = (ids, f) => ids.map(i => `+ ${f(i)}`).join(" ");
  const all = players.map((_, i) => i);
  let r = 0; const add = s => rows.push(` r${r++}: ${s}`);
  add(`${sumOf(all, x)} = 15`);
  add(`${players.map((p, i) => `+ ${p.cost.toFixed(1)} ${x(i)}`).join(" ")} <= ${opts.budget.toFixed(2)}`);
  for (const [pos, [n, lo, hi]] of Object.entries(SHAPE)) {
    const ids = all.filter(i => players[i].pos === pos);
    if (ids.length < n) throw new Error(`Not enough ${pos} candidates`);
    add(`${sumOf(ids, x)} = ${n}`);
    for (let t = 0; t < H; t++) { add(`${sumOf(ids, i => y(i, t))} >= ${lo}`); add(`${sumOf(ids, i => y(i, t))} <= ${hi}`); }
  }
  const clubs = {}; players.forEach((p, i) => (clubs[p.team] = clubs[p.team] || []).push(i));
  for (const ids of Object.values(clubs)) if (ids.length > 3) add(`${sumOf(ids, x)} <= 3`);
  const lock = new Set(opts.lock || []);
  players.forEach((p, i) => { if (lock.has(p.id)) add(`${x(i)} = 1`); });
  for (let t = 0; t < H; t++) {
    add(`${sumOf(all, i => y(i, t))} = 11`);
    add(`${sumOf(all, i => c(i, t))} = 1`);
    all.forEach(i => { add(`${y(i, t)} - ${x(i)} <= 0`); add(`${c(i, t)} - ${y(i, t)} <= 0`); });
  }
  // LP format wants short lines; wrap long expressions
  const wrap = s => s.replace(/((?:\S+\s+){40})/g, "$1\n  ");
  return `Maximize\n obj: ${wrap(obj.join(" "))}\nSubject To\n${rows.map(wrap).join("\n")}\nBinary\n ${wrap(bin.join(" "))}\nEnd\n`;
}

function readSolution(players, res) {
  const H = players[0].pts.length, on = k => (res.Columns[k]?.Primal ?? 0) > 0.5;
  const squad = [], xi = [], cap = [];
  players.forEach((p, i) => { if (on(`x${i}`)) squad.push(p.id); });
  for (let t = 0; t < H; t++) {
    xi.push(players.filter((_, i) => on(`y${i}_${t}`)).map(p => p.id));
    cap.push(players.find((_, i) => on(`c${i}_${t}`))?.id ?? null);
  }
  return { squad, xi, cap, objective: res.ObjectiveValue };
}

function solvePlan(highs, players, opts) {
  const res = highs.solve(buildLP(players, opts), { output_flag: false, mip_rel_gap: 0.0005, time_limit: opts.timeLimit ?? 30 });
  if (!/Optimal|Time limit/i.test(res.Status) || !res.Columns) return { error: res.Status === "Infeasible" ? "infeasible" : res.Status };
  return readSolution(players, res);
}

if (typeof module === "object" && module.exports) {
  module.exports = { buildLP, readSolution, solvePlan };
} else if (typeof importScripts === "function") {
  // Worker: {jobs:[{key, players, opts}]} → one {key, result} message per plan, then {done:true}
  let ready = null;
  const load = () => ready || (ready = (importScripts(HIGHS_CDN + "highs.js"), Module({ locateFile: f => HIGHS_CDN + f })));
  self.onmessage = async e => {
    try {
      const highs = await load();
      for (const job of e.data.jobs) {
        const t0 = Date.now();
        let result;
        try { result = solvePlan(highs, job.players, job.opts); } catch (err) { result = { error: String(err.message || err) }; }
        result.ms = Date.now() - t0;
        self.postMessage({ key: job.key, result });
      }
      self.postMessage({ done: true });
    } catch (err) {
      self.postMessage({ fatal: String(err.message || err) });
    }
  };
}
