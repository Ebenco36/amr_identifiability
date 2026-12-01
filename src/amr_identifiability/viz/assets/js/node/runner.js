/* Node entry point: load the shared core and render modules, then run one job from stdin.
 *
 *   node runner.js <module files...> < job.json
 *
 * Jobs (job.action):
 *   "analyse"  catalogue, recovery and self-masking for each model, for the parity tests
 *   "figure"   a figure as SVG or PDF, for Explorer.save() in Python
 */
"use strict";
const fs = require("fs");
const vm = require("vm");

for (const file of process.argv.slice(2)) vm.runInThisContext(fs.readFileSync(file, "utf8"), { filename: file });
const MG = globalThis.MG;
const job = JSON.parse(fs.readFileSync(0, "utf8"));

const setList = (s) => MG.sorted(s);

function analyse(model) {
  const g = MG.Graph.fromPayload(model);
  const cat = new MG.Catalogue(g);
  const pairs = cat.pairs.map((p) => ({
    x: p.x,
    y: p.y,
    adjacent: p.adjacent,
    separators: p.separators.map(setList),
    testable: p.testable.map(setList),
  }));
  const localMarkov = {};
  for (const n of cat.nodes) {
    const lm = cat.localMarkov(n);
    localMarkov[n] = lm ? lm.toString() : null;
  }
  const out = { key: model.key, pairs, localMarkov, selfMasking: g.selfMasking(), validate: g.validate() };
  out.rFactorisation = MG.recovery.rFactorisationProblems(g);
  if (g.partiallyObserved.has("Yk")) {
    out.recovery = MG.recovery
      .findRecovery(g, "Yk", { maxCovariates: 3, limit: 5 })
      .map((r) => ({ order: r.order, covariates: r.covariates, functional: r.functional }));
  }
  if (job.statements) {
    out.statements = job.statements.map((t) => {
      const s = MG.Statement.parse(t);
      try {
        s.check(g);
      } catch (e) {
        return null;
      }
      const implied = MG.dsep.implies(g, s);
      let open = null;
      if (s.x.size === 1 && s.y.size === 1) open = MG.dsep.paths(g, [...s.x][0], [...s.y][0], s.z, { onlyOpen: true, maxPaths: 1, maxLength: 64 }).paths.length;
      return { implied, open, testable: MG.Statement.testable(g, s), recorded: MG.Statement.recordedForm(g, s) };
    });
  }
  return out;
}

function figure() {
  const model = job.model || { ...MG.parse.graphText(job.text, { name: job.name }).spec, key: "text" };
  const g = MG.Graph.fromPayload(model);
  const positions = new Map(model.nodes.map((n) => [n.id, { x: n.x, y: n.y }]));
  const hidden = new Set(job.hiddenRoles || []);
  let highlight = null;
  const caption = [];
  if (job.statement) {
    const s = MG.Statement.parse(job.statement).check(g);
    const implied = MG.dsep.implies(g, s);
    const openEdges = new Set();
    let openCount = 0, truncated = false;
    if (!implied) {
      for (const a of s.x) for (const b of s.y) {
        const r = MG.dsep.paths(g, a, b, s.z, { onlyOpen: true, maxPaths: 200 });
        openCount += r.paths.length;
        truncated = truncated || r.truncated;
        for (const p of r.paths) for (let i = 0; i < p.path.length - 1; i++) {
          const [u, v] = p.forward[i] ? [p.path[i], p.path[i + 1]] : [p.path[i + 1], p.path[i]];
          openEdges.add(MG.scene.edgeKey(u, v));
        }
      }
    }
    highlight = { x: s.x, y: s.y, z: s.z, openEdges, dim: job.dim !== false };
    caption.push(...MG.scene.statementCaption(g, s, { implied, openCount, truncated }));
  }
  const scene = MG.scene.buildScene({ graph: g, positions, hiddenRoles: hidden, highlight, legend: job.legend !== false, title: job.title || null, caption: job.caption === false ? [] : caption, spacing: job.spacing === undefined ? "auto" : job.spacing });
  if (job.format === "svg") return MG.svgWriter.toSvg(scene, { title: job.title || g.name });
  if (job.format === "pdf") return MG.pdfWriter.toPdf(scene, { title: job.title || g.name });
  throw new Error(`unknown figure format ${job.format}`);
}

function parseTexts() {
  return job.texts.map((t) => {
    try {
      const r = MG.parse.graphText(t);
      return { format: r.format, spec: r.spec, warnings: r.warnings };
    } catch (e) {
      return { error: e.message };
    }
  });
}

function gallery() {
  return MG.gallery.ENTRIES.map((e) => {
    const spec = MG.gallery.load(e.key);
    return { key: e.key, group: e.group, name: e.name, expect: e.expect || {}, note: e.note || null, spec };
  });
}

/** A graph from a job: a gallery key, text, or a payload model. */
function graphOf(src) {
  if (src.gallery) return MG.Graph.fromPayload(MG.gallery.load(src.gallery));
  if (src.text) return MG.Graph.fromPayload(MG.parse.graphText(src.text).spec);
  return MG.Graph.fromPayload(src.model);
}

function recoverAll() {
  return job.items.map((item) => {
    const g = graphOf(item);
    const out = { classify: null, theorem2: null, testability: null, results: [] };
    try {
      const c = MG.missing.classify(g);
      out.classify = { mechanism: c.mechanism, mcar: c.mcar, vmar: c.vmar };
      const t2 = MG.missing.theorem2(g);
      out.theorem2 = { applies: t2.applies, recoverable: t2.recoverable, violations: t2.violations.map((v) => v.text) };
      // the testability catalogue enumerates every minimal separator: exponential on large graphs,
      // so callers that only want recovery switch it off (job.testability === false)
      const t = job.testability === false ? null : MG.missing.testability(g);
      const fl = MG.missing.fullLaw(g);
      out.fullLaw = { identified: fl.identified, witnesses: fl.witnesses, text: fl.text };
      if (t) out.testability = { untestable: t.untestable.map((u) => ({ statement: u.statement.toString(), theorem4: u.theorem4 })), vmar: t.vmar.testable, mcar: t.mcar.testable };
    } catch (e) {
      out.error = e.message;
    }
    for (const q of item.queries || []) {
      try {
        const limited = MG.limited(job.timeLimitMs ?? null, () => MG.missing.recover(g, q.target, q.given || [], { ignoreTheorem3: !!job.ignoreTheorem3, deep: !!(job.deep || q.deep) }));
        if (limited.timedOut) {
          out.results.push({ target: q.target, given: q.given || [], recoverable: null, method: null, timedOut: true,
            reason: `No verdict within ${job.timeLimitMs / 1000} s: the search was stopped, which says nothing about recoverability.` });
          continue;
        }
        const r = limited.value;
        const proof = MG.missing.theorem3(g, new Set(q.target), new Set(q.given || []));
        out.results.push({ usesDo: !!(r.rfactorisation && r.rfactorisation.factors.some((f) => f.viaDo)), theorem3: proof ? proof.text : null, target: q.target, given: q.given || [], recoverable: r.recoverable, method: r.method, expr: r.expr || null, text: r.expr ? MG.expr.toText(r.expr) : null, reason: r.reason, completeCases: r.completeCases, availableCases: r.availableCases, noSelfCensoring: r.noSelfCensoring ? { conditions: r.noSelfCensoring.conditions.map((c) => ({ variable: c.variable, statement: c.statement.pretty(), holds: c.holds })) } : null });
      } catch (e) {
        out.results.push({ target: q.target, given: q.given || [], error: e.message });
      }
    }
    return out;
  });
}

// Every recovery criterion on its own, for one query: what each theorem says, not only the first that
// succeeds (recover() stops there). Each criterion runs under its own time limit; a stopped search is
// "undecided", never "not recoverable".
function criteria() {
  const ms = job.timeLimitMs ?? 30000;
  const txt = (e) => (e ? MG.expr.toText(e) : null);
  const pretty = (s) => (s && s.pretty ? s.pretty() : s && s.toString ? s.toString() : s);
  return job.items.map((item) => {
    const g = graphOf(item);
    const T = new Set(item.target), S = new Set(item.given || []);
    const sep = MG.missing.makeSep(g);
    const run = (name, paper, fn) => {
      try {
        const r = MG.limited(ms, fn);
        if (r.timedOut) return { criterion: name, paper, verdict: "undecided", detail: `stopped after ${ms / 1000} s: says nothing either way` };
        return { criterion: name, paper, ...r.value };
      } catch (e) {
        return { criterion: name, paper, verdict: "error", detail: String(e.message || e) };
      }
    };
    const out = [];
    out.push(run("Corollary 2(b): available cases", "Mohan, Pearl & Tian 2013", () => {
      const c = MG.missing.corollary2(g, T, S, sep).available;
      return c.holds ? { verdict: "recovers", formula: txt(c.expr), detail: `holds: ${pretty(c.statement)}` }
                     : { verdict: "does not apply", detail: `needs ${pretty(c.statement)}, which the graph does not imply` };
    }));
    out.push(run("Corollary 2(a): complete cases", "Mohan, Pearl & Tian 2013", () => {
      const c = MG.missing.corollary2(g, T, S, sep).complete;
      return c.holds ? { verdict: "recovers", formula: txt(c.expr), detail: `holds: ${pretty(c.statement)}` }
                     : { verdict: "does not apply", detail: `needs ${pretty(c.statement)}, which the graph does not imply` };
    }));
    out.push(run("Theorem 1: sequential (ordered) factorisation", "Mohan & Pearl 2021", () => {
      // pure Theorem 1: no factor may be recovered by another criterion (maxDepth 0)
      const r = MG.missing.theorem1(g, T, S, sep, { maxDepth: 0 });
      if (!r) return { verdict: "does not apply", detail: "no admissible order: every order needs a factor whose variable is not independent of its indicators" };
      const steps = (r.steps || []).map((st) => `P(${st.variable}${st.given && st.given.length ? " | " + MG.sorted(st.given).join(", ") : ""}) ${st.recoverability ? "needs " + pretty(st.recoverability) : "is fully observed"}`);
      return { verdict: "recovers", formula: txt(r.expr), detail: steps.join("; ") };
    }));
    out.push(run("Theorem 2: R-factorisation of the joint", "Mohan & Pearl 2021", () => {
      const t2 = MG.missing.theorem2(g);
      const rf = MG.missing.rFactorisation(g, sep);
      if (rf && rf.expr) return { verdict: "recovers", formula: `joint law: ${txt(rf.expr)} (then marginalised)`,
        detail: (rf.factors || []).map((f) => `P(${f.indicator || f.R || "R"} = 0 | ${MG.sorted(f.given || f.S || []).join(", ")})${f.viaDo ? " via do()" : ""}`).join("; ") || "every indicator's factor is observable" };
      return { verdict: "does not apply", detail: t2.violations.length ? t2.violations.map((v) => v.text).join("; ") : "no order of the indicators makes every factor observable" };
    }));
    out.push(run("Theorem 3: non-recoverability", "Mohan & Pearl 2021", () => {
      const p = MG.missing.theorem3(g, T, S);
      return p ? { verdict: "proves not recoverable", detail: p.text } : { verdict: "does not apply", detail: "no variable is adjacent to its own indicator, or joined to it by a path of conditioned colliders" };
    }));
    out.push(run("Criss-cross", "Nabi & Bhattacharya 2023, Theorem 3", () => {
      const c = MG.missing.crissCross(g, T, S);
      return c ? { verdict: "proves not recoverable", detail: c.text } : { verdict: "does not apply", detail: "no criss-cross among the query's variables (or the query is conditional)" };
    }));
    out.push(run("Recovery by intervention on indicators", "Mohan & Pearl 2021, Section 3.3", () => {
      if (!MG.causal) return { verdict: "unavailable" };
      const v = MG.causal.interventionRoute(g, [...T], [], [...S]);
      return v ? { verdict: "recovers", formula: txt(v.expr), detail: `intervene on ${v.R.join(", ")}, then identify with the ID algorithm` }
               : { verdict: "does not apply", detail: "no set of indicators whose intervention turns the query into an identified one" };
    }));
    out.push(run("Do-calculus with proxies (mixed reasoning)", "Mohan & Pearl 2021, Appendix A.2", () => {
      if (!MG.hybrid) return { verdict: "unavailable" };
      const ent = (v) => [v, v];
      const h = MG.hybrid.recoverPlain(g, [...T].map(ent), [...S].map(ent));
      return h ? { verdict: "recovers", formula: txt(h.expr), detail: `${(h.steps || []).length} rewriting steps` }
               : { verdict: "does not apply", detail: "the rewriting rules reach no observed-data expression" };
    }));
    out.push(run("No self-censoring: the full law", "Nabi, Bhattacharya & Shpitser 2020", () => {
      const n = MG.missing.noSelfCensoring(g, sep);
      if (!n) return { verdict: "does not apply", detail: "no partially observed variable" };
      const failing = n.conditions.filter((c) => !c.holds).map((c) => pretty(c.statement));
      return n.holds ? { verdict: "recovers", formula: n.expr ? `full law p(V, R): ${txt(n.expr)}`.slice(0, 600) : null, detail: "no indicator depends on its own variable given everything else recorded" }
                     : { verdict: "does not apply", detail: `fails: ${failing.join("; ")}` };
    }));
    out.push(run("Fixing indicators (propensities by intervention)", "Bhattacharya et al. 2020; Guo & Nabi 2026", () => {
      const f = MG.missing.fixing(g, sep);
      if (!f || !f.applies) return { verdict: "does not apply", detail: (f && f.reason) || "no partially observed variable, or a latent variable reaches an indicator" };
      return f.identified ? { verdict: "recovers", detail: `every propensity identified, in the order ${f.order.join(", ")}` }
                          : { verdict: "does not apply", detail: `not identified: ${Object.entries(f.failed || {}).map(([k, v]) => `${k}: ${v}`).join("; ")}` };
    }));
    out.push(run("Fixing schedule", "Bhattacharya et al. 2020, Propositions 1-2", () => {
      const sol = MG.schedule.solve(g, { full: false });
      if (!sol.applies) return { verdict: "does not apply", detail: sol.reason };
      return sol.identified ? { verdict: "recovers", detail: "every indicator's propensity has a fixing schedule" }
                            : { verdict: "does not apply", detail: `no schedule for ${(Array.isArray(sol.failed) ? sol.failed.map((f) => (typeof f === "string" ? f : f.indicator || f.R || JSON.stringify(f))) : Object.keys(sol.failed || {})).join(", ")}` };
    }));
    out.push(run("Engine: the first criterion that succeeds", "all of the above, in order", () => {
      const r = MG.missing.recover(g, [...T], [...S], { deep: true });
      return { verdict: r.recoverable === true ? "recovers" : r.recoverable === false ? "proves not recoverable" : "undecided",
               method: r.method, formula: txt(r.expr), detail: r.reason };
    }));
    return out;
  });
}

function effects() {
  const setList = (s) => MG.sorted(s);
  return job.items.map((item) => {
    const g = graphOf(item);
    return (item.queries || []).map((q) => {
      try {
        const r = MG.causal.effect(g, q.X, q.Y, q.Z || []);
        const out = { X: r.X, Y: r.Y, Z: r.Z, identifiable: r.identifiable, recoverable: r.recoverable, method: r.method || null,
          expr: r.expr || null, text: r.expr ? MG.expr.toText(r.expr) : null, idExpr: r.idExpr || null, reason: r.reason || null, theorem4: r.theorem4 || null, theorem6: r.theorem6 || null,
          hedge: r.hedge ? { F: setList(r.hedge.F), Fprime: setList(r.hedge.Fprime) } : null, trace: (r.trace || []).map((t) => `${t.line}: ${t.text}`) };
        if (r.adjustment) {
          out.adjustment = { exists: r.adjustment.exists, minimal: r.adjustment.minimal.map(setList), optimal: r.adjustment.optimal ? setList(r.adjustment.optimal) : null };
          out.adjustmentExprs = r.adjustment.minimal.map((Zs) => MG.causal.adjustmentFormula(r.X, r.Y, Zs));
          if (r.adjustment.optimal) out.optimalExpr = MG.causal.adjustmentFormula(r.X, r.Y, r.adjustment.optimal);
        }
        if (r.frontDoor) {
          out.frontDoor = r.frontDoor.map(setList);
          out.frontDoorExprs = r.frontDoor.map((M) => MG.causal.frontDoorFormula(r.X[0], r.Y[0], M));
        }
        if (r.instruments) out.instruments = r.instruments;
        return out;
      } catch (e) {
        return { X: q.X, Y: q.Y, Z: q.Z || [], error: e.message };
      }
    });
  });
}

function hybridSteps() {
  const g = graphOf(job);
  const r = MG.hybrid.recoverDo(g, job.A, job.B, job.D || [], job.opts || {});
  return r ? r.steps.map((st) => ({ rule: st.rule, query: st.query, A: st.A, B: st.B, D: st.D, expr: st.expr, text: MG.expr.toText(st.expr) })) : null;
}

function rawIdc() {
  const g = graphOf(job);
  const out = [];
  for (const S of job.observedSets) {
    const O = g.ids.filter((n) => {
      if (g.latent.has(n)) return false;
      if (g.partiallyObserved.has(n)) return S.includes(n);
      if (g.proxies.has(n)) return !S.includes(n.slice(0, -5)) && job.keepProxies.includes(n);
      return true;
    });
    const valueOf = new Map([...job.A, ...job.B, ...job.D]);
    const symbol = (n) => (valueOf.has(n) && typeof valueOf.get(n) === "string" ? valueOf.get(n) : MG.hybrid.defaultSymbol(g, n));
    const constants = Object.fromEntries([...job.A, ...job.B, ...job.D].filter(([, v]) => typeof v === "number"));
    try {
      const r = MG.causal.idc(MG.ADMG.project(g, O), job.A.map(([n]) => n), job.D.map(([n]) => n), job.B.map(([n]) => n), { symbol, constants, rank: (n) => (g.proxies.has(n) ? 1 : 0) });
      out.push({ S, O, expr: r.expr, text: MG.expr.toText(r.expr) });
    } catch (e) {
      out.push({ S, O, error: e.message });
    }
  }
  return out;
}

/** Jobs for the data-testing parity tests (tests/test_datatest_page.py). */
function datatest() {
  const D = MG.datatest;
  return job.items.map((it) => {
    if (it.kind === "chisqUpper") return it.points.map(([x, df]) => D.chisqUpper(x, df));
    const graph = it.model ? MG.Graph.fromPayload(it.model) : null;
    if (it.kind === "layers") return D.layers(graph, it.target, { layerMs: it.layerMs ?? null });
    if (it.kind === "claims") {
      const { claims } = D.claims(graph);
      return claims.map((c) => ({ x: c.x, y: c.y, testable: c.testable, statement: c.statement.toString(), recorded: c.recorded, spec: c.spec }));
    }
    if (it.kind === "simulate") return D.simulate(graph, it.n, { seed: it.seed || 1 });
    const csv = it.csv;
    const prepared = D.prepare(graph, csv, it.mapping || D.guessMapping(graph, csv.columns), { cluster: it.cluster || null });
    const g = prepared.graph;
    if (it.kind === "tests") {
      const rows = D.sampleRows(prepared, { onePerCluster: false });
      return it.statements.map((text) => {
        const s = MG.Statement.parse(text);
        return D.testOne(prepared.data, D.testSpec(g, s), rows, { permutations: it.permutations || 0, seed: 1 });
      });
    }
    if (it.kind === "estimateLayers") {
      const lay = D.layers(g, it.target);
      return D.estimateLayers(prepared, it.target, lay, { bootstrap: it.bootstrap || 0, seed: 1 });
    }
    if (it.kind === "estimate") {
      const rec = MG.missing.recover(g, [it.target], []);
      const est = D.estimate(prepared, it.target, rec, { bootstrap: it.bootstrap || 0, seed: 1 });
      return { recoverable: rec.recoverable, text: rec.expr ? MG.expr.toText(rec.expr) : null, ...est, collapsed: prepared.collapsed, latentAdded: prepared.latentAdded };
    }
    throw new Error(`unknown datatest item ${it.kind}`);
  });
}

/** Chart specs for the chart tests (tests/test_figures.py). */
function chartspec() {
  const theme = job.theme;
  return job.items.map((it) => {
    if (it.kind === "percentFormat") return it.ranges.map(([lo, hi]) => MG.chartspec.percentFormat(lo, hi));
    if (it.kind === "forest") return MG.chartspec.forest(theme, it.mode, it.rows, "t", "s");
    if (it.kind === "testStrip") return MG.chartspec.testStrip(theme, it.mode, it.families, it.results, "t", "s");
    if (it.kind === "sensitivity") return MG.chartspec.sensitivity(theme, it.mode, it.curves, "t", "s", { completeCase: it.completeCase || {} });
    throw new Error(`unknown chartspec item ${it.kind}`);
  });
}

if (job.action === "chartspec") process.stdout.write(JSON.stringify(chartspec()));
else if (job.action === "datatest") process.stdout.write(JSON.stringify(datatest()));
else if (job.action === "rawidc") process.stdout.write(JSON.stringify(rawIdc()));
else if (job.action === "hybrid") process.stdout.write(JSON.stringify(hybridSteps()));
else if (job.action === "latex") process.stdout.write(JSON.stringify(job.exprs.map((e) => MG.expr.toLatex(e))));
else if (job.action === "effect") process.stdout.write(JSON.stringify(effects()));
else if (job.action === "schedule") process.stdout.write(JSON.stringify(job.items.map((item) => {
  const g = graphOf(item);
  const sol = MG.schedule.solve(g, { full: !!item.full });
  if (!sol.applies) return { applies: false, reason: sol.reason };
  const out = { applies: true, identified: sol.identified, failed: sol.failed, schedules: sol.schedules };
  if (sol.identified) {
    out.target = MG.schedule.targetLaw(sol);
    if (item.full) {
      const Rs = MG.sorted(g.indicators);
      out.full = [];
      for (let m = 0; m < 1 << Rs.length; m++) {
        const pattern = Object.fromEntries(Rs.map((r, i) => [r, (m >> i) & 1]));
        out.full.push({ pattern, expr: MG.schedule.fullLaw(sol, pattern) });
      }
    }
  }
  return out;
})));
else if (job.action === "attrition") process.stdout.write(JSON.stringify(job.items.map((item) => {
  const g = graphOf(item);
  const t4 = MG.causal.attritionTheorem4(g, item.X, item.Y);
  const sa = MG.causal.simpleAttrition(g, item.X, item.Y);
  return { theorem4: t4 ? { W: t4.W, Z: t4.Z, expr: t4.expr } : null, simple: !!sa, inducing: sa ? sa.path : null };
})));
else if (job.action === "recover") process.stdout.write(JSON.stringify(recoverAll()));
else if (job.action === "criteria") process.stdout.write(JSON.stringify(criteria()));
else if (job.action === "fixing") process.stdout.write(JSON.stringify(job.items.map((item) => {
  const g = graphOf(item);
  const f = MG.missing.fixing(g, MG.missing.makeSep(g));
  return f ? { applies: f.applies, reason: f.reason || null, identified: f.identified || false, order: f.order || [], propensities: f.propensities || {}, failed: f.failed || {} } : { applies: false, reason: "no partially observed variables" };
})));
else if (job.action === "analyse") process.stdout.write(JSON.stringify(job.models.map(analyse)));
else if (job.action === "parse") process.stdout.write(JSON.stringify(parseTexts()));
else if (job.action === "gallery") process.stdout.write(JSON.stringify(gallery()));
else if (job.action === "figure") {
  const out = figure();
  process.stdout.write(job.format === "pdf" ? Buffer.from(MG.pdfWriter.toBytes(out)) : out);
}
else throw new Error(`unknown action ${job.action}`);
