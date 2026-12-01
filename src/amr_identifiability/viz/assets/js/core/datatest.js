/* MG.datatest: check a graph against a data table, then recover a prevalence.
 *
 * The browser version of amr_identifiability.data_check (which runs the dagitty R package):
 *
 *   1. prepare      map table columns to nodes; nodes without a column become latent; a
 *                   partially observed variable that is never missing becomes fully observed
 *   2. claims       every pair of recorded nodes the graph separates, in a form recorded data can
 *                   test (Mohan & Pearl 2021, Theorems 4–5), from the page's catalogue
 *   3. testOne      DAGitty's stratified chi-square test (dagitty::ciTest, type "cis.chisq"):
 *                   the same statistic, degrees of freedom and RMSEA, plus a permutation p-value
 *                   that stays valid when strata are small; holm() corrects for many tests
 *   4. estimate     the engine's recovery formula evaluated on the table (plug-in and logistic
 *                   factors) next to the complete-case estimate, with a cluster bootstrap
 *   simulate        data from a random model of any graph, for learning
 *
 * The test suite checks the statistic, p-value and RMSEA against dagitty in R, and the claims
 * against dagitty's impliedConditionalIndependencies. Nothing here touches the page or the network.
 */
(function (MG) {
  "use strict";

  // ---------------------------------------------------------------- random numbers

  /** A seeded generator of numbers in [0, 1) (mulberry32). */
  function rng(seed = 1) {
    let a = seed >>> 0 || 1;
    return () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /** A Poisson(1) count (Knuth's method). */
  function poisson1(rand) {
    const L = Math.exp(-1);
    let k = 0, p = 1;
    do {
      k++;
      p *= rand();
    } while (p > L);
    return k - 1;
  }

  /** One replicate of the Poisson cluster bootstrap: each cluster's rows repeated Poisson(1)
   *  times (the same estimator as weighting them by that count; prevalence.poisson_replicates). */
  function poissonRows(groups, rand) {
    const rows = [];
    for (const g of groups) {
      const k = poisson1(rand);
      for (let j = 0; j < k; j++) for (const i of g) rows.push(i);
    }
    return rows;
  }

  function shuffleInPlace(arr, rand, from = 0, to = arr.length) {
    for (let i = to - 1; i > from; i--) {
      const j = from + Math.floor(rand() * (i - from + 1));
      const t = arr[i];
      arr[i] = arr[j];
      arr[j] = t;
    }
    return arr;
  }

  // ---------------------------------------------------------------- CSV

  const MISSING = new Set(["", "na", "nan", "null", "none", "."]);
  const isMissing = (v) => v === null || v === undefined || MISSING.has(String(v).trim().toLowerCase());

  /** Parse CSV (or tab-separated) text: {columns, rows}. Handles quoted fields. */
  function parseCSV(text) {
    const src = String(text).replace(/^﻿/, "");
    const firstLine = src.slice(0, src.indexOf("\n") === -1 ? src.length : src.indexOf("\n"));
    const delim = (firstLine.match(/\t/g) || []).length > (firstLine.match(/,/g) || []).length ? "\t" : ",";
    const rows = [];
    let row = [], field = "", quoted = false;
    for (let i = 0; i < src.length; i++) {
      const c = src[i];
      if (quoted) {
        if (c === '"') {
          if (src[i + 1] === '"') { field += '"'; i++; }
          else quoted = false;
        } else field += c;
      } else if (c === '"') quoted = true;
      else if (c === delim) { row.push(field); field = ""; }
      else if (c === "\n" || c === "\r") {
        if (c === "\r" && src[i + 1] === "\n") i++;
        row.push(field);
        field = "";
        if (row.length > 1 || row[0] !== "") rows.push(row);
        row = [];
      } else field += c;
    }
    if (field !== "" || row.length) { row.push(field); rows.push(row); }
    if (!rows.length) throw new Error("the file is empty");
    const columns = rows[0].map((c) => c.trim());
    const dup = columns.find((c, i) => columns.indexOf(c) !== i);
    if (dup) throw new Error(`column ${dup} appears twice`);
    const body = rows.slice(1);
    const bad = body.findIndex((r) => r.length !== columns.length);
    if (bad !== -1) throw new Error(`row ${bad + 2} has ${body[bad].length} fields, the header has ${columns.length}`);
    return { columns, rows: body };
  }

  function columnValues(csv, name) {
    const j = csv.columns.indexOf(name);
    if (j === -1) throw new Error(`no column ${name}`);
    return csv.rows.map((r) => r[j]);
  }

  /** Integer codes for a column: {codes (−1 = missing), labels}. Numeric labels sort numerically. */
  function encode(values) {
    const present = [...new Set(values.filter((v) => !isMissing(v)).map((v) => String(v).trim()))];
    const numeric = present.every((v) => v !== "" && !isNaN(Number(v)));
    present.sort(numeric ? (a, b) => Number(a) - Number(b) : (a, b) => (a < b ? -1 : a > b ? 1 : 0));
    const index = new Map(present.map((v, i) => [v, i]));
    const codes = new Int32Array(values.length);
    for (let i = 0; i < values.length; i++) codes[i] = isMissing(values[i]) ? -1 : index.get(String(values[i]).trim());
    return { codes, labels: present };
  }

  // ---------------------------------------------------------------- mapping columns to nodes

  /** The nodes a table can supply: fully and partially observed variables (indicators follow). */
  function variables(graph) {
    return MG.sorted([...graph.fullyObserved, ...graph.partiallyObserved]);
  }

  /** A first guess at which column holds each variable and indicator, by name. */
  function guessMapping(graph, columns) {
    const has = new Set(columns);
    const lower = new Map(columns.map((c) => [c.toLowerCase(), c]));
    const find = (...names) => {
      for (const n of names) if (has.has(n)) return n;
      for (const n of names) if (lower.has(n.toLowerCase())) return lower.get(n.toLowerCase());
      return null;
    };
    const mapping = {};
    for (const v of variables(graph)) {
      const partial = graph.partiallyObserved.has(v);
      mapping[v] = {
        column: partial ? find(v + MG.PROXY_SUFFIX, v) : find(v),
        indicator: partial ? find(MG.R_PREFIX + v) : null,
      };
    }
    return mapping;
  }

  /**
   * Build the analysis graph and coded data.
   *   mapping[v] = {column, indicator}: the column with v's recorded values (blank = missing) and,
   *   for a partially observed v, optionally a column with R_v (1 = missing).
   * Returns {graph, data, latentAdded, collapsed, problems, n, cluster}.
   * data: Map(column name in the analysis graph -> {codes, labels}); a partially observed X
   * appears as X_star (−1 where missing) and R_X (0/1).
   */
  function prepare(graph, csv, mapping, { cluster = null } = {}) {
    const problems = [];
    const hidden = new Set(), collapsed = [], data = new Map();
    const n = csv.rows.length;
    for (const v of variables(graph)) {
      const m = mapping[v] || {};
      if (!m.column) {
        hidden.add(v);
        if (graph.partiallyObserved.has(v)) [MG.R_PREFIX + v, v + MG.PROXY_SUFFIX].forEach((x) => hidden.add(x));
        continue;
      }
      const enc = encode(columnValues(csv, m.column));
      const empty = enc.codes.reduce((s, c) => s + (c < 0 ? 1 : 0), 0);
      if (!graph.partiallyObserved.has(v)) {
        if (empty) problems.push({ node: v, text: `${v} is fully observed in the graph, but ${MG.plural(empty, "row")} of ${m.column} are empty. Make ${v} partially observed (drop Missingness R on it in the Build panel), or fill the gaps.` });
        data.set(v, enc);
        continue;
      }
      let r = new Int32Array(n);
      for (let i = 0; i < n; i++) r[i] = enc.codes[i] < 0 ? 1 : 0;
      if (m.indicator) {
        const given = columnValues(csv, m.indicator).map((x) => String(x).trim());
        const bad = given.findIndex((x, i) => !((x === "1" && r[i] === 1) || (x === "0" && r[i] === 0)));
        if (bad !== -1) problems.push({ node: v, text: `${m.indicator} must be 1 exactly where ${m.column} is empty (R = 1 means missing); row ${bad + 2} disagrees.` });
      }
      const rName = MG.R_PREFIX + v, star = v + MG.PROXY_SUFFIX;
      const lone = graph.parents(rName).size === 0 && [...graph.children(rName)].every((c) => c === star) && graph.children(star).size === 0;
      if (!empty && lone) {
        collapsed.push(v);
        data.set(v, enc);
      } else {
        data.set(star, enc);
        data.set(rName, { codes: r, labels: ["0", "1"] });
      }
    }
    const drop = new Set(collapsed.flatMap((v) => [MG.R_PREFIX + v, v + MG.PROXY_SUFFIX]));
    const ag = new MG.Graph({
      nodes: graph.ids.filter((id) => !drop.has(id)),
      edges: graph.edges.filter(([a, b]) => !drop.has(a) && !drop.has(b)),
      latent: [...graph.latent, ...hidden].filter((id) => !drop.has(id)),
      name: graph.name,
      key: graph.key + ":data",
    });
    let clusterCodes = null;
    if (cluster) clusterCodes = encode(columnValues(csv, cluster)).codes;
    return { graph: ag, data, n, latentAdded: MG.sorted(hidden), collapsed: MG.sorted(collapsed), problems, cluster: clusterCodes };
  }

  /** One row per cluster (chosen at random), or every row. */
  function sampleRows(prepared, { onePerCluster = true, seed = 1 } = {}) {
    const n = prepared.n;
    const all = Int32Array.from({ length: n }, (_, i) => i);
    if (!onePerCluster || !prepared.cluster) return all;
    const order = shuffleInPlace(Array.from(all), rng(seed));
    const seen = new Set(), keep = [];
    for (const i of order) {
      const c = prepared.cluster[i];
      if (c < 0 || !seen.has(c)) { seen.add(c); keep.push(i); }
    }
    return Int32Array.from(keep.sort((a, b) => a - b));
  }

  // ---------------------------------------------------------------- what the graph claims

  const column = (g, node) => (g.partiallyObserved.has(node) ? node + MG.PROXY_SUFFIX : node);

  /** The test of a testable statement: columns and the indicators fixed at 0. */
  function testSpec(g, s) {
    const fixed = new Set([...s.involved].filter((v) => g.partiallyObserved.has(v)).map((v) => MG.R_PREFIX + v));
    if (!MG.subset(fixed, s.z)) throw new Error(`not in a testable form: ${s}`);
    return {
      x: [...s.x].map((v) => column(g, v)),
      y: [...s.y].map((v) => column(g, v)),
      z: MG.sorted([...s.z].filter((v) => !fixed.has(v)).map((v) => column(g, v))),
      where: MG.sorted(fixed),
    };
  }

  function untestableReason(g, x, y) {
    for (const [a, b] of [[x, y], [y, x]])
      if (a === MG.R_PREFIX + b && g.partiallyObserved.has(b))
        return `${b} against its own indicator is never testable (Theorem 4): ${b} is unseen exactly when ${a} = 1`;
    return "every set that separates them needs a partially observed variable without its indicator, or the indicator is one of the pair, so recorded data cannot check it";
  }

  /**
   * One claim per pair of recorded variables and indicators that the graph separates:
   * {x, y, statement, testable, recorded, spec, reason, minimal}. The tested set is the first
   * minimal separating set that contains the needed indicators (Catalogue.testable).
   */
  function claims(g, catalogue = new MG.Catalogue(g)) {
    const out = [];
    let adjacent = 0, inseparable = 0;
    for (const p of catalogue.pairs) {
      if (g.proxies.has(p.x) || g.proxies.has(p.y)) continue;
      if (p.adjacent) { adjacent++; continue; }
      if (!p.separable) { inseparable++; continue; }
      const minimal = new MG.Statement([p.x], [p.y], p.separators[0]);
      if (p.testable.length) {
        const s = new MG.Statement([p.x], [p.y], p.testable[0]);
        const asStated = p.separators.some((z) => MG.setEq(z, p.testable[0]));
        out.push({ x: p.x, y: p.y, statement: s, minimal, testable: true, recorded: MG.Statement.recordedForm(g, s), spec: testSpec(g, s),
          reason: asStated ? "every partially observed variable has its indicator in the set (Theorem 5)" : "tested with the indicators of its partially observed variables added (Theorem 5)" });
      } else out.push({ x: p.x, y: p.y, statement: minimal, minimal, testable: false, recorded: null, spec: null, reason: untestableReason(g, p.x, p.y) });
    }
    return { claims: out, adjacent, inseparable };
  }

  /**
   * The independences an ordered-factorisation formula (Theorem 1) uses, each with its
   * testability (mirrors dagitty_bridge.formula_assumptions). Null for other formula shapes.
   */
  function formulaAssumptions(g, expr) {
    const body = expr.t === "sum" ? expr.body : expr;
    const factors = body.t === "P" ? [body] : body.t === "prod" && body.factors.every((f) => f.t === "P") ? body.factors : null;
    if (!factors) return null;
    const unstar = (c) => (c.endsWith(MG.PROXY_SUFFIX) && g.partiallyObserved.has(c.slice(0, -MG.PROXY_SUFFIX.length)) ? c.slice(0, -MG.PROXY_SUFFIX.length) : c);
    const out = [], earlier = new Set();
    for (const f of [...factors].reverse()) {
      const target = new Set(f.vars.map(([c]) => unstar(c)));
      const given = new Set(f.given.filter(([c]) => !g.indicators.has(c)).map(([c]) => unstar(c)));
      const fixed = MG.sorted(f.given.filter(([c, v]) => g.indicators.has(c) && v === 0).map(([c]) => c));
      const structural = [...earlier].filter((v) => !given.has(v) && !target.has(v));
      const add = (s) => out.push(assess(g, s));
      if (structural.length) add(new MG.Statement(target, structural, given));
      fixed.forEach((r, k) => add(new MG.Statement(target, [r], [...given, ...fixed.slice(0, k)])));
      target.forEach((t) => earlier.add(t));
    }
    return out;
  }

  /** Testability of one statement (Theorems 4–5), adding indicators when the separation survives. */
  function assess(g, s) {
    const sides = new Set([...s.x, ...s.y]);
    const holds = MG.dsep.implies(g, s);
    for (const v of sides) if (g.partiallyObserved.has(v) && sides.has(MG.R_PREFIX + v))
      return { statement: s, holds, testable: false, reason: `${v} against its own indicator is never testable (Theorem 4): ${v} is unseen exactly when R_${v} = 1` };
    if ([...s.involved].some((v) => g.latent.has(v))) return { statement: s, holds, testable: false, reason: "involves a variable that is not in the data" };
    const needed = new Set([...s.involved].filter((v) => g.partiallyObserved.has(v)).map((v) => MG.R_PREFIX + v));
    const clash = [...needed].filter((r) => sides.has(r));
    if (clash.length) return { statement: s, holds, testable: false, reason: `its variables are seen only when ${clash.join(", ")} = 0, but that is the variable being tested` };
    const t = MG.subset(needed, s.z) ? s : new MG.Statement(s.x, s.y, [...s.z, ...needed]);
    if (t !== s && !(holds && MG.dsep.implies(g, t))) return { statement: s, holds, testable: false, reason: "adding the indicators of its partially observed variables opens a path, so recorded data cannot check it" };
    return { statement: s, holds, testable: true, test: t, recorded: MG.Statement.recordedForm(g, t), spec: testSpec(g, t), reason: t === s ? "testable as stated (Theorem 5)" : "testable with the indicators added (Theorem 5)" };
  }

  // ---------------------------------------------------------------- statistics

  function lnGamma(x) {
    const c = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
    let y = x, tmp = x + 5.5;
    tmp -= (x + 0.5) * Math.log(tmp);
    let ser = 1.000000000190015;
    for (const k of c) ser += k / ++y;
    return -tmp + Math.log((2.5066282746310005 * ser) / x);
  }

  /** P(chi-square with df degrees of freedom > x): the regularised upper incomplete gamma Q(df/2, x/2). */
  function chisqUpper(x, df) {
    if (df <= 0) return 1;
    if (x <= 0) return 1;
    const a = df / 2, z = x / 2, gln = lnGamma(a);
    if (z < a + 1) {
      let ap = a, sum = 1 / a, del = sum;
      for (let n = 0; n < 10000; n++) {
        ap += 1;
        del *= z / ap;
        sum += del;
        if (Math.abs(del) < Math.abs(sum) * 1e-15) break;
      }
      return Math.max(0, 1 - sum * Math.exp(-z + a * Math.log(z) - gln));
    }
    let b = z + 1 - a, c = 1 / 1e-300, d = 1 / b, hh = d;
    for (let i = 1; i < 10000; i++) {
      const an = -i * (i - a);
      b += 2;
      d = an * d + b;
      if (Math.abs(d) < 1e-300) d = 1e-300;
      c = b + an / c;
      if (Math.abs(c) < 1e-300) c = 1e-300;
      d = 1 / d;
      const del = d * c;
      hh *= del;
      if (Math.abs(del - 1) < 1e-15) break;
    }
    return Math.exp(-z + a * Math.log(z) - gln) * hh;
  }

  /** Rows that a test uses: every fixed indicator 0 and every tested column present. */
  function testRows(data, spec, rows) {
    const cols = [...spec.x, ...spec.y, ...spec.z].map((c) => data.get(c).codes);
    const fixed = spec.where.map((c) => data.get(c).codes);
    const keep = [];
    for (const i of rows) {
      if (fixed.some((r) => r[i] !== 0)) continue;
      if (cols.some((c) => c[i] < 0)) continue;
      keep.push(i);
    }
    return keep;
  }

  /**
   * The stratified table behind a test. Strata are the observed combinations of the
   * conditioning columns. Within each stratum, x and y are recoded 0..k-1.
   */
  function strata(data, spec, rows) {
    const x = data.get(spec.x[0]).codes, y = data.get(spec.y[0]).codes;
    const zs = spec.z.map((c) => data.get(c).codes);
    const index = new Map(), groups = [];
    for (const i of rows) {
      const key = zs.map((z) => z[i]).join(",");
      if (!index.has(key)) { index.set(key, groups.length); groups.push({ xs: [], ys: [] }); }
      const gr = groups[index.get(key)];
      gr.xs.push(x[i]);
      gr.ys.push(y[i]);
    }
    const kx = data.get(spec.x[0]).labels.length, ky = data.get(spec.y[0]).labels.length;
    return { groups, kx, ky };
  }

  /** DAGitty's per-stratum Pearson statistic (dagitty:::.chisq.test), or null for a degenerate stratum. */
  function stratumChisq(xs, ys, kx, ky, counts) {
    counts.fill(0);
    const n = xs.length;
    for (let i = 0; i < n; i++) counts[xs[i] * ky + ys[i]]++;
    const sx = new Float64Array(kx), sy = new Float64Array(ky);
    for (let a = 0; a < kx; a++) for (let b = 0; b < ky; b++) { sx[a] += counts[a * ky + b]; sy[b] += counts[a * ky + b]; }
    let rx = 0, ry = 0;
    for (const v of sx) if (v > 0) rx++;
    for (const v of sy) if (v > 0) ry++;
    if (rx < 2 || ry < 2) return null;
    let stat = 0;
    for (let a = 0; a < kx; a++) {
      if (!sx[a]) continue;
      for (let b = 0; b < ky; b++) {
        if (!sy[b]) continue;
        const e = (sx[a] * sy[b]) / n, o = counts[a * ky + b];
        stat += ((o - e) * (o - e)) / e;
      }
    }
    return { stat, df: (rx - 1) * (ry - 1), n };
  }

  const rmseaOf = (stat, df, n) => (stat === 0 ? 0 : Math.sqrt(Math.max(stat / df - 1, 0) / (n - 1)));

  /**
   * DAGitty's statistic, degrees of freedom and RMSEA (dagitty:::.ci.test.chisq). With strata,
   * DAGitty averages the per-stratum RMSEA; it calls weighted.mean(x, weights = n), but R's
   * argument is `w`, so the weights are ignored and the mean is unweighted. That is reproduced
   * here so the numbers equal DAGitty's.
   */
  function chisq(table) {
    const { groups, kx, ky } = table;
    const counts = new Float64Array(kx * ky);
    let stat = 0, df = 0, wsum = 0, rsum = 0;
    const valid = [];
    for (const gr of groups) {
      const r = stratumChisq(gr.xs, gr.ys, kx, ky, counts);
      if (!r) continue;
      valid.push(gr);
      stat += r.stat;
      df += r.df;
      rsum += rmseaOf(r.stat, r.df, r.n);
      wsum += 1;
    }
    return { stat, df, rmsea: wsum ? rsum / wsum : 0, valid };
  }

  /**
   * One test: DAGitty's chi-square test with its asymptotic p-value and a permutation p-value
   * (x permuted within strata; while fewer than 10 permuted statistics reach the observed one,
   * ten times as many permutations are run, up to maxPermutations).
   */
  function testOne(data, spec, rows, { permutations = 999, maxPermutations = 99999, seed = 1 } = {}) {
    const used = testRows(data, spec, rows);
    const out = { n: used.length, spec };
    for (const c of [...spec.x, ...spec.y]) {
      const levels = new Set(used.map((i) => data.get(c).codes[i]));
      if (levels.size < 2) return { ...out, note: `${c} has one value in these records, so nothing can be tested` };
    }
    const table = strata(data, spec, used);
    const res = chisq(table);
    Object.assign(out, { x2: res.stat, df: res.df, rmsea: res.rmsea, strata: table.groups.length });
    if (!res.df) return { ...out, p: 1, note: "no stratum has both variables varying (df = 0), so nothing can be tested" };
    out.p = chisqUpper(res.stat, res.df);
    out.sparse = out.n < 5 * res.df;
    if (permutations > 0) {
      const rand = rng(seed);
      const { kx, ky } = table;
      const counts = new Float64Array(kx * ky);
      const groups = res.valid.map((gr) => ({ xs: Int32Array.from(gr.xs), ys: Int32Array.from(gr.ys) }));
      let hits = 0, done = 0, target = permutations;
      const observed = res.stat - 1e-9 * Math.max(1, res.stat);
      for (;;) {
        for (; done < target; done++) {
          let s = 0;
          for (const gr of groups) {
            shuffleInPlace(gr.xs, rand);
            s += stratumChisq(gr.xs, gr.ys, kx, ky, counts).stat;
          }
          if (s >= observed) hits++;
        }
        if (hits >= 10 || target >= maxPermutations) break;
        target = Math.min(maxPermutations, 10 * (target + 1) - 1);
      }
      out.pPerm = (1 + hits) / (1 + done);
      out.permutations = done;
    }
    return out;
  }

  /** Holm's step-down adjustment. */
  function holm(ps) {
    const order = ps.map((p, i) => [p, i]).sort((a, b) => a[0] - b[0]);
    const adj = new Array(ps.length);
    let running = 0;
    order.forEach(([p, i], rank) => {
      running = Math.max(running, Math.min(1, (ps.length - rank) * p));
      adj[i] = running;
    });
    return adj;
  }

  /** Fill in pUsed (permutation p when there is one) and pHolm for a list of test results. */
  function adjust(results, alpha = 0.05) {
    const informative = results.filter((r) => r && r.df);
    informative.forEach((r) => { r.pUsed = r.pPerm !== undefined ? r.pPerm : r.p; });
    holm(informative.map((r) => r.pUsed)).forEach((p, k) => {
      informative[k].pHolm = p;
      informative[k].rejected = p < alpha;
    });
    return results;
  }

  // ---------------------------------------------------------------- estimating a prevalence

  class PositivityError extends Error {}

  /** A joint frequency table over coded columns; an empty proxy is the extra last level. */
  class Table {
    constructor(columns, codes, levels, rows) {
      this.columns = columns;
      this.levels = levels; // levels per column including the empty level for proxies
      this.strides = [];
      let size = 1;
      for (let j = columns.length - 1; j >= 0; j--) { this.strides[j] = size; size *= levels[j]; }
      this.counts = new Float64Array(size);
      for (const i of rows) {
        let k = 0;
        for (let j = 0; j < columns.length; j++) k += codes[j][i] * this.strides[j];
        this.counts[k]++;
      }
      this.total = rows.length;
      this.axis = new Map(columns.map((c, j) => [c, j]));
      this._marginals = new Map();
    }

    marginal(cols) {
      const key = cols.join("\u0001");
      if (this._marginals.has(key)) return this._marginals.get(key);
      const js = cols.map((c) => this.axis.get(c));
      const lv = js.map((j) => this.levels[j]);
      const out = new Map();
      for (let k = 0; k < this.counts.length; k++) {
        const v = this.counts[k];
        if (!v) continue;
        let key2 = "";
        for (const j of js) key2 += Math.floor(k / this.strides[j]) % this.levels[j] + ",";
        out.set(key2, (out.get(key2) || 0) + v);
      }
      const m = { lv, cells: out };
      this._marginals.set(key, m);
      return m;
    }

    prob(event) {
      const cols = Object.keys(event).sort();
      if (!cols.length) return 1;
      const m = this.marginal(cols);
      return (m.cells.get(cols.map((c) => event[c]).join(",") + ",") || 0) / this.total;
    }

    conditional(event, given) {
      for (const c of Object.keys(event)) if (c in given && given[c] !== event[c]) return 0;
      const den = this.prob(given);
      if (den <= 0) throw new PositivityError(`no records with ${Object.entries(given).map(([c, v]) => `${c} = ${v}`).join(", ")}`);
      return this.prob({ ...given, ...event }) / den;
    }
  }

  /** Conditionals of binary results from main-effects logistic regressions (see prevalence.LogisticTable). */
  class LogisticTable {
    constructor(table, codes, rows, ridge = 1e-4) {
      this.table = table;
      this.codes = codes;
      this.rows = rows;
      this.ridge = ridge;
      this.fits = new Map();
    }

    prob(event) {
      return this.table.prob(event);
    }

    observedLevels(c) {
      const j = this.table.axis.get(c);
      return this.table.levels[j] - (c.endsWith(MG.PROXY_SUFFIX) ? 1 : 0);
    }

    conditional(event, given) {
      const regressors = Object.keys(given).filter((c) => !c.startsWith(MG.R_PREFIX)).sort();
      const ev = Object.keys(event);
      if (ev.length !== 1 || !regressors.length || this.observedLevels(ev[0]) !== 2) return this.table.conditional(event, given);
      const col = ev[0];
      const select = Object.keys(given).filter((c) => c.startsWith(MG.R_PREFIX)).sort().map((c) => [c, given[c]]);
      const key = JSON.stringify([col, regressors, select]);
      if (!this.fits.has(key)) this.fits.set(key, this._fit(col, regressors, select));
      const fit = this.fits.get(key);
      if (!fit) return this.table.conditional(event, given);
      let eta = fit.beta[0];
      fit.dummies.forEach(([j, lvl], k) => { if (given[regressors[j]] === lvl) eta += fit.beta[k + 1]; });
      const p1 = 1 / (1 + Math.exp(-eta));
      return event[col] === 1 ? p1 : 1 - p1;
    }

    _fit(col, regressors, select) {
      const ax = this.table.axis, cd = this.codes;
      const yj = ax.get(col);
      const use = Array.from(this.rows).filter((i) => select.every(([c, v]) => cd[ax.get(c)][i] === v)
        && cd[yj][i] < 2 && regressors.every((c) => cd[ax.get(c)][i] < this.observedLevels(c)));
      if (use.length < 2) return null;
      const dummies = [];
      regressors.forEach((c, j) => { for (let l = 1; l < this.observedLevels(c); l++) dummies.push([j, l]); });
      const X = use.map((i) => [1, ...dummies.map(([j, l]) => (cd[ax.get(regressors[j])][i] === l ? 1 : 0))]);
      const y = use.map((i) => (cd[yj][i] === 1 ? 1 : 0));
      return { beta: logistic(X, y, this.ridge), dummies };
    }
  }

  function solve(A, b) {
    const n = b.length, M = A.map((row, i) => [...row, b[i]]);
    for (let c = 0; c < n; c++) {
      let piv = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
      [M[c], M[piv]] = [M[piv], M[c]];
      const d = M[c][c] || 1e-300;
      for (let r = 0; r < n; r++) {
        if (r === c) continue;
        const f = M[r][c] / d;
        if (f) for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
      }
    }
    return M.map((row, i) => row[n] / (row[i] || 1e-300));
  }

  /** Newton–Raphson for a ridge-penalised logistic regression (intercept unpenalised). */
  function logistic(X, y, ridge, iterations = 50) {
    const p = X[0].length, n = y.length;
    const beta = new Array(p).fill(0);
    const pen = new Array(p).fill(ridge * n);
    pen[0] = 0;
    for (let it = 0; it < iterations; it++) {
      const grad = new Array(p).fill(0), hess = Array.from({ length: p }, () => new Array(p).fill(0));
      for (let i = 0; i < n; i++) {
        let eta = 0;
        for (let k = 0; k < p; k++) eta += X[i][k] * beta[k];
        const pi = 1 / (1 + Math.exp(-MG.clamp(eta, -30, 30))), w = pi * (1 - pi);
        for (let a = 0; a < p; a++) {
          if (!X[i][a]) continue;
          grad[a] += X[i][a] * (y[i] - pi);
          for (let b = 0; b < p; b++) if (X[i][b]) hess[a][b] += w * X[i][a] * X[i][b];
        }
      }
      for (let a = 0; a < p; a++) { grad[a] -= pen[a] * beta[a]; hess[a][a] += pen[a] + 1e-10; }
      const step = solve(hess, grad);
      let big = 0;
      for (let a = 0; a < p; a++) { beta[a] += step[a]; big = Math.max(big, Math.abs(step[a])); }
      if (big < 1e-10) break;
    }
    return beta;
  }

  /** The symbol for the target's value: the formula's one free symbol (a column can also carry
   *  a copy that a ratio's denominator sums over, so the column alone does not say). */
  function targetSymbol(expr, target) {
    const free = [...MG.expr.freeSymbols(expr)];
    if (free.length === 1) return free[0];
    if (free.includes(target)) return target;
    throw new Error(`the formula for P(${target}) has free symbols ${free.join(", ")}; expected one`);
  }

  /** Columns an estimand reads, with the symbols bound to each. */
  function bindings(expr, out = new Map()) {
    if (expr.t === "P") for (const part of ["vars", "given"]) for (const [c, v] of expr[part] || []) {
      if (!out.has(c)) out.set(c, new Set());
      if (typeof v === "string") out.get(c).add(v);
    }
    if (expr.t === "sum") bindings(expr.body, out);
    if (expr.t === "prod") expr.factors.forEach((f) => bindings(f, out));
    if (expr.t === "add") expr.terms.forEach((f) => bindings(f, out));
    if (expr.t === "frac") { bindings(expr.num, out); bindings(expr.den, out); }
    return out;
  }

  /** The estimand's value (mirrors amr_identifiability.estimand.evaluate, zero-weight rule included). */
  function evaluate(expr, table, values, domains) {
    const free = new Map(), memo = new Map();
    let ids = 0;
    const idOf = new Map();
    const freeOf = (e) => {
      if (!free.has(e)) free.set(e, MG.sorted(MG.expr.freeSymbols(e)));
      return free.get(e);
    };
    const val = (v, env) => {
      if (typeof v === "string") {
        if (!(v in env)) throw new Error(`symbol ${v} has no value`);
        return env[v];
      }
      return v;
    };
    const go = (e, env) => {
      if (!idOf.has(e)) idOf.set(e, ids++);
      const key = idOf.get(e) + ":" + freeOf(e).map((s) => env[s]).join(",");
      if (!memo.has(key)) memo.set(key, compute(e, env));
      return memo.get(key);
    };
    const compute = (e, env) => {
      switch (e.t) {
        case "one": return 1;
        case "P": {
          if (e.do && e.do.length) throw new Error("the estimand still contains do()");
          const ev = {}, gv = {};
          for (const [c, v] of e.vars) ev[c] = val(v, env);
          for (const [c, v] of e.given) gv[c] = val(v, env);
          return Object.keys(gv).length ? table.conditional(ev, gv) : table.prob(ev);
        }
        case "sum": {
          const grids = e.over.map((s) => domains[s] || [0, 1]);
          let total = 0;
          const rec = (k, env2) => {
            if (k === grids.length) { total += go(e.body, env2); return; }
            for (const v of grids[k]) rec(k + 1, { ...env2, [e.over[k]]: v });
          };
          rec(0, env);
          return total;
        }
        case "prod": {
          let out = 1, undefinedErr = null;
          for (const f of e.factors) {
            let v;
            try {
              v = go(f, env);
            } catch (err) {
              if (!(err instanceof PositivityError) || f.t !== "P") throw err;
              undefinedErr = err;
              continue;
            }
            if (v === 0) return 0;
            out *= v;
          }
          if (undefinedErr) throw undefinedErr;
          return out;
        }
        case "frac": {
          const den = go(e.den, env);
          if (den === 0) throw new PositivityError("division by zero in the estimand");
          return go(e.num, env) / den;
        }
        case "add": return e.terms.reduce((s, f) => s + go(f, env), 0);
        default: throw new Error(`unknown expression node ${e.t}`);
      }
    };
    return go(expr, { ...values });
  }

  /**
   * P(target = level) from the data with the formula `recovery.expr` (from MG.missing.recover on the
   * analysis graph). Returns complete-case, plug-in and logistic estimates, with bootstrap intervals
   * when `bootstrap` > 0 (a Poisson bootstrap of clusters when the data have a cluster column, else of rows).
   */
  function estimate(prepared, target, recovery, { bootstrap = 0, seed = 1, level = 0.95, value = 1 } = {}) {
    const { data, n } = prepared;
    const star = target + MG.PROXY_SUFFIX, rName = MG.R_PREFIX + target;
    const y = data.get(star) || data.get(target), r = data.get(rName);
    if (!y) throw new Error(`no data for ${target}`);
    const positive = y.labels.indexOf(String(value)) !== -1 ? y.labels.indexOf(String(value)) : y.labels.length - 1;
    const allRows = Int32Array.from({ length: n }, (_, i) => i);
    const cc = (rows) => {
      let k = 0, s = 0;
      for (const i of rows) if (y.codes[i] >= 0 && (!r || r.codes[i] === 0)) { k++; s += y.codes[i] === positive ? 1 : 0; }
      return { k, mean: k ? s / k : NaN };
    };
    const base = cc(allRows);
    const out = { target, level: y.labels[positive], n, nObserved: base.k, completeCase: base.mean, intervals: {}, undefinedShare: {}, bootstrap };
    if (!recovery || !recovery.expr) return out;
    const expr = recovery.expr;
    const bind = bindings(expr);
    const columns = [...bind.keys()];
    for (const c of columns) if (!data.has(c)) throw new Error(`the formula reads ${c}, which the data do not have`);
    const codes = columns.map((c) => {
      const d = data.get(c), k = d.labels.length;
      return Int32Array.from(d.codes, (v) => (v < 0 ? k : v));
    });
    const levels = columns.map((c) => data.get(c).labels.length + (c.endsWith(MG.PROXY_SUFFIX) ? 1 : 0));
    const domains = {};
    columns.forEach((c) => { for (const s of bind.get(c)) domains[s] = Array.from({ length: data.get(c).labels.length }, (_, i) => i); });
    const symbol = targetSymbol(expr, target);
    const once = (rows, which) => {
      const t = new Table(columns, codes, levels, rows);
      const tab = which === "plugin" ? t : new LogisticTable(t, codes, rows);
      return evaluate(expr, tab, { [symbol]: positive }, domains);
    };
    const attempt = (rows, which) => {
      try {
        return once(rows, which);
      } catch (e) {
        if (e instanceof PositivityError) return NaN;
        throw e;
      }
    };
    out.plugin = attempt(allRows, "plugin");
    if (Number.isNaN(out.plugin)) { out.pluginNote = "not defined: a stratum the formula needs has no records"; out.plugin = null; }
    out.logistic = attempt(allRows, "logistic");
    if (Number.isNaN(out.logistic)) out.logistic = null;
    if (bootstrap > 0) {
      const rand = rng(seed);
      const clusters = new Map();
      for (let i = 0; i < n; i++) {
        const c = prepared.cluster ? prepared.cluster[i] : i;
        if (!clusters.has(c)) clusters.set(c, []);
        clusters.get(c).push(i);
      }
      const groups = [...clusters.values()];
      const draws = { completeCase: [], plugin: [], logistic: [] };
      for (let b = 0; b < bootstrap; b++) {
        const rows = poissonRows(groups, rand);
        draws.completeCase.push(cc(rows).mean);
        if (out.plugin !== null) draws.plugin.push(attempt(rows, "plugin"));
        if (out.logistic !== null) draws.logistic.push(attempt(rows, "logistic"));
      }
      const lo = (1 - level) / 2;
      for (const [k, v] of Object.entries(draws)) {
        if (!v.length) continue;
        const ok = v.filter(Number.isFinite).sort((a, b) => a - b);
        out.undefinedShare[k] = 1 - ok.length / v.length;
        if (ok.length >= 0.95 * v.length) out.intervals[k] = [quantile(ok, lo), quantile(ok, 1 - lo)];
      }
    }
    return out;
  }

  function quantile(sorted, q) {
    const pos = (sorted.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }

  // ---------------------------------------------------------------- simulated data

  /**
   * n rows from a random model of the graph: every non-proxy node binary, P(node = 1 | parents)
   * drawn uniformly from [low, high] for each parent combination, R = 1 meaning missing, and each
   * proxy equal to its variable when observed. Latent variables are not in the output.
   * Returns {csv, truth}: truth[v] is the share of v = 1 among all rows before anything went missing.
   */
  function simulate(graph, n = 5000, { seed = 1, low = 0.1, high = 0.9 } = {}) {
    const rand = rng(seed);
    const order = topological(graph).filter((v) => !graph.proxies.has(v));
    const parents = new Map(order.map((v) => [v, MG.sorted(graph.parents(v))]));
    const cpt = new Map(order.map((v) => [v, Float64Array.from({ length: 2 ** parents.get(v).length }, () => low + (high - low) * rand())]));
    const values = new Map(order.map((v) => [v, new Uint8Array(n)]));
    for (let i = 0; i < n; i++)
      for (const v of order) {
        let k = 0;
        for (const p of parents.get(v)) k = 2 * k + values.get(p)[i];
        values.get(v)[i] = rand() < cpt.get(v)[k] ? 1 : 0;
      }
    const columns = [
      ...MG.sorted(graph.fullyObserved),
      ...MG.sorted(graph.partiallyObserved).map((v) => v + MG.PROXY_SUFFIX),
      ...MG.sorted(graph.indicators),
    ];
    const rows = [];
    for (let i = 0; i < n; i++)
      rows.push(columns.map((c) => {
        if (graph.proxies.has(c)) {
          const v = c.slice(0, -MG.PROXY_SUFFIX.length);
          return values.get(MG.R_PREFIX + v)[i] ? "" : String(values.get(v)[i]);
        }
        return String(values.get(c)[i]);
      }));
    const truth = {};
    for (const v of graph.partiallyObserved) truth[v] = values.get(v).reduce((s, x) => s + x, 0) / n;
    return { csv: { columns, rows }, truth };
  }

  function topological(graph) {
    const indeg = new Map(graph.ids.map((v) => [v, graph.parents(v).size]));
    const queue = graph.ids.filter((v) => !indeg.get(v)), out = [];
    while (queue.length) {
      const v = queue.shift();
      out.push(v);
      for (const c of graph.children(v)) {
        indeg.set(c, indeg.get(c) - 1);
        if (!indeg.get(c)) queue.push(c);
      }
    }
    return out;
  }

  // ---------------------------------------------------------------- Mohan & Pearl's methods, layer by layer

  const str = (st) => (st ? st.toString() : null);
  const tidy = (e) => (e ? MG.expr.present(e) : null);

  /**
   * Every method of Mohan & Pearl (2021) applied to P(target) on its own, in the paper's order, so
   * that each can be shown, estimated and compared (MG.missing.recover stops at the first that works):
   *   mechanism       Section 2.2: MCAR / v-MAR / MNAR; Theorem 6 and Corollary 3 tests
   *   cases           Corollary 2: are complete or available cases enough?
   *   sequential      Theorem 1: an ordered (sequential) factorisation, with each factor's independences
   *   rfactorisation  Section 3.2, Theorem 2: P(V) = P(V*, R = 0) / prod_i P(R_i = 0 | S_i), with each
   *                   factor's independences; factors from do-calculus where needed (Appendix A.2)
   *   intervention    Section 3.3: P(target) = P(target* | do(R = 0)) solved by the ID algorithm
   *   theorem3        a proof that P(target) is not recoverable
   * Statements are strings; formulas are estimand trees. With `layerMs`, each search (sequential,
   * rfactorisation, intervention) has that long; one that runs out is {found: false, timedOut: true}
   * (no verdict, not a proof that the route fails).
   */
  function layers(graph, target, { layerMs = null } = {}) {
    const T = new Set([target]), S = new Set();
    const sep = MG.missing.makeSep(graph);
    const out = { target };
    const c = MG.missing.classify(graph);
    const test = MG.missing.testability(graph);
    out.mechanism = {
      mechanism: c.mechanism, text: c.text, mcar: c.mcar, vmar: c.vmar,
      mcarStatement: str(c.mcarStatement), vmarStatement: str(c.vmarStatement),
      mcarTests: test.mcar.tests.map(str), vmarTests: test.vmar.tests.map(str),
      mcarTestable: test.mcar.testable, vmarTestable: test.vmar.testable, mcarText: test.mcar.text, vmarText: test.vmar.text,
    };
    const proof = MG.missing.theorem3(graph, T, S);
    out.theorem3 = proof ? { applies: true, text: proof.text, path: proof.path || null } : { applies: false };
    const c2 = MG.missing.corollary2(graph, T, S, sep);
    out.cases = {
      complete: { holds: c2.complete.holds, statement: str(c2.complete.statement), expr: c2.complete.holds ? tidy(c2.complete.expr) : null },
      available: { holds: c2.available.holds, statement: str(c2.available.statement), expr: c2.available.holds ? tidy(c2.available.expr) : null },
    };
    if (proof) return out;
    const timedOut = { found: false, timedOut: true, seconds: layerMs / 1000 };
    const s1 = MG.limited(layerMs, () => MG.missing.theorem1(graph, T, S, sep, {}));
    const t1 = s1.value;
    out.sequential = s1.timedOut ? timedOut : t1 ? {
      found: true, expr: tidy(t1.expr), helpers: t1.helpers,
      steps: t1.steps.map((st) => ({ variable: st.variable, given: st.given, validity: str(st.validity), recoverability: str(st.recoverability), sub: st.sub ? st.sub.method : null })),
    } : { found: false };
    const t2 = MG.missing.theorem2(graph);
    const s2 = MG.limited(layerMs, () => MG.missing.rFactorisation(graph, sep));
    const rf = s2.value;
    out.rfactorisation = {
      theorem2: { applies: t2.applies, recoverable: t2.recoverable, violations: t2.violations.map((v) => v.text), edgesBetweenIndicators: t2.edgesBetweenIndicators },
      found: !!rf,
      ...(s2.timedOut ? { timedOut: true, seconds: layerMs / 1000 } : {}),
    };
    if (rf) {
      const outside = rf.V.filter((v) => !T.has(v));
      out.rfactorisation.expr = tidy(MG.expr.sum(outside, rf.expr));
      out.rfactorisation.order = rf.order;
      out.rfactorisation.V = rf.V;
      out.rfactorisation.factors = rf.factors.map((f) => ({
        indicator: f.indicator, given: f.given, zeros: f.zeros, drop: str(f.drop), add: str(f.add), viaDo: !!f.viaDo,
        expr: f.expr ? tidy(f.expr) : null,
      }));
    }
    const s3 = MG.limited(layerMs, () => {
      try {
        return MG.causal ? MG.causal.interventionRoute(graph, [target], [], []) : null;
      } catch (e) {
        if (e instanceof MG.TimeUp) throw e;
        return null;
      }
    });
    const viaR = s3.value;
    out.intervention = s3.timedOut ? timedOut : viaR ? { found: true, expr: tidy(viaR.expr), R: viaR.R, trace: viaR.trace.map((t) => t.text) } : { found: false };
    return out;
  }

  /**
   * P(target = level) by R-factorisation from rows (the inverse-probability form of Section 3.2):
   * the share of records with every indicator 0 and target = level, each weighted by
   * 1 / prod_i P(R_i = 0 | S_i). This equals the plug-in value of
   * sum_v P(V* = v, R = 0) [target = level] / prod_i P(R_i = 0 | S_i(v)), without enumerating v.
   * Factors recovered by do-calculus are evaluated as estimands at each record's values.
   */
  function rfactorEstimate(prepared, rf, target, rows, level = 1, { smooth = false } = {}) {
    const { data, graph } = prepared;
    const col = (v) => (graph.partiallyObserved.has(v) ? v + MG.PROXY_SUFFIX : v);
    const codes = (c) => {
      if (!data.has(c)) throw new Error(`the data have no column ${c}`);
      return data.get(c).codes;
    };
    const Rcols = MG.sorted(graph.indicators).map(codes);
    const y = codes(col(target));
    const ylev = data.get(col(target)).labels.indexOf(String(level));
    const positive = ylev === -1 ? data.get(col(target)).labels.length - 1 : ylev;
    const factorValue = [];
    for (const f of rf.factors) {
      if (f.expr) {
        const bind = bindings(f.expr);
        const columns = [...bind.keys()];
        const cc = columns.map((c) => { const d = data.get(c), k = d.labels.length; return Int32Array.from(d.codes, (v) => (v < 0 ? k : v)); });
        const levels = columns.map((c) => data.get(c).labels.length + (c.endsWith(MG.PROXY_SUFFIX) ? 1 : 0));
        const table = new Table(columns, cc, levels, rows);
        const domains = {};
        columns.forEach((c) => { for (const s of bind.get(c)) domains[s] = Array.from({ length: data.get(c).labels.length }, (_, i) => i); });
        const memo = new Map();
        factorValue.push((i) => {
          const values = {};
          for (const v of f.given) values[v] = codes(col(v))[i];
          const key = f.given.map((v) => values[v]).join(",");
          if (!memo.has(key)) memo.set(key, evaluate(f.expr, table, values, domains));
          return memo.get(key);
        });
        continue;
      }
      const gcols = f.given.map((v) => codes(col(v)));
      const zcols = f.zeros.map(codes);
      const ri = codes(f.indicator);
      if (smooth && gcols.length) {
        const levels = gcols.map((g) => { const seen = new Set(); for (const i of rows) if (zcols.every((z) => z[i] === 0)) seen.add(g[i]); return [...seen].sort((a, b) => a - b); });
        const design = (i) => [1, ...gcols.flatMap((g, j) => levels[j].slice(1).map((l) => (g[i] === l ? 1 : 0)))];
        const X = [], yv = [];
        for (const i of rows) if (zcols.every((z) => z[i] === 0)) { X.push(design(i)); yv.push(ri[i] === 0 ? 1 : 0); }
        const beta = logistic(X, yv, 1e-4);
        factorValue.push((i) => { const x = design(i); let eta = 0; for (let k = 0; k < x.length; k++) eta += x[k] * beta[k]; return 1 / (1 + Math.exp(-MG.clamp(eta, -30, 30))); });
        continue;
      }
      const num = new Map(), den = new Map();
      for (const i of rows) {
        if (zcols.some((z) => z[i] !== 0)) continue;
        const key = gcols.map((g) => g[i]).join(",");
        den.set(key, (den.get(key) || 0) + 1);
        if (ri[i] === 0) num.set(key, (num.get(key) || 0) + 1);
      }
      factorValue.push((i) => {
        const key = gcols.map((g) => g[i]).join(",");
        return (num.get(key) || 0) / den.get(key);
      });
    }
    let total = 0, weights = 0;
    const n = rows.length;
    for (const i of rows) {
      if (Rcols.some((r) => r[i] !== 0)) continue;
      let w = 1;
      for (const fv of factorValue) w *= fv(i);
      if (!(w > 0)) throw new PositivityError("a complete record has an R-factorisation weight of 0");
      weights += 1 / w;
      if (y[i] === positive) total += 1 / w;
    }
    return { value: total / n, weightSum: weights / n };
  }

  const METHOD_LABELS = {
    complete_cases: "Complete cases",
    sequential_plugin: "Sequential factorisation (Theorem 1), plug-in",
    sequential_logistic: "Sequential factorisation (Theorem 1), logistic factors",
    rfactorisation: "R-factorisation (Section 3.2), weighting form",
    rfactorisation_logistic: "R-factorisation (Section 3.2), logistic factors",
    intervention: "Intervention on the indicators (Section 3.3), plug-in",
  };

  /**
   * P(target = 1) by every method in `lay` (from layers()) on the same bootstrap samples, with an
   * interval for each and for each difference between formulas (mirrors prevalence.estimate_layers).
   */
  function estimateLayers(prepared, target, lay, { bootstrap = 0, seed = 1, level = 0.95, maxTerms = 5e6, onProgress = null } = {}) {
    const { data, n } = prepared;
    const star = target + MG.PROXY_SUFFIX, rName = MG.R_PREFIX + target;
    const y = data.get(star), r = data.get(rName);
    const positive = y.labels.indexOf("1") !== -1 ? y.labels.indexOf("1") : y.labels.length - 1;
    const methods = {}, notes = {};
    methods.complete_cases = (rows) => {
      let k = 0, s = 0;
      for (const i of rows) if (r.codes[i] === 0) { k++; if (y.codes[i] === positive) s++; }
      return k ? s / k : NaN;
    };
    const formula = (name, expr, kinds) => {
      const bind = bindings(expr);
      const columns = [...bind.keys()];
      const missing = columns.filter((c) => !data.has(c));
      if (missing.length) { notes[name] = `needs columns the data do not have: ${missing.join(", ")}`; return; }
      const codes = columns.map((c) => { const d = data.get(c), k = d.labels.length; return Int32Array.from(d.codes, (v) => (v < 0 ? k : v)); });
      const levels = columns.map((c) => data.get(c).labels.length + (c.endsWith(MG.PROXY_SUFFIX) ? 1 : 0));
      const domains = {};
      columns.forEach((c) => { for (const sym of bind.get(c)) domains[sym] = Array.from({ length: data.get(c).labels.length }, (_, i) => i); });
      if (sumSize(expr, domains) > maxTerms) { notes[name] = "the formula has too many terms to evaluate by enumeration"; return; }
      const symbol = targetSymbol(expr, target);
      for (const kind of kinds) {
        methods[kind === "plugin" && name === "intervention" ? "intervention" : `${name}_${kind}`] = (rows) => {
          const t = new Table(columns, codes, levels, rows);
          return evaluate(expr, kind === "plugin" ? t : new LogisticTable(t, codes, rows), { [symbol]: positive }, domains);
        };
      }
    };
    if (lay.sequential && lay.sequential.found) formula("sequential", lay.sequential.expr, ["plugin", "logistic"]);
    if (lay.rfactorisation && lay.rfactorisation.found) {
      methods.rfactorisation = (rows) => rfactorEstimate(prepared, lay.rfactorisation, target, rows).value;
      methods.rfactorisation_logistic = (rows) => rfactorEstimate(prepared, lay.rfactorisation, target, rows, 1, { smooth: true }).value;
    }
    if (lay.intervention && lay.intervention.found) formula("intervention", lay.intervention.expr, ["plugin"]);
    const all = Int32Array.from({ length: n }, (_, i) => i);
    const safe = (f, rows) => {
      try {
        return f(rows);
      } catch (e) {
        if (e instanceof PositivityError) return NaN;
        throw e;
      }
    };
    const point = {};
    for (const [k, f] of Object.entries(methods)) {
      point[k] = safe(f, all);
      if (Number.isNaN(point[k]) && k !== "complete_cases") notes[k] = notes[k] || "not defined: a stratum the formula needs has no records";
    }
    const draws = Object.fromEntries(Object.keys(methods).filter((k) => Number.isFinite(point[k])).map((k) => [k, []]));
    if (bootstrap > 0) {
      const rand = rng(seed);
      const clusters = new Map();
      for (let i = 0; i < n; i++) {
        const c = prepared.cluster ? prepared.cluster[i] : i;
        if (!clusters.has(c)) clusters.set(c, []);
        clusters.get(c).push(i);
      }
      const groups = [...clusters.values()];
      for (let b = 0; b < bootstrap; b++) {
        if (onProgress) onProgress(b, bootstrap);
        const rows = poissonRows(groups, rand);
        for (const k of Object.keys(draws)) draws[k].push(safe(methods[k], rows));
      }
    }
    const lo = (1 - level) / 2;
    const interval = (v) => {
      if (!v.length) return [null, null];
      const ok = v.filter(Number.isFinite).sort((a, b) => a - b);
      const undef = 1 - ok.length / v.length;
      return ok.length >= 0.95 * v.length ? [[quantile(ok, lo), quantile(ok, 1 - lo)], undef] : [null, undef];
    };
    const out = { n, estimates: {}, differences: [], notes, bootstrap, level };
    for (const k of Object.keys(methods)) {
      const [ci, undef] = interval(draws[k] || []);
      out.estimates[k] = { label: METHOD_LABELS[k], value: Number.isFinite(point[k]) ? point[k] : null, interval: ci, undefined: undef, note: notes[k] || "" };
    }
    const keys = Object.keys(draws).filter((k) => k !== "complete_cases");
    keys.forEach((a, i) => keys.slice(i + 1).forEach((b) => {
      const d = draws[a].map((v, j) => v - draws[b][j]);
      const [ci] = bootstrap ? interval(d) : [null];
      out.differences.push({ a, b, value: point[a] - point[b], interval: ci, agree: ci ? ci[0] <= 0 && 0 <= ci[1] : null });
    }));
    return out;
  }

  function sumSize(e, domains) {
    if (e.t === "sum") return e.over.reduce((k, s) => k * (domains[s] || [0, 1]).length, 1) * sumSize(e.body, domains);
    if (e.t === "prod" || e.t === "add") return (e.factors || e.terms).reduce((k, f) => k + sumSize(f, domains), 0);
    if (e.t === "frac") return sumSize(e.num, domains) + sumSize(e.den, domains);
    return 1;
  }

  /**
   * The statements each layer puts to the data (mirrors backend.families), as items with
   * {statement, testable, recorded, spec, reason}: conditional (the page's catalogue), mcar and
   * vmar (Theorem 6, Corollary 3), sequential and rfactorisation (each formula's independences).
   */
  function families(g, lay, catalogue) {
    const out = { conditional: claims(g, catalogue).claims.map((c) => ({ ...c, holds: true })) };
    if (!lay) return out;
    const parse = (t) => assess(g, MG.Statement.parse(t));
    out.mcar = (lay.mechanism.mcarTests || []).map(parse);
    out.vmar = lay.mechanism.vmarTestable ? (lay.mechanism.vmarTests || []).map(parse) : [];
    out.sequential = lay.sequential && lay.sequential.found ? formulaAssumptions(g, lay.sequential.expr) || [] : [];
    out.rfactorisation = [];
    if (lay.rfactorisation && lay.rfactorisation.found)
      for (const f of lay.rfactorisation.factors) for (const k of ["drop", "add"]) if (f[k]) out.rfactorisation.push(parse(f[k]));
    return out;
  }

  MG.datatest = {
    layers, rfactorEstimate, estimateLayers, families, METHOD_LABELS,
    rng, parseCSV, encode, isMissing, variables, guessMapping, prepare, sampleRows, claims, testSpec, assess, formulaAssumptions,
    chisqUpper, strata, chisq, testOne, testRows, holm, adjust, Table, LogisticTable, PositivityError, bindings, evaluate, estimate,
    simulate, topological, logistic,
  };
})(globalThis.MG);
