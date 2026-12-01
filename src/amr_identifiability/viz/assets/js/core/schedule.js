/* Fixing schedules: Propositions 1 and 2 of Bhattacharya, Nabi, Shpitser & Robins (2020).
 *
 * The simple search in missing.js intervenes on indicators one at a time. Some models need more:
 * a partial order, variables other than indicators, sets fixed together, and some X treated as
 * hidden until they become observed. An *element* is a set Z fixed in a sub-problem:
 *
 *   E       earlier elements (a partial order: incomparable elements are fixed in parallel)
 *   Xobs    the partially observed variables treated as observed; the others are hidden
 *   G'      the latent projection after removing edges into everything in E
 *   q'      p(O, R, X*) / prod over E of q_Y, with earlier selections held at "recorded"
 *
 * Z, inside one district D of G', is fixable when (i) it is closed under descendants in D,
 * (ii) it holds no selected variable and (iii) Z is independent of (S, R_Z) \ mb(Z) given mb(Z),
 * where R_Z are the indicators of the X in Z and mb(Z). Its factor is Equation (4):
 *
 *   q_Z = product over z in Z of q'(z | mb(z; an(D) before z), R_Z), at (R in Z) = R_Z = recorded
 *
 * Proposition 1: p(R_i | pa(R_i)) at pa(R_i) cap R = recorded is the factor of {R_i} in a schedule
 * where its X parents are observed. Proposition 2: if those schedules do not observe the X_j of
 * any indicator parent R_j, the same factor holds at every value of R_j and the full law follows.
 *
 * Like the paper's criterion this is sufficient, not complete. Here 0 means recorded.
 */
(function (MG) {
  "use strict";
  const E = () => MG.expr;
  const R = (x) => MG.R_PREFIX + x;
  const star = (x) => x + MG.PROXY_SUFFIX;
  const LIMITS = { partial: 5, nodes: 14, states: 1500, analyses: 12000, setSize: 3 };

  function subsets(items, maxSize = items.length) {
    let out = [[]];
    for (const it of items) out = out.concat(out.filter((s) => s.length < maxSize).map((s) => [...s, it]));
    return out.sort((a, b) => a.length - b.length);
  }

  class Search {
    constructor(graph) {
      this.g = graph;
      this.Vo = MG.sorted(graph.fullyObserved);
      this.Vm = MG.sorted(graph.partiallyObserved);
      this.Rs = this.Vm.map(R);
      this.isR = new Set(this.Rs);
      this.children = new Map(graph.ids.map((n) => [n, []]));
      for (const [a, b] of graph.edges) this.children.get(a).push(b);
      this.elements = [];
      this.seen = new Set();
      this.memo = new Map();
      this.fresh = 0;
      this.analyses = 0;
    }

    /** The latent projection after removing edges into `fixed`, with X outside Xobs hidden. */
    project(fixed, Xobs) {
      const children = (n) => this.children.get(n).filter((c) => !fixed.has(c));
      const keep = [...this.Vo, ...this.Rs];
      for (const x of this.Vm) keep.push(Xobs.has(x) ? x : star(x));
      return MG.ADMG.project({ ids: this.g.ids, children }, keep);
    }

    /** Every new element fixable in the state with earlier elements `ids` and observed set Xobs. */
    analyse(ids, Xobs) {
      if (++this.analyses > LIMITS.analyses) return [];
      MG.checkTime();
      const earlier = ids.map((i) => this.elements[i]);
      const fixed = new Set(earlier.flatMap((e) => e.nodes));
      const selected = new Set(earlier.flatMap((e) => [...e.Rz]).filter((r) => !fixed.has(r)));
      const adm = this.project(fixed, Xobs);
      const made = [];
      for (const D of adm.districts()) {
        if ([...D].some((n) => fixed.has(n))) continue;
        const pool = [...D].filter((n) => !selected.has(n) && !n.endsWith(MG.PROXY_SUFFIX));
        for (const Z of subsets(pool, LIMITS.setSize)) {
          if (!Z.length) continue;
          const zs = new Set(Z);
          if ([...adm.descendants(Z)].some((n) => D.has(n) && !zs.has(n))) continue;
          const mb = new Set([...D, ...[...D].flatMap((n) => [...adm.parents(n)])].filter((n) => !zs.has(n)));
          const Rz = new Set(this.Vm.filter((x) => zs.has(x) || mb.has(x)).map(R).filter((r) => !zs.has(r)));
          // every observed X needs its indicator held at "recorded" here or earlier
          if ([...Xobs].some((x) => !fixed.has(R(x)) && !selected.has(R(x)) && !Rz.has(R(x)) && !zs.has(R(x)))) continue;
          const rest = [...selected, ...Rz].filter((n) => !mb.has(n) && !zs.has(n));
          if (rest.length && !adm.separated(Z, rest, [...mb])) continue;
          // Z goes last in the order: it is a sink of its district, and q_Z must be its last factor
          const position = new Map(adm.topological((n) => (zs.has(n) ? 1 : 0)).map((n, i) => [n, i]));
          const factors = this.factors(adm, D, Z, position, zs, fixed, selected, Rz);
          if (!factors) continue;
          const key = JSON.stringify([MG.sorted(Z), MG.sorted(Xobs), [...ids].sort((a, b) => a - b)]);
          if (this.seen.has(key)) continue;
          this.seen.add(key);
          const closure = new Set(ids);
          const el = { id: this.elements.length, nodes: MG.sorted(Z), earlier: closure, Xobs: new Set(Xobs), fixed, selected, Rz, factors, parents: earlier };
          this.elements.push(el);
          made.push(el);
        }
      }
      return made;
    }

    /** The factors of Equation (4), or null when one would condition on a value that is not recorded. */
    factors(adm, D, Z, position, zs, fixed, selected, Rz) {
      const anc = adm.ancestors([...D]);
      const out = [];
      for (const z of [...Z].sort((a, b) => position.get(a) - position.get(b))) {
        const S = [...anc].filter((n) => position.get(n) <= position.get(z));
        const sub = adm.sub(S);
        const dis = sub.districts().find((d) => d.has(z));
        const mbz = new Set([...dis, ...[...dis].flatMap((n) => [...sub.parents(n)])]);
        mbz.delete(z);
        const args = new Set();
        for (const n of mbz) {
          if (n.endsWith(MG.PROXY_SUFFIX)) {           // a hidden X, seen through its proxy
            const x = n.slice(0, -MG.PROXY_SUFFIX.length);
            args.add(R(x));
            args.add(x);
          } else args.add(n);
        }
        for (const x of this.Vm) {
          if (!mbz.has(x) && z !== x) continue;
          const r = R(x);
          if (r === z) return null;                    // self-censoring within the factor
          if (zs.has(r) && !mbz.has(r)) return null;   // conditions on X where R_X has not been fixed at recorded
          if (!zs.has(r) && !fixed.has(r) && !selected.has(r) && !Rz.has(r)) return null;
        }
        out.push({ node: z, args: MG.sorted(args), mb: MG.sorted(mbz) });
      }
      return out;
    }

    /** q'(given) summed over everything else in the element's kernel. */
    kernel(el, given) {
      const base = new Map(given);
      for (const n of el.fixed) if (this.isR.has(n)) base.set(n, 0); else if (!base.has(n)) base.set(n, 0);
      for (const r of el.selected) base.set(r, 0);
      for (const x of this.Vm) if (base.has(x) && base.get(R(x)) !== 1) base.set(R(x), 0);
      const free = this.Rs.filter((r) => !base.has(r));
      const terms = [];
      for (let mask = 0; mask < 1 << free.length; mask++) {
        const vals = new Map(base);
        free.forEach((r, i) => vals.set(r, (mask >> i) & 1));
        const over = [];
        const symbol = (v) => {
          const s = `${v}~${++this.fresh}`;
          over.push(s);
          return s;
        };
        const entries = [];
        for (const o of this.Vo) {
          if (!vals.has(o)) vals.set(o, symbol(o));
          entries.push([o, vals.get(o)]);
        }
        for (const x of this.Vm) {
          if (vals.get(R(x)) === 1) {
            vals.delete(x);
            entries.push([R(x), 1]);
          } else {
            if (!vals.has(x)) vals.set(x, symbol(x));
            entries.push([star(x), vals.get(x)], [R(x), 0]);
          }
        }
        const den = E().prod(...el.parents.flatMap((y) => y.factors.map((f) => this.factor(y, f, vals))));
        terms.push(E().sum(over, E().frac(E().P(entries), den)));
      }
      return E().add(...terms);
    }

    /** One factor at the given values; an indicator outcome defaults to "recorded". */
    factor(el, f, vals, outcome = null) {
      const given = new Map();
      for (const a of f.args) {
        if (this.isR.has(a)) {
          if (vals.has(a)) given.set(a, vals.get(a));
        } else if (!(this.Vm.includes(a) && vals.get(R(a)) === 1 && !el.Rz.has(R(a)) && !el.nodes.includes(R(a)) && !el.fixed.has(R(a)) && !el.selected.has(R(a)))) {
          if (vals.has(a)) given.set(a, vals.get(a));
        }
      }
      for (const r of el.Rz) given.set(r, 0);
      for (const n of el.nodes) if (this.isR.has(n) && f.args.includes(n)) given.set(n, 0);
      const value = outcome !== null ? outcome : this.isR.has(f.node) ? 0 : vals.get(f.node);
      const key = JSON.stringify([el.id, f.node, value, [...given].sort((a, b) => (a[0] < b[0] ? -1 : 1))]);
      if (!this.memo.has(key)) {
        const withZ = new Map(given);
        withZ.set(f.node, value);
        this.memo.set(key, E().frac(this.kernel(el, withZ), this.kernel(el, given)));
      }
      return this.memo.get(key);
    }

    /** The element giving p(R_i | pa(R_i)), or null. With `full`, valid at every value of R parents. */
    propensity(ri, full) {
      const pa = [...this.g.parents(ri)];
      const xPa = pa.filter((p) => this.Vm.includes(p));
      const rPa = pa.filter((p) => this.isR.has(p));
      for (const el of this.elements) {
        if (el.nodes.length !== 1 || el.nodes[0] !== ri) continue;
        if (xPa.some((x) => !el.Xobs.has(x))) continue;
        const f = el.factors[0];
        if (MG.sorted(f.mb).join() !== MG.sorted(pa).join()) continue;
        if (full && rPa.some((r) => el.Xobs.has(r.slice(MG.R_PREFIX.length)) || el.fixed.has(r) || el.selected.has(r) || el.Rz.has(r))) continue;
        return el;
      }
      return null;
    }

    /** Grow the elements until every indicator has a propensity, or the search is exhausted. */
    run(full) {
      const done = () => this.Rs.every((r) => this.propensity(r, full));
      const states = new Map([["", []]]);
      const analysed = new Set();
      for (let changed = true; changed && !done();) {
        changed = false;
        for (const ids of [...states.values()]) {
          const inherited = new Set(ids.flatMap((i) => [...this.elements[i].Xobs]));
          const free = this.Vm.filter((x) => !inherited.has(x));
          for (const extra of subsets(free)) {
            const Xobs = new Set([...inherited, ...extra]);
            const key = JSON.stringify([ids, MG.sorted(Xobs)]);
            if (analysed.has(key)) continue;
            analysed.add(key);
            if (this.analyse(ids, Xobs).length) changed = true;
          }
        }
        for (const ids of [...states.values()]) {
          if (states.size >= LIMITS.states) break;
          const have = new Set(ids);
          const nodes = new Set(ids.flatMap((i) => this.elements[i].nodes));
          for (const el of this.elements) {
            if (have.has(el.id) || el.nodes.some((n) => nodes.has(n))) continue;
            if (![...el.earlier].every((i) => have.has(i))) continue;
            const next = [...ids, el.id].sort((a, b) => a - b);
            const key = next.join(",");
            if (!states.has(key)) {
              states.set(key, next);
              changed = true;
            }
          }
        }
        if (this.analyses > LIMITS.analyses) break;
      }
    }

    describe(el) {
      const names = (ids) => ids.map((i) => this.elements[i].nodes.join("+"));
      return { fix: el.nodes, after: names([...el.earlier]), observed: MG.sorted(el.Xobs), hidden: this.Vm.filter((x) => !el.Xobs.has(x)), selected: MG.sorted(el.selected) };
    }

    /** p(R_i = r | pa) with the parents at `vals`. */
    pi(ri, vals, full, r = 0) {
      const el = this.propensity(ri, full);
      return this.factor(el, el.factors[0], vals, r);
    }
  }

  const cache = new WeakMap();

  /** Propositions 1 and 2 for an m-DAG. */
  function solve(graph, { full = false } = {}) {
    if (!cache.has(graph)) cache.set(graph, new Map());
    const store = cache.get(graph);
    const key = full ? "full" : "target";
    if (store.has(key)) return store.get(key);
    const result = solveUncached(graph, full);
    store.set(key, result);
    return result;
  }

  function solveUncached(graph, full) {
    const Vm = graph.partiallyObserved;
    if (!Vm.size) return { applies: false, reason: "no partially observed variable" };
    if (graph.latent.size) return { applies: false, reason: "Propositions 1 and 2 are stated for DAGs with no hidden variable" };
    if (Vm.size > LIMITS.partial || graph.ids.length - Vm.size > LIMITS.nodes) return { applies: false, reason: "too large for the schedule search" };
    for (const r of graph.indicators) for (const c of graph.children(r)) {
      if (!graph.indicators.has(c) && !graph.proxies.has(c)) return { applies: false, reason: `${r} has the substantive child ${c}` };
    }
    const s = new Search(graph);
    s.run(full);
    const failed = s.Rs.filter((r) => !s.propensity(r, full));
    const out = { applies: true, identified: !failed.length, failed, schedules: {}, search: s, full };
    for (const r of s.Rs) if (!failed.includes(r)) out.schedules[r] = s.describe(s.propensity(r, full));
    return out;
  }

  /** P(V) = P(V*, R = 0) / prod_i p(R_i = 0 | pa, R parents = 0), with V as free symbols. */
  function targetLaw(sol) {
    const s = sol.search;
    const V = [...s.Vo, ...s.Vm];
    const vals = new Map(V.map((v) => [v, v]));
    for (const r of s.Rs) vals.set(r, 0);
    const entries = [...s.Vo.map((o) => [o, o]), ...s.Vm.flatMap((x) => [[star(x), x], [R(x), 0]])];
    return E().frac(E().P(entries), E().prod(...s.Rs.map((r) => s.pi(r, vals, sol.full))));
  }

  /** Proposition 2: p(V, R = pattern), with V as free symbols. `pattern` maps each indicator to 0 or 1. */
  function fullLaw(sol, pattern) {
    const s = sol.search;
    const vals = new Map([...s.Vo, ...s.Vm].map((v) => [v, v]));
    for (const r of s.Rs) vals.set(r, pattern[r]);
    return E().prod(targetLaw(sol), ...s.Rs.map((r) => {
      const at = new Map(vals);
      // the observed X parents of R_i are read where their own indicators are recorded
      return s.pi(r, at, true, pattern[r]);
    }));
  }

  MG.schedule = { limits: LIMITS, solve, targetLaw, fullLaw };
})(globalThis.MG);
