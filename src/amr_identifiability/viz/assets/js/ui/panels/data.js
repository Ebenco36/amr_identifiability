/* Data tab: Mohan & Pearl's workflow on a data table, layer by layer.
 *
 *   1  Conditional independences   what the graph claims, tested with DAGitty's test (Section 4)
 *   2  Missingness mechanism       MCAR / v-MAR / MNAR, and what data say about the simpler ones
 *   3  Complete and available cases (Corollary 2)
 *   4  Sequential factorisation    (Theorem 1)
 *   5  R-factorisation             (Section 3.2, Theorem 2)
 *   6  Recovery by intervention    (Section 3.3)
 *   7  Non-recoverability          (Theorem 3)
 *   then every estimate side by side, with the differences between routes.
 *
 * A table opened here is analysed in the page (MG.datatest) and kept in memory only; it is never
 * written into the page's state or exports. When the page is served by `amr-mdag serve`, tables
 * on that computer can be analysed by the server instead (dagitty in R, any size); the page then
 * receives column summaries and results, never rows. Both give results of the same shape.
 */
(function (MG) {
  "use strict";
  const { h, icon } = MG.ui;
  const D = () => MG.datatest;
  const M = () => MG.ui.math;

  const fmtP = (p) => (p === undefined || p === null ? "–" : p < 0.001 ? p.toExponential(1) : p.toFixed(3));
  const fmtX = (v, d = 4) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
  const pct = (v) => `${Math.round(v * 100)}%`;
  const LAYER_MS = 20000;   // each recovery search in the page stops after this long, with no verdict
  const FAMILY = {
    conditional: "the graph's claims",
    mcar: "MCAR's claims",
    vmar: "v-MAR's claims",
    sequential: "the sequential factorisation's assumptions",
    rfactorisation: "the R-factorisation's assumptions",
  };

  function serverConfig() {
    const el = typeof document !== "undefined" && document.getElementById("mg-server");
    if (!el) return null;
    try {
      return JSON.parse(el.textContent);
    } catch (e) {
      return null;
    }
  }

  class DataPanel {
    constructor(store, app) {
      this.store = store;
      this.app = app;
      this.server = serverConfig();
      this.serverStatus = null;
      this.mode = this.server ? "server" : "page";
      this.csv = null;          // page mode: {columns, rows}
      this.remote = null;       // server mode: {name, rows, columns: [{name, empty, levels}]}
      this.source = "";
      this.truth = null;
      this.mapping = null;
      this.mappingFor = null;
      this.cluster = null;
      this.by = null;
      this.onePerCluster = true;
      this.alpha = 0.05;
      this.permutations = 999;
      this.bootstrap = 200;
      this.simN = 5000;
      this.simFrom = null;
      this.simSeed = 1;
      this.target = null;
      this.job = null;          // {state, stage, progress, result, error, sig}
      this.group = "All rows";
      this.open = new Set(["conditional"]);
      this.error = null;
      if (typeof window !== "undefined" && window.matchMedia)
        window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { if (this.job && this.job.result) this.rerender(); });
      if (this.server) this._api("/status").then((s) => { this.serverStatus = s; this.rerender(); }).catch((e) => { this.serverStatus = { error: e.message }; this.rerender(); });
    }

    get title() {
      return "Data";
    }

    shouldRender(changed) {
      return ["modelKey", "edits"].some((k) => changed.has(k));
    }

    rerender() {
      if (this.store.state.tab === "data") this.render(this.app.body);
    }

    async _api(path, body) {
      const res = await fetch(this.server.api + path, {
        method: body ? "POST" : "GET",
        headers: { "X-MG-Token": this.server.token, ...(body ? { "Content-Type": "application/json" } : {}) },
        body: body ? JSON.stringify(body) : undefined,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || res.statusText);
      return data;
    }

    // ---------------------------------------------------------------- render

    render(body) {
      const graph = this.store.graph();
      const parts = [this._intro(), this._source()];
      const columns = this._columnList();
      if (columns) {
        this._syncMapping(graph, columns.map((c) => c.name));
        let prepared = null;
        if (this.mode === "page") {
          try {
            prepared = this._prepared(graph);
          } catch (e) {
            parts.push(h("div", { class: "panel-section" }, h("div", { class: "verdict err" }, h("b", null, "Can't use this table"), h("span", { class: "why" }, e.message))));
          }
        }
        parts.push(this._columns(graph, columns, prepared));
        if (this.mode === "server" || (prepared && !prepared.problems.length)) parts.push(this._run(graph, prepared));
        if (this.job && this.job.result && this.job.sig === this._sig(graph)) parts.push(...this._layers(this.job.result));
        else if (this.job && this.job.result) parts.push(h("div", { class: "panel-section" }, h("p", { class: "muted small" }, "The graph, the columns or the options changed since the last run. Run the analysis again to see results for this setup.")));
      }
      body.replaceChildren(...parts.filter(Boolean));
    }

    _intro() {
      return h("div", { class: "panel-section" },
        h("h3", null, "Mohan & Pearl's workflow on data", h("span", { class: "aside" }, "DAGitty tests")),
        h("p", { class: "muted small", style: { marginTop: 0 } },
          "Each layer of the paper's method is applied to the table: first what the graph claims and whether the data contradict it, then each way of recovering the prevalence (sequential factorisation, R-factorisation, intervention), each estimated and compared. Data can contradict a graph but never confirm it: claims like X ⫫ R", h("sub", null, "X"), " cannot be tested (Theorem 4), and recovery rests on them."),
        h("details", { class: "guide" }, h("summary", null, "How to read it"),
          h("ul", { class: "steps" },
            h("li", null, h("div", { class: "muted small" }, "A rejected claim means the data contradict the graph there: look for a missing arrow or common cause between the two variables.")),
            h("li", null, h("div", { class: "muted small" }, "Each method's formula is a different route to the same prevalence. Under the graph they agree in the population, so estimates that differ by more than their intervals point to a false assumption, or to small cells in one of them (marked).")),
            h("li", null, h("div", { class: "muted small" }, "Try it: simulate from M3, switch to M1 and run. The tests pass, yet every M1 formula misses the simulated truth: what the recovery needs most cannot be tested.")))));
    }

    _source() {
      const models = this.store.listModels();
      if (!this.simFrom || !models.some((m) => m.key === this.simFrom)) this.simFrom = this.store.state.modelKey;
      const modes = this.server ? h("div", { class: "segmented", role: "group", "aria-label": "Where the analysis runs" },
        h("button", { "aria-pressed": String(this.mode === "server"), onClick: () => { this.mode = "server"; this.job = null; this.rerender(); } }, "Tables on the server"),
        h("button", { "aria-pressed": String(this.mode === "page"), onClick: () => { this.mode = "page"; this.job = null; this.rerender(); } }, "A file in this page")) : null;
      let body;
      if (this.mode === "server") {
        const st = this.serverStatus;
        if (!st) body = h("p", { class: "muted small" }, "Connecting to the server…");
        else if (st.error) body = h("div", { class: "problem" }, `The server did not answer: ${st.error}. Is amr-mdag serve still running?`);
        else {
          const sel = h("select", { class: "select", "aria-label": "Table" }, h("option", { value: "" }, "Choose a table"), st.tables.map((t) => h("option", { value: t.name, selected: this.remote && this.remote.name === t.name }, `${t.name} (${t.file})`)));
          sel.addEventListener("change", () => sel.value && this._openRemote(sel.value));
          body = h("div", null,
            h("div", { class: "form-row", style: { marginTop: 0 } }, h("span", { class: "muted" }, "Table"), sel),
            !st.dagitty ? h("div", { class: "problem" }, "R with the dagitty package was not found on the server, so tests cannot run. Install R, then in R: install.packages(c(\"dagitty\", \"jsonlite\")).") : null,
            this.remote ? h("div", { class: "problem ok", style: { marginTop: "8px" } }, `${this.remote.name}: ${MG.plural(this.remote.rows, "row")}, ${MG.plural(this.remote.columns.length, "column")}. The rows stay on the server.`) : null,
            h("p", { class: "faint small" }, "Tables are the files given to amr-mdag serve. The analysis runs there with dagitty in R; this page receives column summaries and results only."));
        }
      } else {
        const file = h("input", { type: "file", accept: ".csv,.tsv,.txt,text/csv", style: { display: "none" } });
        file.addEventListener("change", () => file.files[0] && this._readFile(file.files[0]));
        const from = h("select", { class: "select", "aria-label": "Graph to simulate from" }, models.map((m) => h("option", { value: m.key, selected: m.key === this.simFrom }, this.store.graph(m.key).name)));
        from.addEventListener("change", (e) => { this.simFrom = e.target.value; });
        const n = h("input", { class: "input", type: "number", min: "100", max: "200000", step: "100", value: String(this.simN), style: { width: "88px" }, "aria-label": "Rows to simulate" });
        n.addEventListener("change", () => { this.simN = MG.clamp(Number(n.value) || 5000, 100, 200000); });
        const drop = h("div", { class: "data-drop" }, h("button", { class: "btn primary small", onClick: () => file.click() }, "Open a CSV file"), file, h("span", { class: "faint small" }, "or drop it here"));
        drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("is-over"); });
        drop.addEventListener("dragleave", () => drop.classList.remove("is-over"));
        drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("is-over"); if (e.dataTransfer.files[0]) this._readFile(e.dataTransfer.files[0]); });
        body = h("div", null, drop,
          h("div", { class: "form-row" }, h("span", { class: "muted" }, "Or simulate"), n, h("span", { class: "muted" }, "rows from"), from, h("button", { class: "btn small", onClick: () => this._simulate() }, "Simulate")),
          this.csv ? h("div", { class: "problem ok", style: { marginTop: "8px" } }, `${this.source}: ${MG.plural(this.csv.rows.length, "row")}, ${MG.plural(this.csv.columns.length, "column")}.`, h("button", { class: "linkish", style: { marginLeft: "6px" }, onClick: () => this._clear() }, "Remove")) : null,
          h("p", { class: "faint small" }, this.server ? "Read in this page and kept in this tab's memory only." : "Read in this page and kept in this tab's memory only. Nothing is sent anywhere, and exporting the page does not include the data. For large tables, run amr-mdag serve."));
      }
      return h("div", { class: "panel-section" }, h("h3", null, "Data"), modes, body, this.error ? h("div", { class: "problem" }, this.error) : null);
    }

    _openRemote(name) {
      this._api(`/tables/${encodeURIComponent(name)}`).then((t) => {
        this.remote = t;
        this.source = name;
        this.mapping = null;
        this.job = null;
        this.truth = null;
        this.cluster = t.columns.find((c) => /^(anon_id|patient(_id)?|person_id|subject(_id)?)$/i.test(c.name))?.name || null;
        this.by = t.columns.find((c) => /^(site|hospital|centre|center)$/i.test(c.name))?.name || null;
        this.rerender();
      }).catch((e) => { this.error = e.message; this.rerender(); });
    }

    _readFile(f) {
      const reader = new FileReader();
      reader.onload = () => {
        try {
          this._setData(D().parseCSV(reader.result), f.name, null);
        } catch (e) {
          this.error = `Could not read ${f.name}: ${e.message}`;
          this.rerender();
        }
      };
      reader.readAsText(f);
    }

    _simulate() {
      const g = this.store.graph(this.simFrom);
      if (!g.partiallyObserved.size && !g.fullyObserved.size) return MG.ui.toast("That graph has no recorded variables", "error");
      const sim = D().simulate(g, this.simN, { seed: this.simSeed++ });
      this._setData(sim.csv, `Simulated from ${g.name}`, sim.truth);
    }

    _setData(csv, source, truth) {
      Object.assign(this, { csv, source, truth, error: null, mapping: null, job: null });
      this.cluster = csv.columns.find((c) => /^(anon_id|patient(_id)?|person_id|subject(_id)?)$/i.test(c)) || null;
      this.by = csv.columns.find((c) => /^(site|hospital|centre|center)$/i.test(c)) || null;
      MG.ui.toast(`Loaded ${MG.plural(csv.rows.length, "row")}`);
      this.rerender();
    }

    _clear() {
      Object.assign(this, { csv: null, truth: null, job: null, mapping: null });
      this.rerender();
    }

    // ---------------------------------------------------------------- columns and options

    _columnList() {
      if (this.mode === "server") return this.remote ? this.remote.columns : null;
      if (!this.csv) return null;
      if (this._colsFor !== this.csv) {
        this._colsFor = this.csv;
        this._cols = this.csv.columns.map((c, j) => {
          let k = 0;
          const seen = new Set();
          for (const r of this.csv.rows) { if (D().isMissing(r[j])) k++; else seen.add(r[j]); }
          return { name: c, empty: k / Math.max(1, this.csv.rows.length), levels: seen.size };
        });
      }
      return this._cols;
    }

    _syncMapping(graph, names) {
      const sig = graph.ids.join() + "|" + names.join();
      if (this.mapping && this.mappingFor === sig) return;
      const guess = D().guessMapping(graph, names);
      if (this.mapping) for (const v of Object.keys(guess)) {
        const old = this.mapping[v];
        if (old && (!old.column || names.includes(old.column))) guess[v] = old;
      }
      this.mapping = guess;
      this.mappingFor = sig;
    }

    _prepared(graph) {
      const key = JSON.stringify([graph.ids, graph.edges, [...graph.latent], this.mapping, this.cluster, this.csv.rows.length, this.source]);
      if (this._prep && this._prep.key === key) return this._prep.value;
      const value = D().prepare(graph, this.csv, this.mapping, { cluster: this.cluster });
      this._prep = { key, value };
      return value;
    }

    _changed() {
      this.rerender();
    }

    _columns(graph, columns, prepared) {
      const names = columns.map((c) => c.name);
      const info = new Map(columns.map((c) => [c.name, c]));
      const select = (value, onChange, label, emptyText) => {
        const s = h("select", { class: "select", "aria-label": label }, h("option", { value: "" }, emptyText), names.map((c) => h("option", { value: c, selected: c === value }, c)));
        s.addEventListener("change", (e) => onChange(e.target.value || null));
        return s;
      };
      const rows = D().variables(graph).map((v) => {
        const m = this.mapping[v] || {};
        const partial = graph.partiallyObserved.has(v);
        const set = (patch) => { this.mapping = { ...this.mapping, [v]: { ...m, ...patch } }; this._changed(); };
        const c = m.column && info.get(m.column);
        return h("div", { class: "map-row" },
          h("span", { class: "mono map-node" }, v),
          h("span", { class: "tag role" }, partial ? "partially observed" : "fully observed"),
          select(m.column, (col) => set({ column: col }), `Column for ${v}`, "— not in the data"),
          partial && m.column ? select(m.indicator, (col) => set({ indicator: col }), `Indicator column for ${v}`, `R_${v} from empty cells`) : null,
          h("span", { class: "faint small map-info" }, c ? `${pct(c.empty)} empty · ${c.levels} values` : "not in the data: latent"));
      });
      const notes = [];
      if (prepared) {
        if (prepared.collapsed.length) notes.push(h("div", { class: "problem ok" }, `Never missing, so treated as fully observed: ${prepared.collapsed.join(", ")}.`));
        const latent = prepared.latentAdded.filter((v) => !v.startsWith(MG.R_PREFIX) && !v.endsWith(MG.PROXY_SUFFIX));
        if (latent.length) notes.push(h("div", { class: "problem ok" }, `Not in the data, so treated as latent: ${latent.join(", ")}.`));
        for (const p of prepared.problems) notes.push(h("div", { class: "problem" }, p.text));
      }
      const one = h("input", { type: "checkbox", checked: this.onePerCluster });
      one.addEventListener("change", () => { this.onePerCluster = one.checked; this._changed(); });
      return h("div", { class: "panel-section" },
        h("h3", null, "Columns", h("span", { class: "aside" }, "matched by name")),
        h("div", { class: "map-list" }, rows),
        h("div", { class: "form-row" }, h("span", { class: "muted" }, "Patient or cluster"), select(this.cluster, (c) => { this.cluster = c; this._changed(); }, "Cluster column", "none (rows independent)")),
        this.cluster ? h("label", { class: "toggle", style: { marginTop: "6px" } }, one, "Test on one random row per cluster") : null,
        this.mode === "server" ? h("div", { class: "form-row" }, h("span", { class: "muted" }, "Hospital or site"), select(this.by, (c) => { this.by = c; this._changed(); }, "Site column", "none (one analysis)")) : null,
        this.mode === "server" && this.by ? h("p", { class: "faint small" }, "The analysis runs on all rows and again in each site. A site variable belongs in the graph too if sites differ in how results are tested or recorded.") : null,
        notes);
    }

    _sig(graph) {
      return JSON.stringify([graph.ids, graph.edges, [...graph.latent], this.mapping, this.cluster, this.by, this.onePerCluster, this.source, this.mode, this.target, this.alpha, this.permutations, this.bootstrap]);
    }

    _run(graph, prepared) {
      const g = prepared ? prepared.graph : graph;
      const Vm = MG.sorted([...g.partiallyObserved].filter((v) => this.mode === "page" || (this.mapping[v] && this.mapping[v].column)));
      if (!this.target || !Vm.includes(this.target)) this.target = Vm.includes("Yk") ? "Yk" : Vm[Vm.length - 1] || null;
      const num = (value, set, opts) => {
        const el = h("input", { class: "input", type: "number", value: String(value), style: { width: opts.w || "72px" }, "aria-label": opts.label, min: opts.min, max: opts.max, step: opts.step });
        el.addEventListener("change", () => set(Number(el.value)));
        return el;
      };
      const tsel = h("select", { class: "select", "aria-label": "Prevalence to recover" }, Vm.map((v) => h("option", { value: v, selected: v === this.target }, v)));
      tsel.addEventListener("change", () => { this.target = tsel.value; this.rerender(); });
      const running = this.job && ["queued", "running"].includes(this.job.state);
      return h("div", { class: "panel-section" },
        h("h3", null, "Run", h("span", { class: "aside" }, this.mode === "server" ? "on the server" : "in this page")),
        Vm.length ? h("div", { class: "form-row", style: { marginTop: 0 } }, h("span", { class: "muted" }, "Prevalence of"), tsel) : h("p", { class: "muted small" }, "No partially observed variable is in the data: only the graph's claims can be tested."),
        h("div", { class: "form-row" },
          h("span", { class: "muted" }, "α"), num(this.alpha, (v) => { this.alpha = MG.clamp(v || 0.05, 0.001, 0.2); }, { label: "Significance level", min: "0.001", max: "0.2", step: "0.01" }),
          h("span", { class: "muted" }, "permutations"), num(this.permutations, (v) => { this.permutations = MG.clamp(Math.round(v), 0, 99999); }, { label: "Permutations", min: "0", max: "99999", step: "100", w: "80px" }),
          h("span", { class: "muted" }, "bootstrap"), num(this.bootstrap, (v) => { this.bootstrap = MG.clamp(Math.round(v) || 0, 0, 2000); }, { label: "Bootstrap samples", min: "0", max: "2000", step: "50" })),
        h("div", { class: "form-row" },
          running ? h("button", { class: "btn small", onClick: () => this._cancel() }, "Stop")
            : h("button", { class: "btn primary small", disabled: this.mode === "server" && !(this.serverStatus && this.serverStatus.dagitty), onClick: () => this._start(graph, prepared) }, this.job ? "Run again" : "Run the analysis")),
        running ? h("div", { class: "progress", role: "progressbar", "aria-valuenow": String(Math.round(100 * (this.job.progress || 0))), "aria-valuemax": "100" },
          h("div", { class: "progress-bar", style: { width: `${100 * (this.job.progress || 0)}%` } }), h("span", { class: "small muted" }, this.job.stage || "Working…")) : null,
        this.job && this.job.state === "error" ? h("div", { class: "problem" }, this.job.error) : null);
    }

    _progress() {
      const bar = this.app.body.querySelector(".progress");
      if (!bar || !this.job) return;
      bar.querySelector(".progress-bar").style.width = `${100 * (this.job.progress || 0)}%`;
      bar.querySelector("span").textContent = this.job.stage || "Working…";
    }

    _cancel() {
      if (!this.job) return;
      this.job.cancelled = true;
      if (this.job.id) this._api(`/jobs/${this.job.id}/cancel`, {}).catch(() => {});
      this.job.state = "cancelled";
      this.rerender();
    }

    _start(graph, prepared) {
      const sig = this._sig(graph);
      if (this.mode === "server") {
        const payload = { name: graph.name, nodes: graph.ids.map((id) => ({ id, latent: graph.latent.has(id) })), edges: graph.edges };
        this.job = { state: "queued", stage: "Sending", progress: 0, sig };
        const job = this.job;
        this._api("/jobs", { table: this.remote.name, graph: payload, mapping: this.mapping, cluster: this.cluster, by: this.by, target: this.target,
          alpha: this.alpha, permutations: this.permutations, bootstrap: this.bootstrap, onePerCluster: this.onePerCluster }).then((r) => {
          job.id = r.id;
          const poll = () => {
            if (job !== this.job || job.cancelled) return;
            this._api(`/jobs/${job.id}`).then((s) => {
              Object.assign(job, { state: s.state, stage: s.stage, progress: s.progress, error: s.error, result: s.result || null });
              if (["queued", "running"].includes(s.state)) { this._progress(); setTimeout(poll, 700); }
              else { this.group = "All rows"; this.rerender(); }
            }).catch((e) => { job.state = "error"; job.error = e.message; this.rerender(); });
          };
          poll();
        }).catch((e) => { job.state = "error"; job.error = e.message; this.rerender(); });
        this.rerender();
        return;
      }
      this._runInPage(prepared, sig);
    }

    /** The whole workflow in the page, in small steps so it stays responsive. */
    _runInPage(prepared, sig) {
      const job = (this.job = { state: "running", stage: "Working out each method", progress: 0.01, sig });
      this.rerender();
      const g = prepared.graph, target = this.target;
      const steps = [];
      let lay = null, fam = null, rows = null;
      const tests = {};
      steps.push(() => { lay = target ? D().layers(g, target, { layerMs: LAYER_MS }) : null; });
      steps.push(() => { fam = D().families(g, lay, MG.withDeadline(20000, () => new MG.Catalogue(g))); rows = D().sampleRows(prepared, { onePerCluster: this.onePerCluster, seed: 1 }); });
      const total = () => Object.values(fam).reduce((s, v) => s + v.filter((i) => i.testable).length, 0);
      steps.push(() => {
        let k = 0;
        for (const [name, items] of Object.entries(fam)) {
          tests[name] = items.map(() => null);
          items.forEach((it, i) => {
            if (!it.testable) return;
            steps.push(() => {
              tests[name][i] = D().testOne(prepared.data, it.spec, rows, { permutations: this.permutations, seed: ++k });
              job.stage = `Test ${k} of ${total()}`;
              job.progress = 0.05 + 0.6 * (k / Math.max(1, total()));
            });
          });
        }
        steps.push(() => { for (const name of Object.keys(tests)) D().adjust(tests[name], this.alpha); job.stage = "Estimating"; job.progress = 0.7; });
        steps.push(() => {
          const estimates = lay && target ? D().estimateLayers(prepared, target, lay, { bootstrap: this.bootstrap, seed: 1 }) : null;
          const asJson = (it) => ({ statement: String(it.statement), testable: it.testable, recorded: it.recorded || null, reason: it.reason, test: it.test ? String(it.test) : it.testable ? String(it.statement) : null });
          job.result = {
            source: "page", target, alpha: this.alpha, rows: prepared.n, layers: lay,
            graph: { latentAdded: prepared.latentAdded, collapsed: prepared.collapsed, name: g.name },
            families: Object.fromEntries(Object.entries(fam).map(([k, v]) => [k, v.map(asJson)])),
            groups: { "All rows": { rows: prepared.n, testedRows: rows.length, tests, estimates } },
          };
          if (this.truth && target && this.truth[target] !== undefined) job.result.truth = this.truth[target];
          job.state = "done";
          job.progress = 1;
        });
      });
      const tick = () => {
        if (job !== this.job || job.cancelled) return;
        const until = performance.now() + 30;
        try {
          while (steps.length && performance.now() < until) steps.shift()();
        } catch (e) {
          job.state = "error";
          job.error = e.message;
          this.rerender();
          return;
        }
        if (steps.length) { this._progress(); setTimeout(tick, 0); }
        else { this.group = "All rows"; this.rerender(); }
      };
      setTimeout(tick, 30);
    }

    // ---------------------------------------------------------------- the layers

    _layers(res) {
      const groups = Object.keys(res.groups);
      if (!groups.includes(this.group)) this.group = groups[0];
      const gr = res.groups[this.group];
      const lay = res.layers;
      const out = [];
      const tabs = groups.length > 1 ? h("div", { class: "segmented", role: "group", "aria-label": "Rows analysed", style: { flexWrap: "wrap" } },
        groups.map((n) => h("button", { "aria-pressed": String(n === this.group), onClick: () => { this.group = n; this.rerender(); } }, `${n} (${res.groups[n].rows.toLocaleString("en-US")})`))) : null;
      out.push(h("div", { class: "panel-section" },
        h("h3", null, "Results", h("span", { class: "aside" }, res.dagitty ? `dagitty ${res.dagitty}` : "computed in the page")),
        tabs,
        h("p", { class: "muted small" }, `${MG.plural(gr.rows, "row")}; tests on ${MG.plural(gr.testedRows, "row")}${gr.testedRows < gr.rows ? " (one per cluster)" : ""}. Each family of tests gets its own Holm correction at α = ${res.alpha}.`),
        res.graph.collapsed && res.graph.collapsed.length ? h("p", { class: "faint small" }, `Treated as fully observed (never missing): ${res.graph.collapsed.join(", ")}.`) : null,
        this._testsChart(res, gr)));
      out.push(this._layerTests(1, "Conditional independences", "Section 4, Theorems 4–5", "conditional", res, gr,
        "Each claim the graph makes about recorded variables, tested where Theorem 5 allows. Claims of the form X ⫫ R_X cannot be tested."));
      if (lay) {
        out.push(this._mechanism(res, gr, lay));
        out.push(this._cases(res, gr, lay));
        out.push(this._sequential(res, gr, lay));
        out.push(this._rfactor(res, gr, lay));
        out.push(this._intervention(res, gr, lay));
        out.push(this._theorem3(lay));
        out.push(this._compare(res, gr));
        out.push(this._sensitivity(res));
        out.push(this._save(res));
      }
      return out;
    }

    _layer(n, title, cite, key, summary, body) {
      const open = this.open.has(key);
      return h("div", { class: "panel-section layer" },
        h("button", { class: "layer-head", "aria-expanded": String(open), onClick: () => { open ? this.open.delete(key) : this.open.add(key); this.rerender(); } },
          h("span", { class: "layer-num" }, String(n)), h("span", { class: "layer-title" }, title), h("span", { class: "aside" }, cite)),
        h("div", { class: "layer-summary" }, summary),
        open ? h("div", { class: "layer-body" }, body) : null);
    }

    _timedOut(layer) {
      return this._verdict("err", `No verdict within ${layer.seconds} s`, "The search was stopped. This says nothing about whether this method applies; the other layers are unaffected.");
    }

    _verdict(tone, title, why) {
      return h("div", { class: ["verdict", tone] }, tone === "err" ? null : h("span", { class: "mark" }, icon(tone === "yes" ? "check" : "cross")), h("b", null, title), h("span", { class: "why" }, why));
    }

    _testSummary(items, results) {
      const tested = results.filter((r) => r && r.pHolm !== undefined && r.pHolm !== null);
      const rejected = tested.filter((r) => r.rejected);
      const untestable = items.filter((i) => !i.testable).length;
      return { tested, rejected, untestable };
    }

    _testList(items, results, { limit = 12, key }) {
      const pairs = items.map((it, i) => ({ it, r: results[i] })).filter((x) => x.it.testable);
      pairs.sort((a, b) => ((a.r && a.r.pUsed) ?? 2) - ((b.r && b.r.pUsed) ?? 2));
      const all = this.open.has(key + ":all");
      const shown = all ? pairs : pairs.slice(0, limit);
      return h("div", null,
        h("div", { class: "test-list" }, shown.map(({ it, r }) => this._testRow(it, r))),
        pairs.length > shown.length ? h("button", { class: "btn small", style: { marginTop: "6px" }, onClick: () => { this.open.add(key + ":all"); this.rerender(); } }, `Show all ${pairs.length}`) : null);
    }

    _testRow(it, r) {
      const chips = [];
      if (!r) chips.push(h("span", { class: "faint small" }, "not run"));
      else if (r.note && !r.df) chips.push(h("span", { class: "faint small" }, r.note));
      else {
        chips.push(h("span", { class: "chip-stat" }, `n ${Number(r.n).toLocaleString("en-US")}`));
        chips.push(h("span", { class: "chip-stat", title: "DAGitty's chi-square p-value" }, `p ${fmtP(r.p)}`));
        if (r.pPerm !== undefined && r.pPerm !== null) chips.push(h("span", { class: "chip-stat", title: `Permutation p-value (${Number(r.permutations || 0).toLocaleString("en-US")} permutations)` }, `perm ${fmtP(r.pPerm)}`));
        if (r.pHolm !== undefined && r.pHolm !== null) chips.push(h("span", { class: "chip-stat", title: "Holm-adjusted p-value" }, `Holm ${fmtP(r.pHolm)}`));
        chips.push(h("span", { class: "chip-stat", title: "RMSEA: size of the departure from independence (0 = none)" }, `RMSEA ${fmtX(r.rmsea, 3)}`));
        if (r.sparse) chips.push(h("span", { class: "tag warn", title: "Fewer than 5 records per degree of freedom: the permutation p-value is the one to use" }, "sparse"));
        chips.push(h("span", { class: ["tag", r.rejected ? "warn" : "testable"] }, r.rejected ? "rejected" : "not rejected"));
      }
      const text = it.recorded || it.statement;
      return h("div", { class: ["test-row", r && r.rejected ? "is-rejected" : null] },
        h("button", { class: "linkish mono", title: "Show on the graph", onClick: () => this._show(it.test || it.statement) }, text),
        h("div", { class: "chip-row" }, chips));
    }

    _show(text) {
      try {
        const st = MG.Statement.parse(text);
        if ([...st.x, ...st.y, ...st.z].every((n) => this.store.graph().has(n))) this.app.showStatement(st.toString(), { stay: true });
      } catch (e) {
        /* a statement in recorded variables only */
      }
    }

    _untestableList(items) {
      const list = items.filter((i) => !i.testable);
      if (!list.length) return null;
      return h("details", { class: "derivation" }, h("summary", null, `Cannot be checked in recorded data (${list.length})`),
        list.map((i) => h("div", { class: "test-row" }, h("button", { class: "linkish mono", onClick: () => this._show(i.statement) }, i.statement), h("div", { class: "faint small" }, i.reason))));
    }

    _layerTests(n, title, cite, key, res, gr, lead) {
      const items = res.families[key] || [], results = gr.tests[key] || [];
      const { tested, rejected, untestable } = this._testSummary(items, results);
      const summary = rejected.length
        ? this._verdict("no", `${MG.plural(rejected.length, "claim")} rejected`, `of ${tested.length} tested; ${untestable} cannot be tested`)
        : this._verdict("yes", "No claim rejected", `${tested.length} tested; ${untestable} cannot be tested. Not rejected is not the same as confirmed.`);
      return this._layer(n, title, cite, key, summary, h("div", null, h("p", { class: "muted small" }, lead), this._testList(items, results, { key }), this._untestableList(items)));
    }

    _mechanism(res, gr, lay) {
      const m = lay.mechanism;
      const fam = (k) => this._testSummary(res.families[k] || [], gr.tests[k] || []);
      const mc = fam("mcar"), vm = fam("vmar");
      const line = (label, s, testable, text) => h("div", { class: "test-row" },
        h("b", null, label),
        h("div", { class: "muted small" }, !testable ? text : s.rejected.length ? `The data contradict ${label}: ${s.rejected.length} of its ${s.tested.length} implications are rejected.` : `${s.tested.length} implications tested, none rejected.`));
      const summary = this._verdict(m.mechanism === "MNAR" ? "no" : "yes", `The graph says ${m.mechanism}`, m.text);
      return this._layer(2, "Missingness mechanism", "Section 2.2, Theorem 6, Corollary 3", "mechanism", summary, h("div", null,
        h("p", { class: "muted small" }, "What MCAR and v-MAR would imply, tested whatever the graph says. If the data contradict MCAR, complete-case estimates are biased; if they contradict v-MAR, missingness depends on values that are themselves missing."),
        line("MCAR", mc, m.mcarTestable, m.mcarText), line("v-MAR", vm, m.vmarTestable, m.vmarText),
        (res.families.mcar || []).length ? h("details", { class: "derivation" }, h("summary", null, "MCAR's implications"), this._testList(res.families.mcar, gr.tests.mcar || [], { key: "mcar" })) : null,
        (res.families.vmar || []).length ? h("details", { class: "derivation" }, h("summary", null, "v-MAR's implications"), this._testList(res.families.vmar, gr.tests.vmar || [], { key: "vmar" })) : null));
    }

    _est(gr, key) {
      return gr.estimates && gr.estimates.estimates ? gr.estimates.estimates[key] : null;
    }

    _estCell(gr, key, label) {
      const e = this._est(gr, key);
      if (!e) return null;
      return h("div", { class: "stat" }, h("b", null, fmtX(e.value)), h("span", null, label || e.label),
        h("span", { class: "faint" }, e.interval ? `${fmtX(e.interval[0], 3)} to ${fmtX(e.interval[1], 3)}` : e.note || (e.undefined ? `no interval: ${pct(e.undefined)} of bootstrap samples undefined` : "")));
    }

    _formula(expr) {
      return expr ? M().formula(expr, { lhs: M().query([this.job.result.target], []) }) : null;
    }

    _cases(res, gr, lay) {
      const c = lay.cases;
      const ok = c.complete.holds || c.available.holds;
      const summary = ok ? this._verdict("yes", c.complete.holds ? "Complete cases are enough" : "Available cases are enough", c.complete.holds ? c.complete.statement : c.available.statement)
        : this._verdict("no", "Complete cases are not enough", `The graph does not imply ${c.available.statement}, so the share among recorded results is biased in general.`);
      return this._layer(3, "Complete and available cases", "Corollary 2", "cases", summary, h("div", null,
        h("div", { class: "stat-grid" }, this._estCell(gr, "complete_cases"), res.truth !== undefined ? h("div", { class: "stat" }, h("b", null, fmtX(res.truth)), h("span", null, "Truth"), h("span", { class: "faint" }, "simulated, before values went missing")) : null)));
    }

    _assumptions(key, res, gr) {
      const items = res.families[key] || [];
      if (!items.length) return null;
      const results = gr.tests[key] || [];
      const checked = items.filter((i) => i.testable).length;
      return h("details", { class: "derivation", open: true }, h("summary", null, `What it assumes (${items.length}; ${checked} testable)`),
        items.map((it, i) => it.testable ? this._testRow(it, results[i])
          : h("div", { class: "test-row" }, h("button", { class: "linkish mono", onClick: () => this._show(it.statement) }, it.statement),
            h("div", { class: "chip-row" }, h("span", { class: "tag never" }, "cannot be checked"), h("span", { class: "faint small" }, it.reason)))),
        h("p", { class: "faint small" }, "The untestable assumptions must come from how results are produced and recorded (who is tested, cascade rules, transfer), not from the data."));
    }

    _sequential(res, gr, lay) {
      const s = lay.sequential;
      if (s && s.timedOut) return this._layer(4, "Sequential factorisation", "Theorem 1", "sequential", this._timedOut(s), null);
      if (!s || !s.found) return this._layer(4, "Sequential factorisation", "Theorem 1", "sequential",
        this._verdict("err", "No admissible ordered factorisation found", lay.theorem3.applies ? "Theorem 3 rules out recovery." : "Other methods may still recover it."), null);
      return this._layer(4, "Sequential factorisation", "Theorem 1, Definition 2", "sequential",
        h("div", { class: "stat-grid" }, this._estCell(gr, "sequential_plugin", "Plug-in"), this._estCell(gr, "sequential_logistic", "Logistic factors")),
        h("div", null, h("p", { class: "muted small" }, "The prevalence as a product of factors, each of which recorded data can estimate because of an independence the graph implies."),
          this._formula(s.expr), this._assumptions("sequential", res, gr)));
    }

    _rfactor(res, gr, lay) {
      const r = lay.rfactorisation;
      const t2 = r && r.theorem2;
      const t2text = !t2 ? "" : t2.applies ? (t2.recoverable ? "Theorem 2 applies: the joint distribution is recoverable." : `Theorem 2 applies and fails: ${t2.violations.join("; ")}.`)
        : `Theorem 2 does not apply: indicators are linked (${t2.edgesBetweenIndicators.slice(0, 3).map((e) => e.join("–")).join(", ")}${t2.edgesBetweenIndicators.length > 3 ? ", …" : ""}); the general R-factorisation below is used.`;
      if (r && r.timedOut) return this._layer(5, "R-factorisation", "Section 3.2, Theorem 2", "rfactorisation", this._timedOut(r), null);
      if (!r || !r.found) return this._layer(5, "R-factorisation", "Section 3.2, Theorem 2", "rfactorisation",
        this._verdict("err", "No R-factorisation found", t2text || "Theorem 3 rules out recovery."), null);
      const weight = gr.estimates && gr.estimates.rfactorisation_weight_mean;
      return this._layer(5, "R-factorisation", "Section 3.2, Theorem 2, Eq. (4)", "rfactorisation",
        h("div", { class: "stat-grid" }, this._estCell(gr, "rfactorisation", "Weighting (plug-in)"), this._estCell(gr, "rfactorisation_logistic", "Logistic factors")),
        h("div", null,
          h("p", { class: "muted small" }, "P(V) = P(V*, R = 0) / P(R = 0 | V), with P(R = 0 | V) a product over the indicators. Estimated by weighting each complete record by 1 / P(R = 0 | its values): the same number as the formula's plug-in value."),
          h("p", { class: "faint small" }, t2text),
          h("ol", { class: "steps" }, r.factors.map((f) => h("li", null,
            h("div", { class: "step-title mono" }, `P(${f.indicator} = 0 | ${[...f.given, ...f.zeros.map((z) => z + " = 0")].join(", ") || "∅"})`),
            f.viaDo ? h("div", { class: "muted small" }, "recovered with the do-calculus (Appendix A.2)") : null))),
          weight !== undefined && weight !== null ? h("p", { class: "faint small" }, `Mean weight ${fmtX(weight, 3)}: the estimated P(V) adds up to this; far from 1 means the factors and the data disagree.`) : null,
          this._formula(r.expr), this._assumptions("rfactorisation", res, gr)));
    }

    _intervention(res, gr, lay) {
      const v = lay.intervention;
      if (v && v.timedOut) return this._layer(6, "Recovery by intervention", "Section 3.3", "intervention", this._timedOut(v), null);
      if (!v || !v.found) return this._layer(6, "Recovery by intervention", "Section 3.3", "intervention",
        this._verdict("err", "Not found", "P(target* | do(R = 0)) is not identified by the ID algorithm in this graph; the other layers may still recover the prevalence."), null);
      return this._layer(6, "Recovery by intervention", "Section 3.3, Example 6", "intervention",
        h("div", { class: "stat-grid" }, this._estCell(gr, "intervention", "Plug-in")),
        h("div", null, h("p", { class: "muted small" }, `No indicator causes a substantive variable, so the prevalence equals P(${this.job.result.target}* | do(${v.R.map((x) => x + " = 0").join(", ")})), which the ID algorithm expresses in recorded data.`),
          this._formula(v.expr)));
    }

    _theorem3(lay) {
      const t = lay.theorem3;
      return this._layer(7, "Non-recoverability", "Theorem 3", "theorem3",
        t.applies ? this._verdict("no", "Not recoverable", t.text) : this._verdict("yes", "Theorem 3 does not apply", "No variable is joined to its own indicator in the way the theorem forbids."), null);
    }

    _compare(res, gr) {
      const E = gr.estimates;
      if (!E || E.error) return E && E.error ? h("div", { class: "panel-section" }, h("div", { class: "problem" }, E.error)) : null;
      const rows = Object.entries(E.estimates).map(([k, e]) => h("div", { class: "test-row" },
        h("b", null, e.label),
        h("div", { class: "chip-row" },
          h("span", { class: "chip-stat" }, fmtX(e.value)),
          e.interval ? h("span", { class: "chip-stat" }, `${fmtX(e.interval[0], 3)} to ${fmtX(e.interval[1], 3)}`) : null,
          e.note ? h("span", { class: "faint small" }, e.note) : null)));
      const diffs = (E.differences || []).map((d) => h("div", { class: "test-row" },
        h("span", { class: "small" }, `${E.estimates[d.a].label} − ${E.estimates[d.b].label}`),
        h("div", { class: "chip-row" }, h("span", { class: "chip-stat" }, fmtX(d.value)),
          d.interval ? h("span", { class: "chip-stat" }, `${fmtX(d.interval[0], 3)} to ${fmtX(d.interval[1], 3)}`) : null,
          d.agree === null ? null : h("span", { class: ["tag", d.agree ? "testable" : "warn"] }, d.agree ? "agree" : "differ"))));
      const differ = (E.differences || []).filter((d) => d.agree === false);
      return h("div", { class: "panel-section" },
        h("h3", null, "Every estimate", h("span", { class: "aside" }, `${E.bootstrap} bootstrap samples`)),
        this._forestChart(res),
        res.truth !== undefined ? h("p", { class: "muted small" }, `Simulated truth: ${fmtX(res.truth)}.`) : null,
        h("div", null, rows),
        diffs.length ? h("div", { class: "slot-label-row" }, "Differences between routes") : null, h("div", null, diffs),
        differ.length ? h("div", { class: "problem", style: { marginTop: "8px" } }, "Some routes differ by more than sampling error. Each uses different assumptions, so one of them is false, or one estimator suffers from small cells (plug-in versions with many cells are the usual cause). Compare the logistic versions before blaming the graph.") : null,
        h("p", { class: "faint small" }, "Plug-in versions use frequencies and need records in every cell; logistic versions assume no interactions between the conditioning variables."));
    }

    // ---------------------------------------------------------------- charts (MG.chartspec, Plotly)

    _testsChart(res, gr) {
      const any = Object.values(gr.tests || {}).some((v) => (v || []).some((r) => r && r.pHolm !== undefined && r.pHolm !== null));
      if (!any) return null;
      return MG.ui.charts.chart((theme, mode) => MG.chartspec.testStrip(theme, mode, res.families, gr.tests,
        "How far the data depart from each claim", `${this.group} · each dot one tested claim`),
        "Effect size (RMSEA) of every tested statement by family; red diamonds are rejected after Holm's correction. Values are listed in the layers below.");
    }

    _forestChart(res) {
      const rows = [];
      for (const [scope, g] of Object.entries(res.groups)) {
        const est = g.estimates && g.estimates.estimates;
        if (!est) continue;
        for (const [method, e] of Object.entries(est)) rows.push({ scope, method, value: e.value, interval: e.interval });
      }
      if (!rows.some((r) => r.value !== null && r.value !== undefined)) return null;
      return MG.ui.charts.chart((theme, mode) => MG.chartspec.forest(theme, mode, rows, `Prevalence of ${res.target} = 1 by method`,
        Object.keys(res.groups).join(", ")), "Every estimate with its 95% bootstrap interval; the estimate over all rows is the diamond in ink. Values are listed below.");
    }

    _sensitivity(res) {
      const curves = {}, cc = {};
      for (const [scope, g] of Object.entries(res.groups)) {
        if (g.sensitivity) curves[scope] = g.sensitivity;
        const e = g.estimates && g.estimates.estimates && g.estimates.estimates.complete_cases;
        if (e) cc[scope] = e.value;
      }
      if (!Object.keys(curves).length) {
        return h("div", { class: "panel-section" }, h("h3", null, "If unreported results differ", h("span", { class: "aside" }, "Section 3.4")),
          h("p", { class: "muted small" }, "The self-masking sensitivity curve is computed when the analysis runs on the server (amr-mdag serve) or in the pipeline."));
      }
      const scope = Object.keys(curves).includes(this.group) ? this.group : Object.keys(curves)[0];
      const one = { [scope]: curves[scope] };
      return h("div", { class: "panel-section" },
        h("h3", null, "If unreported results differ", h("span", { class: "aside" }, "Section 3.4")),
        h("p", { class: "muted small" }, "What recovery cannot test is whether unreported results resemble reported ones. λ shifts the log odds of resistance among unreported results; λ = 0 is the graph's formula."),
        MG.ui.charts.chart((theme, mode) => MG.chartspec.sensitivity(theme, mode, one, `Prevalence of ${res.target} = 1 against λ`,
          `${scope} · sequential factorisation, logistic factors`, { completeCase: cc }),
          "The band is the 95% bootstrap interval; the flat line is the complete-case estimate."));
    }

    _save(res) {
      return h("div", { class: "panel-section" }, h("h3", null, "Save"),
        h("div", { class: "filters" },
          h("button", { class: "btn small", onClick: () => MG.ui.download("mohan-pearl-check.md", this._markdown(res), "text/markdown") }, "Report (.md)"),
          h("button", { class: "btn small", onClick: () => MG.ui.download("mohan-pearl-check.json", JSON.stringify(res, null, 1), "application/json") }, "Results (.json)")));
    }

    _markdown(res) {
      const out = [`# ${res.graph.name || "Graph"}: Mohan & Pearl's workflow on ${this.source}`, "",
        `Target: P(${res.target} = 1). ${MG.plural(res.rows, "row")}. ${res.dagitty ? `Tests: dagitty ${res.dagitty} (ciTest, cis.chisq)` : "Tests: DAGitty's chi-square test computed in the page"}, with permutation p-values; Holm's correction within each family at α = ${res.alpha}.`, ""];
      if (res.graph.collapsed && res.graph.collapsed.length) out.push(`Never missing, treated as fully observed: ${res.graph.collapsed.join(", ")}.`, "");
      for (const [name, gr] of Object.entries(res.groups)) {
        out.push(`## ${name} (${gr.rows} rows; tests on ${gr.testedRows})`, "");
        for (const [fam, items] of Object.entries(res.families)) {
          const results = gr.tests[fam] || [];
          const s = this._testSummary(items, results);
          out.push(`### Tests of ${FAMILY[fam] || fam}: ${s.rejected.length} of ${s.tested.length} rejected`, "");
          if (s.tested.length) {
            out.push("| Statement (recorded data) | n | p | permutation p | Holm p | RMSEA | result |", "|---|---|---|---|---|---|---|");
            items.forEach((it, i) => {
              const r = results[i];
              if (!it.testable || !r) return;
              out.push(`| \`${it.recorded || it.statement}\` | ${r.n} | ${fmtP(r.p)} | ${fmtP(r.pPerm)} | ${fmtP(r.pHolm)} | ${fmtX(r.rmsea, 3)} | ${r.df ? (r.rejected ? "**rejected**" : "not rejected") : r.note} |`);
            });
            out.push("");
          }
          const un = items.filter((i) => !i.testable);
          if (un.length && fam !== "conditional") { for (const i of un) out.push(`- cannot be checked: \`${i.statement}\` (${i.reason})`); out.push(""); }
        }
        if (gr.estimates && gr.estimates.estimates) {
          out.push("### Estimates", "", "| Method | Estimate | Interval |", "|---|---|---|");
          for (const e of Object.values(gr.estimates.estimates)) out.push(`| ${e.label} | ${fmtX(e.value)} | ${e.interval ? `${fmtX(e.interval[0])} to ${fmtX(e.interval[1])}` : e.note || "–"} |`);
          if (res.truth !== undefined) out.push(`| Truth (simulated) | ${fmtX(res.truth)} | |`);
          out.push("");
          for (const d of gr.estimates.differences || []) out.push(`- ${gr.estimates.estimates[d.a].label} − ${gr.estimates.estimates[d.b].label}: ${fmtX(d.value)}${d.interval ? ` (${fmtX(d.interval[0])} to ${fmtX(d.interval[1])}, ${d.agree ? "agree" : "differ"})` : ""}`);
          out.push("");
        }
      }
      const lay = res.layers;
      if (lay) {
        out.push("## Methods", "", `- Mechanism (Section 2.2): ${lay.mechanism.mechanism}.`,
          `- Corollary 2: complete cases ${lay.cases.complete.holds ? "suffice" : "do not suffice"}.`,
          `- Theorem 1: ${lay.sequential && lay.sequential.found ? "`" + MG.expr.toText(lay.sequential.expr) + "`" : lay.sequential && lay.sequential.timedOut ? "no verdict within the time limit" : "no admissible ordered factorisation found"}.`,
          `- R-factorisation: ${lay.rfactorisation && lay.rfactorisation.found ? "`" + MG.expr.toText(lay.rfactorisation.expr) + "`" : lay.rfactorisation && lay.rfactorisation.timedOut ? "no verdict within the time limit" : "not found"}.`,
          `- Section 3.3: ${lay.intervention && lay.intervention.found ? "`" + MG.expr.toText(lay.intervention.expr) + "`" : lay.intervention && lay.intervention.timedOut ? "no verdict within the time limit" : "not identified"}.`,
          `- Theorem 3: ${lay.theorem3.applies ? lay.theorem3.text : "does not apply"}.`, "");
      }
      out.push("Data can contradict a graph but not confirm it; independences of the form X ⫫ R_X are never testable (Mohan & Pearl 2021, Theorem 4).", "");
      return out.join("\n");
    }
  }

  MG.ui.DataPanel = DataPanel;
})(globalThis.MG);
