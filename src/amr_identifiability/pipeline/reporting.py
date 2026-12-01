"""The publication report: one self-contained HTML file, a Markdown version, CSV tables and figures.

    report/index.html          the report: interactive Plotly figures (light and dark), works offline
    report/report.md           the same text and tables in Markdown
    report/tables/*.csv        estimates, differences, tests, sensitivity curves, sample description
    report/figures/*.svg|pdf|png  every figure for publication (light theme; amr_identifiability.figures)

Figures per model and target: the forest plot of every estimate, the departures of every tested
claim, and the self-masking sensitivity curve.
"""

from __future__ import annotations

import csv
import html
import json
import platform
from pathlib import Path

def figs_organism(raw: str) -> str:
    from amr_identifiability.figures import organism_name

    return organism_name(raw)


LAYER_NAMES = [
    ("conditional", "Conditional independences", "Section 4, Theorems 4–5"),
    ("mechanism", "Missingness mechanism", "Section 2.2, Theorem 6, Corollary 3"),
    ("cases", "Complete and available cases", "Corollary 2"),
    ("sequential", "Sequential factorisation", "Theorem 1"),
    ("rfactorisation", "R-factorisation", "Section 3.2, Theorem 2"),
    ("intervention", "Recovery by intervention", "Section 3.3"),
    ("theorem3", "Non-recoverability", "Theorem 3"),
]
FAMILY = {"conditional": "Graph claims (DAGitty)", "mcar": "MCAR's claims", "vmar": "v-MAR's claims",
          "sequential": "Sequential factorisation's assumptions", "rfactorisation": "R-factorisation's assumptions"}
PALETTE = ["#3b5bdb", "#c2255c", "#2b8a3e", "#e67700", "#5f3dc4", "#0b7285", "#495057"]


# ---------------------------------------------------------------------- formulas as text


def _col(c: str) -> str:
    return c[:-5] + "*" if c.endswith("_star") else c


def expr_text(e) -> str:
    if e is None:
        return ""
    t = e["t"]
    if t == "one":
        return "1"
    if t == "P":
        ev = ", ".join(_col(c) + (f" = {v}" if not isinstance(v, str) else "") for c, v in e["vars"])
        gv = ", ".join(_col(c) + (f" = {v}" if not isinstance(v, str) else "") for c, v in e["given"])
        return f"P({ev}{' | ' + gv if gv else ''})"
    if t == "sum":
        return f"Σ_{{{', '.join(e['over'])}}} {expr_text(e['body'])}"
    if t == "prod":
        return " ".join(expr_text(f) for f in e["factors"])
    if t == "frac":
        return f"[{expr_text(e['num'])}] / [{expr_text(e['den'])}]"
    if t == "add":
        return "(" + " + ".join(expr_text(f) for f in e["terms"]) + ")"
    return str(e)


def _not_found(layer: dict) -> str:
    return f"no verdict within {layer['seconds']:g} s (search stopped)" if layer.get("timedOut") else "not found"


def fmt(v, d=4):
    return "–" if v is None else f"{v:.{d}f}"


def fmt_p(p):
    return "–" if p is None else (f"{p:.1e}" if p < 0.001 else f"{p:.3f}")


def ci(iv, d=4):
    return "" if not iv else f"{iv[0]:.{d}f} to {iv[1]:.{d}f}"


# ---------------------------------------------------------------------- the report


def decisions(study, results) -> list[tuple[str, str]]:
    s = study
    out = [
        ("Unit of analysis", f"culture order with {s.organism.title()} identified (ARMD episode builder); one order is one record"),
        ("Cascade", f"upstream {', '.join(s.upstream)}; downstream {s.downstream}"),
        ("Intermediate results", "a reported intermediate result counts as non-resistant (observed)" if s.intermediate == "nonresistant"
         else "intermediate results count as missing (this makes missingness depend on the result)"),
        ("Prior exposure (A)", f"exposure in the 90 days before the culture; exposure times read as {s.relative_days} "
                               "(ARMD's prior-exposure table has only positive day counts)"),
        ("Age groups (G)", f"lower bounds {', '.join(f'{c:g}' for c in s.age_cuts)} (ARMD age bands are not split)"),
        ("ADI groups (D)", "deciles 1–3, 4–5, 6–7, 8–10 (or percentile quartiles)" if s.adi_cuts == "auto" else f"cut points {s.adi_cuts}"),
        ("Calendar period (T)", f"breaks at {', '.join(map(str, s.period_breaks))} (recorded, jittered order year)"),
        ("Specimen (S)", f"{', '.join(s.specimens)}; other specimen labels grouped with the last"),
        ("Care setting (W)", "inpatient, outpatient, emergency department, ICU; when several are flagged ICU > emergency department > "
                             "inpatient > outpatient (an admission through the emergency department counts as emergency); none flagged is its own level"),
        ("Sex (B), age (G)", "fully observed; orders without either are left out ("
         + (", ".join(f"{n}: {m['summary'].get('coding', {}).get('excluded', '?')}" for n, m in results["sites"].items()) or "none") + ")"),
        ("Comorbidity (C)", "Elixhauser categories recorded more than 90 days before the culture (before the exposure window): "
                            "none, 1–2, 3–4, 5 or more; an order without comorbidity records counts as none"),
        ("Prior organism (H), nursing facility (N)", "H: a prior infecting organism recorded more than 90 days before the culture; "
                                                     "N: any recorded nursing-facility visit (ARMD gives no date)"),
        ("Selective reporting between upstream drugs", "; ".join(s.reporting) or "none"),
        ("Nodes absent from the data", ", ".join(f"{k} treated as {v}" for k, v in s.absent.items()) or "none"),
        ("Tests", f"DAGitty's stratified chi-square (ciTest, cis.chisq) computed from counts; permutation p-values "
                  f"({s.permutations} permutations, more when p is small); Holm within each family; α = {s.alpha}; "
                  f"{'one random order per patient' if s.one_per_patient else 'every order'}"),
        ("Bootstrap", f"{s.bootstrap} Poisson bootstrap replicates of patients (seed {s.seed})"),
        ("Across sites", "site-size-weighted average of site estimates; pooled tests stratified by site"),
        ("Self-masking sensitivity", f"exponential tilt λ on {s.lambdas[0]:g} … {s.lambdas[-1]:g}"
                                     + (f"; prior {json.dumps(s.prior)}" if s.prior else "; no prior")),
    ]
    if s.evidence:
        out.append(("Cascade evidence", f"{Path(s.evidence).name}; an arrow Yj → R_Yk is kept when the escalation-ratio interval excludes 1 ({s.evidence_rule})"))
    return out


def write(study, results: dict, dest: Path | None = None, static: bool = True) -> Path:
    dest = Path(dest or study.out / "report")
    (dest / "tables").mkdir(parents=True, exist_ok=True)
    (dest / "figures").mkdir(parents=True, exist_ok=True)
    md, body = [], []
    H = lambda level, text: (md.append("#" * level + " " + text + "\n"), body.append(f"<h{level}>{html.escape(text)}</h{level}>"))  # noqa: E731
    P = lambda text: (md.append(text + "\n"), body.append(f"<p>{html.escape(text)}</p>"))  # noqa: E731

    def table(head, rows, name=None):
        md.append("| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in rows))
        body.append("<div class='table'><table><thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr></thead><tbody>"
                    + "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table></div>")
        if name:
            with open(dest / "tables" / f"{name}.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(head)
                w.writerows(rows)

    from amr_identifiability import figures as figs

    exported = []

    def figure(name, build, caption, data_csv):
        """One figure: interactive (light and dark) in the page, static files for publication."""
        light, dark = build("light"), build("dark")
        if not light.data:
            return
        files = figs.export(light, dest / "figures" / name) if static else []
        exported.extend(files)
        links = " · ".join(f'<a href="figures/{f.name}">{f.suffix[1:].upper()}</a>' for f in files)
        safe = lambda f: figs.figure_json(f).replace("</", "<\\/")  # noqa: E731
        body.append(f'<figure class="chart"><div class="plot" role="img" aria-label="{html.escape(caption)}"></div>'
                    f'<script type="application/json" class="fig-light">{safe(light)}</script>'
                    f'<script type="application/json" class="fig-dark">{safe(dark)}</script>'
                    f'<figcaption>{html.escape(caption)} <span class="links">{links}{" · " if links else ""}'
                    f'<a href="{data_csv}">data (CSV)</a></span></figcaption></figure>')
        md.append(f"![{name}](figures/{name}.svg)\n\n*{caption}* Data: `{data_csv}`.\n" if files else f"*{caption}* Data: `{data_csv}`.\n")

    H(1, study.name)
    sites = results["sites"]
    P(f"Prevalence of resistance to {study.downstream} in {figs_organism(study.organism)} culture orders, recovered from incomplete susceptibility "
      f"results with the methods of Mohan and Pearl (2021). {len(sites)} site(s): {', '.join(sites)}. Run {results['plan_digest']}, "
      f"settings {results['study_digest']}.")

    H(2, "Data")
    rows = []
    for name, m in sites.items():
        sm = m["summary"]
        for d in sm["drugs"]:
            share = d["resistant"] / d["tested"] if d["tested"] else None
            rows.append([name, d["drug"], d["node"], sm["records"], sm["patients"], d["tested"], f"{100 * d['missing']:.1f}%",
                         d["resistant"], "–" if share is None else f"{100 * share:.2f}%"])
    table(["Site", "Drug", "Node", "Orders", "Patients", "Results", "Missing", "Resistant", "Resistant among results"], rows, "sample")

    H(2, "Analysis decisions")
    table(["Decision", "Choice"], decisions(study, results), "decisions")

    if results.get("evidence"):
        H(2, "Cascade evidence (prior structure)")
        P("From the AMR cascade platform: how much each upstream result changes testing of the downstream drug. "
          "The cascade-informed graph keeps Yj → R_Yk only where the interval excludes 1; layer 1 then tests the removed arrows.")
        table(["Node", "Upstream drug", "Escalation ratio", "Bootstrap interval", "Sites", "Status", "Arrow in M1-cascade"],
              [[e["node"], e["drug"], fmt(e.get("observed_escalation_ratio"), 2), ci([e.get("bootstrap_er_ci_lower"), e.get("bootstrap_er_ci_upper")], 2)
                if e.get("found") else "–", e.get("site_replication_n", "–"), e.get("validation_status", "not in evidence"),
                {True: "kept", False: "removed", None: "kept (no evidence)"}[e.get("supported")]] for e in results["evidence"]], "cascade_evidence")

    est_rows, diff_rows, test_rows, curve_rows = [], [], [], []
    for model, m in results["models"].items():
        H(2, f"Model {model}")
        body.append(f"<details><summary>Graph (DAGitty)</summary><pre>{html.escape(m['dagitty'])}</pre></details>")
        md.append(f"<details><summary>Graph (DAGitty)</summary>\n\n```\n{m['dagitty']}\n```\n</details>\n")
        for target, t in m["targets"].items():
            if "error" in t:
                P(t["error"])
                continue
            lay = t["layers"]
            H(3, f"P({target} = 1): Mohan and Pearl's layers")
            lrows = []
            for key, title, cite in LAYER_NAMES:
                if key == "conditional":
                    continue
                v = lay.get(key) or {}
                if key == "mechanism":
                    verdict = f"{v.get('mechanism')} — {v.get('text', '')}"
                elif key == "cases":
                    verdict = "complete cases suffice" if v["complete"]["holds"] else "available cases suffice" if v["available"]["holds"] else "not enough"
                elif key == "theorem3":
                    verdict = ("not recoverable: " + v.get("text", "")) if v.get("applies") else "does not apply"
                elif key == "rfactorisation":
                    t2 = v.get("theorem2") or {}
                    verdict = (expr_text(v.get("expr")) if v.get("found") else _not_found(v)) + (
                        "" if not t2 else "; Theorem 2 " + ("applies" if t2.get("applies") else "does not apply (indicators are linked)"))
                else:
                    verdict = expr_text(v.get("expr")) if v.get("found") else _not_found(v)
                lrows.append([title, cite, verdict])
            table(["Layer", "Paper", "Result"], lrows)
            for scope, sc in t["scopes"].items():
                H(4, f"{scope}")
                srows = []
                for fam, items in t["families"].items():
                    res = sc["tests"].get(fam, [])
                    tested = [r for r in res if r and r.get("pHolm") is not None]
                    rej = [(it, r) for it, r in zip(items, res) if r and r.get("rejected")]
                    srows.append([FAMILY.get(fam, fam), len(items), len(tested), len(rej),
                                  "; ".join(it["recorded"] or it["statement"] for it, _ in rej[:6]) + (" …" if len(rej) > 6 else "")])
                    for it, r in zip(items, res):
                        if r:
                            test_rows.append([model, target, scope, fam, it["recorded"] or it["statement"], r["n"], r.get("df"), fmt_p(r.get("p")),
                                              fmt_p(r.get("pPerm")), fmt_p(r.get("pHolm")), fmt(r.get("rmsea"), 3), "rejected" if r.get("rejected") else "not rejected" if r.get("df") else r.get("note", "")])
                table(["Statements", "Total", "Tested", "Rejected (Holm)", "Rejected"], srows)
                e = sc["estimates"]
                erows = []
                for k, v in e["estimates"].items():
                    erows.append([v["label"], fmt(v["value"]), ci(v["interval"]), v.get("note", "")])
                    est_rows.append([model, target, scope, v["label"], v["value"], (v["interval"] or [None, None])[0], (v["interval"] or [None, None])[1], v.get("note", "")])
                table(["Method", "Estimate", "95% interval", "Note"], erows)
                for d in e.get("differences", []):
                    diff_rows.append([model, target, scope, e["estimates"][d["a"]]["label"], e["estimates"][d["b"]]["label"], d["value"],
                                      (d["interval"] or [None, None])[0], (d["interval"] or [None, None])[1], d["agree"]])
                if sc.get("prior"):
                    pr = sc["prior"]
                    P(f"Self-masking sensitivity, prior {json.dumps(pr['prior'])}: {fmt(pr['mean'])} ({ci(pr.get('interval'))}).")
                if sc.get("tipping_point") is not None:
                    P(f"Tipping point: at λ = {sc['tipping_point']:g} the estimate reaches the complete-case value.")
                c = sc.get("sensitivity")
                if c:
                    for kind, k in c["kinds"].items():
                        for l, v, iv in zip(c["lambdas"], k["value"], k["interval"] or [None] * len(c["lambdas"])):
                            curve_rows.append([model, target, scope, kind, l, v, (iv or [None, None])[0], (iv or [None, None])[1]])
            subtitle = f"{figs_organism(study.organism)}, {study.downstream} · {', '.join(t['scopes'])}"
            rows = [{"scope": scope, "method": k, "value": v["value"], "interval": v["interval"], "note": v.get("note", "")}
                    for scope, sc in t["scopes"].items() for k, v in sc["estimates"]["estimates"].items()]
            figure(f"forest_{model}_{target}", lambda mode, rows=rows: figs.forest(
                rows, f"{model}: prevalence of {study.downstream} resistance by method", subtitle, mode=mode),
                f"Every estimate of P({target} = 1) under {model}, with 95% bootstrap intervals; the across-sites estimate "
                "is the black diamond.", "tables/estimates.csv")
            figure(f"tests_{model}_{target}", lambda mode, t=t: figs.test_strip(
                {scope: sc["tests"] for scope, sc in t["scopes"].items()}, t["families"],
                f"{model}: how far the data depart from each tested claim", "Each dot is one claim; RMSEA 0 means no departure", mode=mode),
                "Effect size (RMSEA) of every tested statement, by family and site; red diamonds are rejected after Holm's correction.",
                "tables/tests.csv")
            curves = {scope: sc.get("sensitivity") for scope, sc in t["scopes"].items() if sc.get("sensitivity")}
            if curves:
                cc = {scope: sc["estimates"]["estimates"].get("complete_cases", {}).get("value") for scope, sc in t["scopes"].items()}
                tips = {scope: sc.get("tipping_point") for scope, sc in t["scopes"].items()}
                route = {c.get("route") for c in curves.values()}
                route_text = ("R-factorisation (weighting form), logistic factors, with the target's own indicator factor"
                              if route == {"rfactorisation"} else "Sequential factorisation, logistic factors, with the target's factor")
                figure(f"sensitivity_{model}_{target}", lambda mode, curves=curves, cc=cc, tips=tips, route_text=route_text: figs.sensitivity(
                    curves, f"{model}: prevalence if unreported results differ", f"{route_text} tilted by λ",
                    mode=mode, prior=study.prior, complete_case=cc, tipping=tips),
                    "λ = 0 is the graph's own formula; bands are 95% bootstrap intervals; the shaded range is the prior's ±1 SD.",
                    "tables/sensitivity.csv")
    for name, head, rows in (
        ("estimates", ["model", "target", "scope", "method", "estimate", "lower", "upper", "note"], est_rows),
        ("differences", ["model", "target", "scope", "a", "b", "difference", "lower", "upper", "agree"], diff_rows),
        ("tests", ["model", "target", "scope", "family", "statement", "n", "df", "p", "p_permutation", "p_holm", "rmsea", "result"], test_rows),
        ("sensitivity", ["model", "target", "scope", "kind", "lambda", "estimate", "lower", "upper"], curve_rows),
    ):
        with open(dest / "tables" / f"{name}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(head)
            w.writerows(rows)

    H(2, "Methods")
    P("Each graph is an m-graph (Mohan and Pearl 2021): R_X = 1 when the result for X is missing, X* is the recorded result. "
      "For each graph and target the analysis applies the paper's methods in turn: the conditional independences the graph implies "
      "(listed by dagitty, Textor et al. 2016) put in a form recorded data can test (Theorems 4–5); the missingness mechanism and "
      "what MCAR and v-MAR would imply (Theorem 6, Corollary 3); complete and available cases (Corollary 2); the sequential "
      "factorisation (Theorem 1); the R-factorisation (Section 3.2, Theorem 2), estimated in its inverse-probability form; "
      "recovery by intervention on the indicators (Section 3.3); and Theorem 3. Every route that recovers the target is estimated "
      "from the same bootstrap replicates, so routes can be compared; plug-in versions use frequencies and logistic versions "
      "main-effects models for each factor. Tests use the stratified chi-square statistic of dagitty::ciTest with permutation "
      "p-values and Holm's correction. Sites share only counts of combinations of categorical values; estimates across sites "
      "are site-size-weighted averages of site estimates. The untestable assumption that missing downstream results resemble "
      "recorded ones given the covariates is examined with an exponential-tilt sensitivity analysis.")
    P("Data can contradict a graph but not confirm it: independences of the form X ⫫ R_X are never testable (Theorem 4), "
      "and recovery rests on them.")

    H(2, "Provenance")
    import amr_identifiability

    prov = [("amr_identifiability", amr_identifiability.__version__), ("Python (combine)", platform.python_version()),
            ("Plan", results["plan_digest"]), ("Settings", results["study_digest"]), ("Combine time", f"{results.get('seconds', 0)} s")]
    for name, m in sites.items():
        prov.append((f"{name} bundle", f"made {m['created']}; table sha256 {m['table_sha256'][:16]}…; "
                                       + ", ".join(f"{k} {v}" for k, v in m["software"].items())))
    table(["Item", "Value"], prov, "provenance")
    (dest / "results.json").write_text(json.dumps(results, indent=1, default=str))
    (dest / "report.md").write_text("\n".join(md))
    from amr_identifiability.figures import PLOT_CONFIG, plotly_js

    (dest / "index.html").write_text(_page(study.name, "\n".join(body), plotly_js(), json.dumps(PLOT_CONFIG)))
    return dest / "index.html"


def _page(title: str, body: str, plotly: str, config: str) -> str:
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ color-scheme: light; --ink:#0b0b0b; --muted:#52514e; --line:#e3e2dd; --bg:#fcfcfb; --soft:#f3f2ef; --accent:#2a78d6; }}
@media (prefers-color-scheme: dark) {{ :root {{ color-scheme: dark; --ink:#f0efec; --muted:#c3c2b7; --line:#34342f; --bg:#1a1a19; --soft:#232321; --accent:#3987e5; }} }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }}
main {{ max-width: 1040px; margin: 0 auto; padding: 32px 16px 64px; }}
h1 {{ font-size: 28px; margin: 0 0 8px; text-wrap: balance; }} h2 {{ margin-top: 44px; border-bottom: 1px solid var(--line); padding-bottom: 6px; }}
h3 {{ margin-top: 30px; }} h4 {{ margin: 24px 0 6px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; font-size: 12px; }}
p {{ max-width: 75ch; }} pre {{ background: var(--soft); padding: 12px; overflow-x: auto; font-size: 12px; border-radius: 6px; }}
a {{ color: var(--accent); }}
.table {{ overflow-x: auto; }} table {{ border-collapse: collapse; font-size: 13px; margin: 8px 0 16px; font-variant-numeric: tabular-nums; }}
th, td {{ text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }}
th {{ background: var(--soft); font-weight: 600; }}
figure.chart {{ margin: 24px 0; }} figure.chart .plot {{ width: 100%; }}
figcaption {{ color: var(--muted); font-size: 13px; max-width: 80ch; margin-top: 4px; }} figcaption .links {{ white-space: nowrap; }}
details {{ margin: 8px 0; }} summary {{ cursor: pointer; color: var(--accent); }}
@media print {{ figure.chart {{ break-inside: avoid; }} }}
</style></head><body><main>
{body}
</main>
<script>{plotly}</script>
<script>
(function () {{
  var config = {config};
  var dark = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : {{ matches: false }};
  function draw() {{
    document.querySelectorAll("figure.chart").forEach(function (f) {{
      var spec = JSON.parse(f.querySelector(dark.matches ? ".fig-dark" : ".fig-light").textContent);
      var el = f.querySelector(".plot");
      el.style.height = (spec.layout.height || 420) + "px";   // the container takes the figure's height
      Plotly.react(el, spec.data, spec.layout, config);
    }});
  }}
  draw();
  if (dark.addEventListener) dark.addEventListener("change", draw);
}})();
</script>
</body></html>
"""
