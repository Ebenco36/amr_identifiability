/* MG.chartspec: Plotly figure specs ({data, layout}) for the Data tab, the same designs as the
 * report's (amr_identifiability.figures) and the same theme (plotly_theme.json).
 *
 *   forest(theme, mode, rows, title, subtitle)              every method's estimate per scope
 *   testStrip(theme, mode, scope, families, results, title)  every tested claim's RMSEA
 *   sensitivity(theme, mode, curves, title, subtitle, opts)  prevalence against the tilt lambda
 *
 * Pure functions: no DOM, no Plotly; MG.ui.charts draws them. Rules as in figures.py: fixed
 * categorical order (the combined estimate in ink, as a diamond), a shape per series as well as
 * a colour, 2px lines, 9px markers with a surface ring, solid hairline grids, a legend for two or
 * more series, hover on every mark, text in text colours only.
 */
(function (MG) {
  "use strict";

  const METHOD_ORDER = ["complete_cases", "sequential_plugin", "sequential_logistic", "rfactorisation", "rfactorisation_logistic", "intervention"];
  const SHORT = {
    complete_cases: "Complete cases",
    sequential_plugin: "Sequential, plug-in",
    sequential_logistic: "Sequential, logistic",
    rfactorisation: "R-factorisation, weighting",
    rfactorisation_logistic: "R-factorisation, logistic",
    intervention: "Intervention (§3.3)",
  };
  const COMBINED = new Set(["All sites", "All rows"]);
  const FAMILY = { conditional: "Graph claims", mcar: "MCAR's claims", vmar: "v-MAR's claims", sequential: "Sequential assumptions", rfactorisation: "R-factorisation assumptions" };

  const rgba = (hex, a) => {
    const h = hex.replace("#", "");
    return `rgba(${parseInt(h.slice(0, 2), 16)},${parseInt(h.slice(2, 4), 16)},${parseInt(h.slice(4, 6), 16)},${a})`;
  };

  /** A d3 percent format with enough decimals for the range (prevalences can be ~0.01%). */
  function percentFormat(lo, hi) {
    const span = Math.max(hi - lo, 1e-12) * 100;
    const decimals = span < 5 ? Math.max(0, Math.min(6, Math.ceil(-Math.log10(span / 5)))) : 0;
    return `.${decimals}%`;
  }

  function seriesStyle(theme, mode, scopes) {
    const c = theme[mode], out = {};
    let k = 0;
    for (const s of scopes) {
      if (COMBINED.has(s)) out[s] = { color: c.ink, symbol: "diamond", size: 11 };
      else {
        const symbol = theme.symbols[k % theme.symbols.length];
        out[s] = { color: c.series[k % c.series.length], symbol, size: symbol.includes("triangle") ? 11 : 9 };
        k++;
      }
    }
    return out;
  }

  const ordered = (scopes) => [...scopes.filter((s) => !COMBINED.has(s)), ...scopes.filter((s) => COMBINED.has(s))];

  function axisTitle(theme, mode, text) {
    return { text, font: { color: theme[mode].text2, size: 11 }, standoff: 8 };
  }

  function baseLayout(theme, mode, title, subtitle, height, { legend = true, extraTop = 0 } = {}) {
    const c = theme[mode];
    const axis = {
      showgrid: true, gridcolor: c.grid, gridwidth: 1, zeroline: false, showline: true, linecolor: c.axis, linewidth: 1,
      ticks: "outside", tickcolor: c.axis, ticklen: 4, tickfont: { color: c.text2, size: 11 }, automargin: true,
    };
    return {
      height, autosize: true,
      paper_bgcolor: c.surface, plot_bgcolor: c.surface,
      font: { family: theme.font, color: c.text, size: 12 },
      title: {
        text: `<b>${title}</b>` + (subtitle ? `<br><span style="font-size:11px;color:${c.text2}">${subtitle}</span>` : ""),
        x: 0, xref: "container", xanchor: "left", y: 1, yref: "container", yanchor: "top", pad: { t: 10, l: 4 }, font: { size: 13, color: c.text },
      },
      margin: { l: 4, r: 12, t: (legend ? 86 : 60) + extraTop, b: 44 },
      hoverlabel: { bgcolor: c.surface, bordercolor: c.axis, font: { family: theme.font, color: c.text, size: 12 } },
      legend: { orientation: "h", x: 0, xref: "container", xanchor: "left", y: 1 - 52 / height, yref: "container", yanchor: "top",
        font: { color: c.text, size: 11 }, bgcolor: "rgba(0,0,0,0)", itemclick: "toggleothers" },
      showlegend: legend,
      xaxis: { ...axis }, yaxis: { ...axis },
    };
  }

  function forest(theme, mode, rows, title, subtitle = "") {
    const c = theme[mode];
    const methods = METHOD_ORDER.filter((m) => rows.some((r) => r.method === m));
    const scopes = ordered([...new Set(rows.map((r) => r.scope))]);
    const style = seriesStyle(theme, mode, scopes);
    const n = scopes.length, step = 0.62 / Math.max(n, 1);
    const offset = Object.fromEntries(scopes.map((s, i) => [s, ((n - 1) / 2 - i) * step]));
    const ypos = Object.fromEntries(methods.map((m, i) => [m, methods.length - 1 - i]));
    const vals = rows.flatMap((r) => [r.value, ...(r.interval || [])]).filter((v) => v !== null && v !== undefined);
    const lo = vals.length ? Math.min(0, ...vals) : 0, hi = vals.length ? Math.max(...vals) : 1;
    const fmtCI = (r) => (r.interval ? `${(100 * r.interval[0]).toFixed(4)}% to ${(100 * r.interval[1]).toFixed(4)}%` : "–");
    const data = [];
    for (const s of scopes) {
      const pts = rows.filter((r) => r.scope === s && r.value !== null && r.value !== undefined);
      if (!pts.length) continue;
      const st = style[s];
      data.push({
        type: "scatter", mode: "markers", name: s, cliponaxis: false,
        x: pts.map((r) => r.value), y: pts.map((r) => ypos[r.method] + offset[s]),
        marker: { color: st.color, symbol: st.symbol, size: st.size, line: { color: c.surface, width: 2 } },
        error_x: { type: "data", symmetric: false, array: pts.map((r) => (r.interval ? r.interval[1] - r.value : 0)),
          arrayminus: pts.map((r) => (r.interval ? r.value - r.interval[0] : 0)), color: st.color, thickness: 2, width: 0 },
        customdata: pts.map((r) => [SHORT[r.method] || r.method, s, fmtCI(r)]),
        hovertemplate: "<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Estimate %{x:.4%}<br>95% interval %{customdata[2]}<extra></extra>",
      });
    }
    const layout = baseLayout(theme, mode, title, subtitle, Math.max(230, 100 + methods.length * (22 + 12 * n)), { legend: n > 1 });
    const pad = (hi - lo) * 0.06 || 0.01;
    Object.assign(layout.xaxis, { title: axisTitle(theme, mode, "Prevalence (95% bootstrap interval)"), tickformat: percentFormat(lo, hi), range: [lo - pad, hi + pad], hoverformat: ".4%" });
    Object.assign(layout.yaxis, { tickvals: methods.map((m) => ypos[m]), ticktext: methods.map((m) => SHORT[m]), showgrid: false, ticks: "", showline: false,
      range: [-0.6, methods.length - 0.4], tickfont: { color: c.text, size: 11 } });
    layout.annotations = methods.flatMap((m) => {
      const missing = scopes.filter((s) => rows.some((r) => r.method === m && r.scope === s && (r.value === null || r.value === undefined)));
      return missing.length ? [{ x: 1, xref: "paper", xanchor: "right", y: ypos[m], yanchor: "middle", showarrow: false,
        text: n === 1 ? "not defined (an empty cell)" : `not defined in ${missing.join(", ")}`, font: { color: c.muted, size: 10 } }] : [];
    });
    return { data, layout };
  }

  const jitter = (i) => ((((i * 0.6180339887) + 0.5) % 1) - 0.5) * 0.5;
  const fmtP = (p) => (p === null || p === undefined ? "–" : p < 0.001 ? p.toExponential(1) : p.toFixed(3));

  function testStrip(theme, mode, families, results, title, subtitle = "") {
    const c = theme[mode];
    const fams = Object.keys(FAMILY).filter((f) => (results[f] || []).some((r) => r && r.pHolm !== undefined && r.pHolm !== null));
    const data = [];
    let xmax = 0;
    for (const status of ["not rejected", "rejected"]) {
      const xs = [], ys = [], cd = [];
      fams.forEach((f, fi) => (families[f] || []).forEach((it, i) => {
        const r = (results[f] || [])[i];
        if (!r || r.pHolm === undefined || r.pHolm === null || !!r.rejected !== (status === "rejected")) return;
        xs.push(r.rmsea);
        ys.push(fams.length - 1 - fi + jitter(i));
        cd.push([it.recorded || it.statement, FAMILY[f], Math.round(r.n), fmtP(r.p), fmtP(r.pPerm), fmtP(r.pHolm)]);
      }));
      if (!xs.length) continue;
      xmax = Math.max(xmax, ...xs);
      const rej = status === "rejected";
      data.push({
        type: "scatter", mode: "markers", cliponaxis: false, name: rej ? "Rejected (Holm)" : "Not rejected", x: xs, y: ys, customdata: cd,
        marker: { color: rej ? c.critical : c.neutral, symbol: rej ? "diamond" : "circle", size: rej ? 9 : 8, opacity: rej ? 1 : 0.75, line: { color: c.surface, width: 1.5 } },
        hovertemplate: "<b>%{customdata[0]}</b><br>%{customdata[1]} · n %{customdata[2]:,}<br>p %{customdata[3]} · permutation p %{customdata[4]} · Holm %{customdata[5]}<br>RMSEA %{x:.3f}<extra></extra>",
      });
    }
    const layout = baseLayout(theme, mode, title, subtitle, Math.max(240, 130 + 56 * fams.length), { legend: data.length > 1 });
    Object.assign(layout.xaxis, { title: axisTitle(theme, mode, "RMSEA (0 = no departure)"), range: [-0.02 * (xmax || 0.1), xmax * 1.08 + 0.005] });
    Object.assign(layout.yaxis, { showgrid: false, ticks: "", showline: false, tickvals: fams.map((_, i) => i), ticktext: [...fams].reverse().map((f) => FAMILY[f]),
      range: [-0.6, fams.length - 0.4] });
    return { data, layout };
  }

  function sensitivity(theme, mode, curves, title, subtitle = "", { completeCase = {}, kind = "logistic" } = {}) {
    const c = theme[mode];
    const scopes = ordered(Object.keys(curves).filter((s) => curves[s] && curves[s].kinds && curves[s].kinds[kind]));
    const style = seriesStyle(theme, mode, scopes);
    const data = [], values = [];
    for (const s of scopes) {
      const cur = curves[s], k = cur.kinds[kind], st = style[s], lam = cur.lambdas;
      const ints = k.interval || [];
      if (ints.length && ints.every(Boolean)) {
        values.push(...ints.flat());
        data.push({ type: "scatter", mode: "lines", x: lam, y: ints.map((v) => v[1]), line: { width: 0, shape: "spline" }, hoverinfo: "skip", showlegend: false, legendgroup: s });
        data.push({ type: "scatter", mode: "lines", x: lam, y: ints.map((v) => v[0]), line: { width: 0, shape: "spline" }, fill: "tonexty", fillcolor: rgba(st.color, 0.1),
          hoverinfo: "skip", showlegend: false, legendgroup: s });
      }
      values.push(...k.value.filter((v) => v !== null));
      data.push({ type: "scatter", mode: "lines", name: s, legendgroup: s, x: lam, y: k.value, line: { color: st.color, width: 2, shape: "spline" },
        hovertemplate: `${s}: %{y:.4%}<extra></extra>` });
    }
    const layout = baseLayout(theme, mode, title, subtitle, 330, { legend: scopes.length > 1 });
    if (!values.length) return { data, layout };
    let lo = Math.min(0, ...values), hi = Math.max(...values);
    const lam = curves[scopes[0]].lambdas;
    layout.shapes = [{ type: "line", x0: 0, x1: 0, y0: 0, y1: 1, yref: "paper", line: { color: c.axis, width: 1 } }];
    layout.annotations = [{ x: 0, y: 1, yref: "paper", yanchor: "top", xanchor: "left", xshift: 4, showarrow: false, text: "λ = 0: the graph's formula", font: { color: c.muted, size: 10 } }];
    if (scopes.length === 1 && completeCase[scopes[0]] !== undefined && completeCase[scopes[0]] !== null) {
      const cc = completeCase[scopes[0]];
      layout.shapes.push({ type: "line", x0: 0, x1: 1, xref: "paper", y0: cc, y1: cc, line: { color: c.neutral, width: 1 } });
      layout.annotations.push({ x: lam[lam.length - 1], y: cc, xanchor: "right", yanchor: "bottom", showarrow: false, text: "complete cases", font: { color: c.muted, size: 10 } });
      lo = Math.min(lo, cc);
      hi = Math.max(hi, cc);
    }
    const pad = (hi - lo) * 0.06 || 0.01;
    Object.assign(layout.xaxis, { title: axisTitle(theme, mode, "λ: log odds ratio, unreported vs reported"), zeroline: false });
    Object.assign(layout.yaxis, { title: axisTitle(theme, mode, "Prevalence"), tickformat: percentFormat(lo, hi), range: [Math.max(0, lo - pad), hi + pad] });
    layout.hovermode = "x unified";
    return { data, layout };
  }

  MG.chartspec = { forest, testStrip, sensitivity, percentFormat, seriesStyle, METHOD_ORDER, SHORT, FAMILY, COMBINED };
})(globalThis.MG);
