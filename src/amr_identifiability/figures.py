"""Plotly figures for the pipeline report (and the same designs in the explorer, ui/charts.js).

    forest(rows, title)                      every method's estimate with its interval, per site
    sensitivity(curves, title, ...)          prevalence against the self-masking tilt lambda
    test_strip(scopes, title)                every tested claim's departure (RMSEA), rejections marked

Each builder takes `mode` ("light" or "dark") and returns a plotly Figure styled from
viz/assets/plotly_theme.json, the theme the explorer uses too. Design rules: categorical
colours in fixed order (sites take slots 1, 2, 3 ...; the across-sites estimate is drawn in ink
as a diamond), a marker shape per series as well as a colour, 2px lines, 9px markers with a ring
in the surface colour, solid hairline grids, a legend whenever there are two or more series,
hover on every mark, and text in text colours only. `export` writes SVG, PDF and PNG (light
theme) for publication; every figure also has its numbers in the report's CSV tables.
"""

from __future__ import annotations

import json
import math
from importlib import resources
from pathlib import Path
from typing import Sequence

THEME = json.loads((resources.files("amr_identifiability.viz") / "assets" / "plotly_theme.json").read_text())

METHOD_ORDER = ("complete_cases", "sequential_plugin", "sequential_logistic", "rfactorisation",
                "rfactorisation_logistic", "intervention")
SHORT = {
    "complete_cases": "Complete cases",
    "sequential_plugin": "Sequential factorisation, plug-in",
    "sequential_logistic": "Sequential factorisation, logistic",
    "rfactorisation": "R-factorisation, weighting",
    "rfactorisation_logistic": "R-factorisation, logistic",
    "intervention": "Intervention (Section 3.3)",
}
COMBINED = "All sites"


def organism_name(raw: str) -> str:
    """'ESCHERICHIA COLI' -> 'Escherichia coli' (genus capitalised, species lower case)."""
    words = raw.strip().split()
    return " ".join([words[0].capitalize()] + [w.lower() for w in words[1:]]) if words else raw


def colors(mode: str = "light") -> dict:
    return THEME[mode]


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def percent_format(lo: float, hi: float) -> str:
    """A d3 percent format with enough decimals for the axis range (prevalences can be ~0.01%)."""
    span = max(hi - lo, 1e-12) * 100
    decimals = max(0, min(6, int(math.ceil(-math.log10(span / 5))) if span < 5 else 0))
    return f".{decimals}%"


def series_style(scopes: Sequence[str], mode: str) -> dict:
    """Colour and marker shape for each scope: sites in order, the across-sites estimate in ink."""
    c = colors(mode)
    out, k = {}, 0
    for s in scopes:
        if s == COMBINED:
            out[s] = {"color": c["ink"], "symbol": "diamond", "size": 11}
        else:
            symbol = THEME["symbols"][k % len(THEME["symbols"])]
            out[s] = {"color": c["series"][k % len(c["series"])], "symbol": symbol, "size": 11 if "triangle" in symbol else 9}
            k += 1
    return out


def axis_title(text: str, mode: str) -> dict:
    return dict(text=text, font=dict(color=colors(mode)["text2"], size=12), standoff=10)


def base_layout(title: str, subtitle: str, mode: str, height: int, extra_top: int = 0) -> dict:
    """Title and subtitle at the top of the container, the legend in its own band under them, then
    `extra_top` pixels (for panel titles) above the plot."""
    c = colors(mode)
    axis = dict(showgrid=True, gridcolor=c["grid"], gridwidth=1, zeroline=False, showline=True, linecolor=c["axis"],
                linewidth=1, ticks="outside", tickcolor=c["axis"], ticklen=4, tickfont=dict(color=c["text2"], size=12),
                title=dict(font=dict(color=c["text2"], size=12)), automargin=True)
    return dict(
        template="none",
        height=height,
        paper_bgcolor=c["surface"], plot_bgcolor=c["surface"],
        font=dict(family=THEME["font"], color=c["text"], size=13),
        title=dict(text=f"<b>{title}</b>" + (f"<br><span style='font-size:12px;color:{c['text2']}'>{subtitle}</span>" if subtitle else ""),
                   x=0, xref="container", xanchor="left", y=1, yref="container", yanchor="top", pad=dict(t=16, l=12),
                   font=dict(size=15, color=c["text"])),
        margin=dict(l=12, r=24, t=104 + extra_top, b=56),
        hoverlabel=dict(bgcolor=c["surface"], bordercolor=c["axis"], font=dict(family=THEME["font"], color=c["text"], size=12)),
        legend=dict(orientation="h", x=0, xref="container", xanchor="left", y=1 - 64 / height, yref="container", yanchor="top",
                    font=dict(color=c["text"], size=12), bgcolor="rgba(0,0,0,0)", itemclick="toggleothers"),
        xaxis=dict(axis), yaxis=dict(axis),
    )


# ---------------------------------------------------------------------- forest


def forest(rows: list[dict], title: str, subtitle: str = "", mode: str = "light"):
    """rows: {scope, method, value, interval, note}. One row per method, one marker per scope."""
    import plotly.graph_objects as go

    c = colors(mode)
    methods = [m for m in METHOD_ORDER if any(r["method"] == m for r in rows)]
    scopes = list(dict.fromkeys(r["scope"] for r in rows))
    scopes = [s for s in scopes if s != COMBINED] + ([COMBINED] if COMBINED in scopes else [])
    style = series_style(scopes, mode)
    n = len(scopes)
    step = 0.62 / max(n, 1)
    offset = {s: ((n - 1) / 2 - i) * step for i, s in enumerate(scopes)}   # first site on top, across sites at the bottom
    ypos = {m: len(methods) - 1 - i for i, m in enumerate(methods)}      # first method at the top
    fig = go.Figure()
    values = [v for r in rows for v in ([r["value"]] + list(r.get("interval") or [])) if v is not None]
    lo, hi = (min(values + [0.0]), max(values)) if values else (0.0, 1.0)
    for s in scopes:
        pts = [r for r in rows if r["scope"] == s and r["value"] is not None]
        if not pts:
            continue
        lower = [r["value"] - r["interval"][0] if r.get("interval") else 0 for r in pts]
        upper = [r["interval"][1] - r["value"] if r.get("interval") else 0 for r in pts]
        st = style[s]
        fig.add_trace(go.Scatter(
            x=[r["value"] for r in pts], y=[ypos[r["method"]] + offset[s] for r in pts], mode="markers", name=s, cliponaxis=False,
            marker=dict(color=st["color"], symbol=st["symbol"], size=st["size"], line=dict(color=c["surface"], width=2)),
            error_x=dict(type="data", symmetric=False, array=upper, arrayminus=lower, color=st["color"], thickness=2, width=0),
            customdata=[[SHORT.get(r["method"], r["method"]), s,
                         "–" if not r.get("interval") else f"{r['interval'][0]:.4%} to {r['interval'][1]:.4%}"] for r in pts],
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Estimate %{x:.4%}<br>95% interval %{customdata[2]}<extra></extra>",
        ))
    for m in methods:
        missing = [s for s in scopes if any(r["method"] == m and r["scope"] == s and r["value"] is None for r in rows)]
        if missing:
            text = "not defined (a cell it divides by is empty)" if n == 1 else f"not defined in {', '.join(missing)}"
            fig.add_annotation(x=1, xref="paper", xanchor="right", y=ypos[m], yanchor="middle", showarrow=False,
                               text=text, font=dict(color=c["muted"], size=11))
    layout = base_layout(title, subtitle, mode, height=max(260, 120 + len(methods) * (24 + 14 * n)))
    pad = (hi - lo) * 0.06 or 0.01
    layout["xaxis"].update(title=axis_title("Prevalence of resistance (95% bootstrap interval)", mode), tickformat=percent_format(lo, hi),
                           range=[lo - pad, hi + pad], hoverformat=".4%")
    layout["yaxis"].update(tickvals=[ypos[m] for m in methods], ticktext=[SHORT[m] for m in methods], showgrid=False,
                           range=[-0.6, len(methods) - 0.4], ticks="", showline=False, tickfont=dict(color=c["text"], size=12))
    layout["showlegend"] = n > 1
    if n == 1:
        layout["margin"]["t"] = 80
    fig.update_layout(**layout)
    return fig


# ---------------------------------------------------------------------- sensitivity


def sensitivity(curves: dict, title: str, subtitle: str = "", mode: str = "light", kind: str = "logistic",
                prior: dict | None = None, complete_case: dict | None = None, tipping: dict | None = None):
    """curves: {scope: {lambdas, kinds: {kind: {value, interval}}}}. One line and band per scope."""
    import plotly.graph_objects as go

    c = colors(mode)
    curves = {s: v for s, v in curves.items() if v and kind in v["kinds"]}
    scopes = [s for s in curves if s != COMBINED] + ([COMBINED] if COMBINED in curves else [])
    style = series_style(scopes, mode)
    fig = go.Figure()
    values = []
    for s in scopes:
        cur = curves[s]
        lam = cur["lambdas"]
        k = cur["kinds"][kind]
        st = style[s]
        ints = k.get("interval") or []
        if ints and all(ints):
            lo_b, hi_b = [iv[0] for iv in ints], [iv[1] for iv in ints]
            values += lo_b + hi_b
            fig.add_trace(go.Scatter(x=lam, y=hi_b, mode="lines", line=dict(width=0, shape="spline"), hoverinfo="skip", showlegend=False, legendgroup=s))
            fig.add_trace(go.Scatter(x=lam, y=lo_b, mode="lines", line=dict(width=0, shape="spline"), fill="tonexty", fillcolor=_rgba(st["color"], 0.10),
                                     hoverinfo="skip", showlegend=False, legendgroup=s))
        ys = [v for v in k["value"]]
        values += [v for v in ys if v is not None]
        fig.add_trace(go.Scatter(x=lam, y=ys, mode="lines", name=s, legendgroup=s, line=dict(color=st["color"], width=2, shape="spline"),
                                 hovertemplate=f"{s}: %{{y:.4%}}<extra></extra>"))
    if not values:
        return fig
    lo, hi = min(values + [0.0]), max(values)
    lam = curves[scopes[0]]["lambdas"]
    if prior and "normal" in prior:
        m, sd = prior["normal"]
        fig.add_vrect(x0=max(lam[0], m - sd), x1=min(lam[-1], m + sd), fillcolor=_rgba(c["neutral"], 0.08), line_width=0, layer="below")
        fig.add_annotation(x=m, y=1.0, yref="paper", yanchor="bottom", showarrow=False, text="prior ±1 SD", font=dict(color=c["muted"], size=11))
    fig.add_vline(x=0, line=dict(color=c["axis"], width=1))
    fig.add_annotation(x=0, y=1, yref="paper", yanchor="top", xanchor="left", xshift=4, yshift=-2, showarrow=False,
                       text="λ = 0: the graph's formula", font=dict(color=c["muted"], size=11))
    if len(scopes) == 1 and complete_case and complete_case.get(scopes[0]) is not None:
        cc = complete_case[scopes[0]]
        fig.add_hline(y=cc, line=dict(color=c["neutral"], width=1))
        fig.add_annotation(x=lam[-1], y=cc, xanchor="right", yanchor="bottom", showarrow=False, text="complete cases",
                           font=dict(color=c["muted"], size=11))
        lo, hi = min(lo, cc), max(hi, cc)
    if len(scopes) > 1 and any((tipping or {}).get(s) is not None for s in scopes):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="reaches the complete-case value",
                                 marker=dict(color=c["text2"], size=9, symbol="circle", line=dict(color=c["surface"], width=2))))
    for s in scopes:
        t = (tipping or {}).get(s)
        if t is None:
            continue
        cur = curves[s]
        j = cur["lambdas"].index(t) if t in cur["lambdas"] else None
        if j is not None and cur["kinds"][kind]["value"][j] is not None:
            fig.add_trace(go.Scatter(x=[t], y=[cur["kinds"][kind]["value"][j]], mode="markers", showlegend=False,
                                     marker=dict(color=style[s]["color"], size=10, symbol="circle", line=dict(color=c["surface"], width=2)),
                                     hovertemplate=f"{s}: reaches the complete-case value at λ = {t:g}<extra></extra>"))
            if len(scopes) == 1:
                fig.add_annotation(x=t, y=cur["kinds"][kind]["value"][j], xanchor="left", yanchor="top", xshift=8, yshift=-6, showarrow=False,
                                   text=f"reaches the complete-case value at λ = {t:g}", font=dict(color=c["text2"], size=11))
    if len(scopes) > 1:       # direct labels at the line ends (beside the legend), spaced so they never overlap
        ends = sorted(((curves[s]["kinds"][kind]["value"][-1], s) for s in scopes if curves[s]["kinds"][kind]["value"][-1] is not None))
        gap = (hi - lo) * 0.065
        placed = []
        for v, s in ends:
            y = max(v, placed[-1] + gap) if placed else v
            placed.append(y)
            fig.add_annotation(x=lam[-1], y=y, xanchor="left", xshift=6, showarrow=False, text=s, font=dict(color=c["text2"], size=11))
    layout = base_layout(title, subtitle, mode, height=420)
    pad = (hi - lo) * 0.06 or 0.01
    layout["xaxis"].update(title=axis_title("λ: log odds ratio of resistance, unreported vs reported results", mode), zeroline=False)
    layout["yaxis"].update(title=axis_title("Prevalence of resistance", mode), tickformat=percent_format(lo, hi), range=[max(0, lo - pad), hi + pad])
    layout["hovermode"] = "x unified"
    layout["showlegend"] = len(scopes) > 1
    if len(scopes) == 1:
        layout["margin"]["t"] = 80
    layout["margin"]["r"] = 100 if len(scopes) > 1 else 24
    fig.update_layout(**layout)
    return fig


# ---------------------------------------------------------------------- tests


FAMILY_LABEL = {"conditional": "Graph claims", "mcar": "MCAR's claims", "vmar": "v-MAR's claims",
                "sequential": "Sequential assumptions", "rfactorisation": "R-factorisation assumptions"}


def _jitter(i: int) -> float:
    """Deterministic, evenly spread vertical offsets; the first point of a row sits on the row."""
    return (((i * 0.6180339887) + 0.5) % 1 - 0.5) * 0.5


def test_strip(scopes: dict, families: dict, title: str, subtitle: str = "", mode: str = "light"):
    """scopes: {scope: {family: [result | None]}}; families: {family: [item]}. One panel per scope;
    each dot a tested claim at its RMSEA, rejections (Holm) as red diamonds."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    c = colors(mode)
    names = [s for s in scopes if s != COMBINED] + ([COMBINED] if COMBINED in scopes else [])
    fams = [f for f in FAMILY_LABEL if any(any(r and r.get("pHolm") is not None for r in scopes[s].get(f, [])) for s in names)]
    fig = make_subplots(rows=1, cols=len(names), shared_yaxes=True, subplot_titles=names, horizontal_spacing=0.04)
    shown = set()
    xmax = 0.0
    for col, s in enumerate(names, start=1):
        for status in ("not rejected", "rejected"):
            xs, ys, cd = [], [], []
            for fi, f in enumerate(fams):
                for i, (it, r) in enumerate(zip(families.get(f, []), scopes[s].get(f, []))):
                    if not r or r.get("pHolm") is None or bool(r.get("rejected")) != (status == "rejected"):
                        continue
                    xs.append(r["rmsea"])
                    ys.append(len(fams) - 1 - fi + _jitter(i))
                    cd.append([it.get("recorded") or it.get("statement"), FAMILY_LABEL[f], int(r["n"]), _p(r.get("p")), _p(r.get("pPerm")), _p(r.get("pHolm"))])
            if not xs:
                continue
            xmax = max(xmax, max(xs))
            rej = status == "rejected"
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="markers", cliponaxis=False, name="Rejected (Holm)" if rej else "Not rejected", legendgroup=status, showlegend=status not in shown,
                marker=dict(color=c["critical"] if rej else c["neutral"], symbol="diamond" if rej else "circle", size=9 if rej else 8,
                            opacity=1 if rej else 0.75, line=dict(color=c["surface"], width=1.5)),
                customdata=cd,
                hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} · n %{customdata[2]:,}<br>p %{customdata[3]} · permutation p %{customdata[4]} · Holm %{customdata[5]}<br>RMSEA %{x:.3f}<extra></extra>",
            ), row=1, col=col)
            shown.add(status)
    layout = base_layout(title, subtitle, mode, height=max(320, 180 + 70 * len(fams)), extra_top=26)
    fig.update_layout(**{k: v for k, v in layout.items() if k not in ("xaxis", "yaxis")})
    for col in range(1, len(names) + 1):
        fig.update_xaxes(layout["xaxis"], row=1, col=col, range=[-0.02 * (xmax or 0.1), xmax * 1.08 + 0.005], title=axis_title("RMSEA" if col > 1 else "RMSEA (0 = no departure)", mode))
        fig.update_yaxes(layout["yaxis"], row=1, col=col, showgrid=False, ticks="", showline=False,
                         tickvals=list(range(len(fams))), ticktext=[FAMILY_LABEL[f] for f in reversed(fams)], range=[-0.6, len(fams) - 0.4])
    for a in fig.layout.annotations:
        a.font = dict(color=c["text2"], size=12)
    return fig


def _p(p):
    return "–" if p is None else (f"{p:.1e}" if p < 0.001 else f"{p:.3f}")


# ---------------------------------------------------------------------- output


PLOT_CONFIG = {"displaylogo": False, "responsive": True,
               "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"],
               "toImageButtonOptions": {"format": "svg", "scale": 1}}


def figure_json(fig) -> str:
    import plotly.io as pio

    return pio.to_json(fig, validate=True, pretty=False)


def export(fig, base: Path, formats: Sequence[str] = ("svg", "pdf", "png"), width: int = 960) -> list[Path]:
    """Static files for publication (light theme). Returns the files written; formats Kaleido cannot
    produce (no Chrome on the machine) are skipped, and the interactive report still has the figure."""
    written = []
    height = int(fig.layout.height or 420)
    for ext in formats:
        path = base.with_suffix("." + ext)
        try:
            fig.write_image(str(path), width=width, height=height, scale=3 if ext == "png" else 1)
            written.append(path)
        except Exception as exc:  # Kaleido or Chrome missing: keep the report going
            print(f"figure export skipped ({ext}): {exc}")
            break
    return written


def plotly_js() -> str:
    """plotly.min.js from the installed plotly package, for offline pages."""
    import plotly

    return (Path(plotly.__file__).parent / "package_data" / "plotly.min.js").read_text(encoding="utf-8")
