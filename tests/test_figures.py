"""Plotly figures: the report's (amr_identifiability.figures) and the explorer's (core/chartspec.js)."""

import json

import pytest

from amr_identifiability.viz import run_node

go = pytest.importorskip("plotly.graph_objects")
from amr_identifiability import figures as figs  # noqa: E402

ROWS = [
    {"scope": s, "method": m, "value": v, "interval": None if v is None else [v * 0.8, v * 1.2]}
    for s, base in (("Stanford", 0.12), ("ECU", 0.15), ("All sites", 0.13))
    for m, v in (("complete_cases", base + 0.01), ("sequential_plugin", None if s == "ECU" else base),
                 ("sequential_logistic", base), ("rfactorisation", base - 0.01))
]
CURVES = {"Stanford": {"lambdas": [-1, 0, 1], "kinds": {"logistic": {"value": [0.1, 0.12, 0.15], "interval": [[0.08, 0.12], [0.1, 0.14], [0.12, 0.18]]}}}}
FAMILIES = {"conditional": [{"statement": "A _||_ B", "recorded": "A _||_ B"}, {"statement": "A _||_ C", "recorded": "A _||_ C"}]}
RESULTS = {"conditional": [{"n": 100, "p": 0.001, "pPerm": 0.002, "pHolm": 0.004, "rmsea": 0.08, "rejected": True},
                           {"n": 100, "p": 0.5, "pPerm": 0.5, "pHolm": 0.5, "rmsea": 0.01, "rejected": False}]}


def js(items, theme=figs.THEME):
    return json.loads(run_node({"action": "chartspec", "theme": theme, "items": items}))


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_forest_follows_the_design_rules(mode):
    fig = figs.forest(ROWS, "title", "subtitle", mode=mode)
    c = figs.colors(mode)
    names = [t.name for t in fig.data]
    assert names == ["Stanford", "ECU", "All sites"]                       # sites in order, combined last
    assert fig.data[0].marker.color == c["series"][0] and fig.data[1].marker.color == c["series"][1]
    assert fig.data[2].marker.color == c["ink"] and fig.data[2].marker.symbol == "diamond"
    assert len({t.marker.symbol for t in fig.data}) == 3                     # a shape per series, not colour alone
    assert all(t.marker.line.color == c["surface"] for t in fig.data)        # surface ring
    assert all(t.error_x.thickness == 2 for t in fig.data)
    assert fig.layout.showlegend and fig.layout.paper_bgcolor == c["surface"]
    assert "not defined in ECU" in [a.text for a in fig.layout.annotations]
    assert "yaxis2" not in fig.layout.to_plotly_json()                       # one axis
    assert all(t.hovertemplate for t in fig.data)


def test_single_series_has_no_legend_and_tiny_prevalences_get_decimals():
    rows = [{"scope": "Stanford", "method": "complete_cases", "value": 0.00012, "interval": [0.00002, 0.00024]}]
    fig = figs.forest(rows, "t", mode="light")
    assert not fig.layout.showlegend
    assert fig.layout.xaxis.tickformat == ".3%"
    assert figs.percent_format(0, 0.4) == ".0%"


def test_sensitivity_and_test_strip():
    s = figs.sensitivity(CURVES, "t", "s", complete_case={"Stanford": 0.11}, tipping={"Stanford": 0}, prior={"normal": [0, 0.5]})
    assert [t.name for t in s.data if t.showlegend is not False][-1] == "Stanford"
    assert s.layout.hovermode == "x unified" and s.layout.yaxis.tickformat.endswith("%")
    strip = figs.test_strip({"Stanford": RESULTS}, FAMILIES, "t")
    by = {t.name: t for t in strip.data}
    assert by["Rejected (Holm)"].marker.color == figs.colors("light")["critical"] and by["Rejected (Holm)"].marker.symbol == "diamond"
    assert list(by["Not rejected"].x) == [0.01]


def test_page_specs_match_the_report_design():
    (forest, sens, strip, fmt) = js([
        {"kind": "forest", "mode": "light", "rows": ROWS},
        {"kind": "sensitivity", "mode": "dark", "curves": CURVES, "completeCase": {"Stanford": 0.11}},
        {"kind": "testStrip", "mode": "light", "families": FAMILIES, "results": RESULTS},
        {"kind": "percentFormat", "ranges": [[0, 0.00024], [0, 0.4], [0.1, 0.2], [0, 0.02]]},
    ])
    py = figs.forest(ROWS, "t", mode="light")
    assert [d["name"] for d in forest["data"]] == [t.name for t in py.data]
    assert [d["marker"]["color"] for d in forest["data"]] == [t.marker.color for t in py.data]
    assert [d["marker"]["symbol"] for d in forest["data"]] == [t.marker.symbol for t in py.data]
    assert forest["layout"]["yaxis"]["tickvals"] == list(py.layout.yaxis.tickvals)
    assert sens["layout"]["paper_bgcolor"] == figs.colors("dark")["surface"]
    assert {d["name"] for d in strip["data"]} == {"Rejected (Holm)", "Not rejected"}
    assert fmt == [figs.percent_format(lo, hi) for lo, hi in ((0, 0.00024), (0, 0.4), (0.1, 0.2), (0, 0.02))]
    for spec in (forest, sens, strip):          # every spec is a valid Plotly figure
        go.Figure(spec)


def test_explorer_embeds_plotly_inert_with_the_theme():
    from amr_identifiability.viz.page import build_page

    page = build_page({"models": {}, "order": []})
    tag = '<script type="text/plain" id="mg-plotly">'
    at = page.rfind(tag)
    assert page[at + len(tag):at + len(tag) + 40].lstrip().startswith("/**") and "plotly.js v" in page[at:at + 200]
    assert page.count('<script type="application/json" id="mg-chart-theme">') == 1
    assert at > page.rfind('<script id="mg-core">')                        # after the app, inert until used
