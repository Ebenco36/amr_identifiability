"""Plotly figures and denominator-specific captions for the recovery missingness report."""

from dataclasses import dataclass
from html import escape
from textwrap import wrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from mgraph_explorer.viz.figures import base_layout, series_style


@dataclass
class Panel:
    table: str
    title: str
    caption: str
    figure: go.Figure


def site_label(site):
    return {"stanford":"Stanford","ecuh":"ECUH","utsw":"UTSW"}.get(site, site)


def pretty(value):
    return escape(str(value).replace("_", " "))


def label(value):
    return "<br>".join(escape(line) for line in wrap(str(value).replace("_"," "), width=48))


class MissingnessFigures:
    def __init__(self, data, tables, small_cell=11):
        self.data = data
        self.t = tables
        self.sites = list(tables["cohort"].hospital)
        self.small = small_cell

    def display(self, frame, numerator="missing"):
        out = frame.copy()
        n, k = out["denominator"], out[numerator]
        suppressed = ((n < self.small) | k.between(1,self.small-1) | (n-k).between(1,self.small-1)) & n.gt(0)
        out["rate"] = (k / n.where(n.gt(0))).mask(suppressed)
        out["annotation"] = ["Supp." if s else "—" if pd.isna(v) else
                             ("&lt;0.1%" if 0 < v < .001 else f"{v:.1%}") for v,s in zip(out.rate,suppressed)]
        out["detail"] = [f"{int(a):,} of {int(b):,}" if pd.notna(v) else
                         ("Small cell" if s else "No eligible episodes")
                         for a,b,v,s in zip(k,n,out.rate,suppressed)]
        return out

    def heatmap(self, table, title, caption, data, row, column="hospital", numerator="missing", order=None,
                column_order=None):
        frame = self.display(data, numerator)
        rows = list(order) if order is not None else list(frame[row].unique())
        cols = column_order or (self.sites if column == "hospital" else list(frame[column].unique()))
        def matrix(field, empty):
            return frame.pivot(index=row,columns=column,values=field).reindex(index=rows,columns=cols).fillna(empty).to_numpy()
        z = matrix("rate", np.nan)
        texts = matrix("annotation", "—")
        x = [site_label(c) if column=="hospital" else pretty(c) for c in cols]
        # Use exact row keys for identification and wrapped tick labels for display.
        fig = go.Figure(go.Heatmap(x=x,y=rows,z=z,zmin=0,zmax=1,
            colorscale=[[0,"#f1f7f6"],[.25,"#cee6e2"],[.5,"#96cdc8"],[.75,"#61aaa6"],[1,"#30908f"]],
            xgap=2,ygap=2,customdata=matrix("detail","No eligible episodes"),
            hovertemplate="%{y}<br>%{x}<br>%{customdata}<extra></extra>",
            colorbar=dict(title=dict(text="Share"),tickformat=".0%",thickness=12,len=.8)))
        # A text trace also labels cells whose heatmap value is masked.
        fig.add_trace(go.Scatter(x=list(x)*len(rows),y=[r for r in rows for _ in x],
                                 mode="text",text=texts.flatten(),textfont=dict(color="#132c33",size=12),
                                 showlegend=False,hoverinfo="skip"))
        fig.update_layout(base_layout(escape(title), "", "light", max(330,145+42*len(rows))))
        fig.update_layout(margin=dict(l=18,r=22,t=55,b=26))
        fig.update_xaxes(side="top",showgrid=False,ticks="")
        fig.update_yaxes(autorange="reversed",tickmode="array",tickvals=rows,ticktext=[label(r) for r in rows],
                         showgrid=False,ticks="")
        return Panel(table,title,caption,fig)

    def completeness(self):
        cohort = self.t["cohort"].rename(columns={"episodes":"denominator"})
        stages = [("jointly_eligible","Eligible for every drug"),
                  ("complete_drug_panel","All selected results available"),
                  ("complete_panel_and_covariates","Also complete on clinical covariates")]
        fig = go.Figure()
        styles = series_style(self.sites, "light")
        for site in self.sites:
            row = cohort[cohort.hospital == site]
            points = pd.concat([self.display(row, field).assign(stage=stage) for field,stage in stages])
            fig.add_bar(name=site_label(site), y=points.stage, x=points.rate, orientation="h",
                        marker_color=styles[site]["color"], customdata=points.detail,
                        hovertemplate="%{y}<br>%{x:.1%} · %{customdata}<extra>%{fullData.name}</extra>")
        title = "Cohort retained under successively stricter requirements"
        fig.update_layout(base_layout(title,"","light",425), barmode="group")
        fig.update_xaxes(range=[0,1],tickformat=".0%",title="Share of all hospital episodes")
        fig.update_yaxes(autorange="reversed")
        return Panel("cohort", title, "Each bar uses all episodes at that hospital as its denominator. "
                     "The final stage additionally requires complete context and clinical covariates. "
                     "Diagnosis-specific indicators are excluded from that requirement. Suppressed percentages have no bar.", fig)

    def trends(self):
        target = self.data.target
        f = self.t["annual"].query("antibiotic == @target").dropna(subset=["culture_year"]).copy()
        f["year"] = pd.to_numeric(f.culture_year, errors="raise").astype(int)
        fig = go.Figure()
        styles = series_style(self.sites, "light")
        years = sorted(f.year.unique())
        for site in self.sites:
            g = self.display(f[f.hospital==site]).set_index("year")
            if years:
                g = g.reindex(range(years[0], years[-1]+1))
            style = styles[site]
            fig.add_scatter(x=g.index.tolist(), y=g.rate.tolist(),name=site_label(site),mode="lines+markers",
                            connectgaps=False,line=dict(color=style["color"]),marker=dict(symbol=style["symbol"],size=7),
                            customdata=g.detail.fillna("").to_list(),hovertemplate="%{x} · %{y:.1%}<br>%{customdata}<extra>%{fullData.name}</extra>")
        title = f"Missing {target} results by calendar year"
        fig.update_layout(base_layout(escape(title),"","light",400))
        fig.update_yaxes(range=[-.02,1.02],tickformat=".0%",title="Eligible episodes missing a result")
        fig.update_xaxes(title="Culture year")
        return Panel("annual",title,"Each point uses eligible episodes in that hospital and year. Gaps mark suppressed or unavailable rates. Years use patient-jittered culture dates. The annual table includes every selected drug.",fig)

    def panels(self):
        t, target = self.t, self.data.target
        panels = [self.completeness(), self.heatmap("antibiotics","Missing antibiotic results","Each cell divides absent or conflicting results by drug-eligible episodes. A uniquely reported intermediate result counts as observed. The table also gives ineligible counts.",
                              t["antibiotics"],"antibiotic",order=self.data.drugs),
                  self.trends(),
                  self.heatmap("covariates","Missing clinical and context variables","Denominator is all culture episodes at the hospital. A documented zero is an observed value. Clinical missingness indicators were checked against the corresponding fields.",
                               t["covariates"],"variable")]
        strata = t["strata"].query("antibiotic == @target").copy()
        strata["group"] = strata.variable.str.replace("_"," ") + " · " + strata.level.astype(str)
        panels.append(self.heatmap("strata",f"Missing {target} by specimen and care setting",
                          "Each rate uses drug-eligible episodes within the indicated level. Specimen and care setting are separate stratifications of the same episodes. All antibiotics are included in the supporting table.",strata,"group"))
        if "pairs" in t:
            pairs = t["pairs"].copy()
            # Limit the static comparison to pairs involving the target.
            pair = pairs[(pairs["first"]==target) | (pairs["second"]==target)].copy()
            pair["other drug"] = np.where(pair["first"]==target,pair["second"],pair["first"])
            panels.append(self.heatmap("pairs",f"Joint missingness with {target}",
                "Both results must be missing to enter the numerator. The denominator includes episodes eligible for both drugs. The supporting table covers every unordered drug pair.", pair,"other drug"))
            cascade = t["cascade"].copy()
            cascade["group"] = cascade.hospital.map(site_label) + " · " + cascade.upstream
            panels.append(self.heatmap("cascade",f"Missing {target} by upstream result",
                "Columns give upstream susceptibility or a missing upstream result. Rates use episodes eligible for both drugs in that hospital and upstream-result category. Differences are descriptive associations.",
                cascade,"group","upstream_result",column_order=["S","I","R","Missing"]))
        p = t["patterns"]
        common = p.groupby("pattern").episodes.sum().nlargest(10).index
        if len(common):
            subset = pd.MultiIndex.from_product([self.sites,common],names=["hospital","pattern"]).to_frame(index=False)
            subset = subset.merge(p[["hospital","pattern","episodes"]],how="left").fillna({"episodes":0})
            subset["denominator"] = subset.hospital.map(t["cohort"].set_index("hospital").jointly_eligible)
            subset["missing drugs"] = subset.pattern.map(p.drop_duplicates("pattern").set_index("pattern").missing_drugs)
            panels.append(self.heatmap("patterns","Most frequent missing-result patterns",
                "Rows list the drugs missing together. None means all selected drugs have a usable result. Up to ten patterns are ranked by pooled episode count. Percentages use each hospital’s jointly eligible population. Every observed pattern is in the table.",
                subset,"missing drugs",numerator="episodes"))
        dx = t["diagnoses"]
        if len(dx):
            ranked = dx.groupby("column").fraction_missing.max().sort_values(ascending=False,kind="stable").head(10)
            subset = dx[dx.column.isin(ranked.index)]
            names = dx.drop_duplicates("column").set_index("column").diagnosis
            panels.append(self.heatmap("diagnoses","Prior diagnoses with the greatest uncertainty",
                "Up to ten diagnosis labels, ranked by their largest hospital-specific unknown fraction, with ties in input order. Denominator is all episodes at each hospital. Uncertain timing or an unnamed potentially prior diagnosis can leave a component unknown. The table includes all labels and documented positives and negatives.",
                subset,"diagnosis",order=names.loc[ranked.index].tolist()))
        return panels
