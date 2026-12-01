"""Offline, aggregate-only missingness report for a pathogen-specific recovery CSV."""

import hashlib
import json
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import plotly
import plotly.io as pio

from amr_identifiability.figures import plotly_js
from .missingness_data import MissingnessData
from .missingness_plots import MissingnessFigures, site_label


STYLE = """
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f5f6f2;color:#162d32;
font:16px/1.55 Arial,sans-serif}main{max-width:1150px;margin:auto;padding:48px 4vw}
header,section{margin-bottom:28px;background:white;border:1px solid #d7e2df;padding:26px 32px}
header{border-top:6px solid #247b78}h1,h2{font-family:Georgia,serif;font-weight:normal;line-height:1.15}
h1{font-size:clamp(32px,4vw,54px);margin:5px 0 12px}h2{font-size:28px;margin:4px 0 12px}
.meta,figcaption,small{color:#405b5f}.meta{margin:0}nav{display:flex;gap:7px 20px;flex-wrap:wrap;margin:20px 0}
a{color:#075f65;text-underline-offset:3px}figure{margin:0}.plot{overflow:auto}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:8px;border-bottom:1px solid #d5e0dd}td:first-child,th:first-child{text-align:left}
.links{display:flex;gap:16px;flex-wrap:wrap;margin-top:12px;font-size:14px}.table-wrap{overflow:auto}
@media(max-width:700px){main{padding:16px 8px}header,section{padding:16px 12px}}
@media print{body{background:white}main{padding:0}nav,.links,.modebar{display:none}
section{break-inside:avoid;border:none;padding:8px}header{border:none}.plot{overflow:visible}}
"""


class MissingnessReport:
    """Read, validate, summarize and render one recovery cohort; no patient keys leave the input."""

    def __init__(self, source, *, pathogen=None, drugs=None, target=None, dictionary=None, small_cell=11):
        if small_cell < 1:
            raise ValueError("small_cell must be at least 1")
        self.data = MissingnessData(source, drugs, target, dictionary)
        self.pathogen = pathogen
        self.small_cell = small_cell

    def write(self, destination, formats=("svg","pdf")):
        formats = tuple(dict.fromkeys(formats))
        if set(formats) - {"svg","pdf","png"}:
            raise ValueError("Supported static formats are svg, pdf and png")
        out = Path(destination)
        out.mkdir(parents=True, exist_ok=True)
        tables = self.data.summarize()
        panels = MissingnessFigures(self.data, tables, self.small_cell).panels()
        with TemporaryDirectory(dir=out) as temp:
            stage = Path(temp)
            (stage/"figures").mkdir()
            (stage/"tables").mkdir()
            for name, table in tables.items():
                table.to_csv(stage/"tables"/f"{name}.csv", index=False)
            self._export_figures(panels, stage/"figures", formats)
            with self.data.source.open("rb") as handle:
                fingerprint = hashlib.sha256()
                for block in iter(lambda:handle.read(1024*1024), b""):
                    fingerprint.update(block)
            meta = dict(source=self.data.source.name, sha256=fingerprint.hexdigest(), pathogen=self.pathogen,
                        generated_utc=datetime.now(timezone.utc).isoformat(), plotly=plotly.__version__,
                        antibiotics=self.data.drugs,target=self.data.target,small_cell=self.small_cell,
                        episodes=int(tables["cohort"].episodes.sum()),diagnosis_columns=len(self.data.dx),
                        dictionary=self.data.dictionary.name if self.data.dictionary else None)
            (stage/"provenance.json").write_text(json.dumps(meta, indent=2)+"\n",encoding="utf-8")
            (stage/"index.html").write_text(self._html(tables, panels, formats, meta), encoding="utf-8")
            for directory in ("figures","tables"):
                (out/directory).mkdir(exist_ok=True)
                for path in (stage/directory).iterdir():
                    path.replace(out/directory/path.name)
            (stage/"provenance.json").replace(out/"provenance.json")
            (stage/"index.html").replace(out/"index.html")
        return out/"index.html"

    @staticmethod
    def _export_figures(panels, directory, formats):
        if not formats:
            return
        figs, paths, scales = [], [], []
        for panel in panels:
            for ext in formats:
                figs.append(panel.figure)
                paths.append(directory/f"{panel.table}.{ext}")
                scales.append(3 if ext=="png" else 1)
        if hasattr(pio,"write_images"):
            pio.write_images(figs,paths,width=1040,height=[f.layout.height for f in figs],scale=scales)
        else:
            for fig,path,scale in zip(figs,paths,scales):
                fig.write_image(path,width=1040,height=fig.layout.height,scale=scale)

    def _diagnosis_browser(self, diagnoses):
        if diagnoses.empty:
            return ""
        rows = []
        for r in diagnoses.sort_values(["diagnosis","hospital"]).itertuples():
            k, n = r.missing, r.denominator
            hidden = n < self.small_cell or 0 < k < self.small_cell or 0 < n-k < self.small_cell
            value = "Supp." if hidden else f"{k:,} / {n:,} ({k/n:.2%})"
            rows.append(f"<tr><td>{escape(str(r.diagnosis))}</td><td>{escape(site_label(r.hospital))}</td>"
                        f"<td>{value}</td></tr>")
        return """<section><h2>Look up a diagnosis</h2><label>Diagnosis or hospital
        <input type="search" id="diagnosis-filter" placeholder="Search" aria-controls="diagnosis-rows"></label>
        <div class="table-wrap" style="max-height:350px"><table><thead><tr><th>Recorded label</th>
        <th>Hospital</th><th>Unknown / episodes</th></tr></thead><tbody id="diagnosis-rows">""" + "".join(rows) + """</tbody>
        </table></div></section><script>
        document.getElementById('diagnosis-filter').addEventListener('input', function(){
          const term=this.value.toLowerCase().trim();
          for (const row of document.getElementById('diagnosis-rows').rows){
            row.hidden=!row.textContent.toLowerCase().includes(term);
          }
        });</script>"""

    def _html(self, tables, panels, formats, meta):
        cohort = tables["cohort"]
        title = "Missingness in the recovery cohort"
        if self.pathogen:
            title = f"{escape(self.pathogen)} · recovery cohort missingness"
        def count(v):
            return f"&lt;{self.small_cell}" if 0 < v < self.small_cell else f"{v:,}"
        rows = "".join("<tr><td>"+escape(site_label(r.hospital))+"</td>"+ "".join(
            f"<td>{count(x)}</td>" for x in (r.episodes,r.patients,r.jointly_eligible,r.complete_drug_panel,r.complete_panel_and_covariates))+"</tr>"
            for r in cohort.itertuples())
        nav = "".join(f'<a href="#{p.table}">{escape(p.title)}</a>' for p in panels)
        sections = []
        for i,panel in enumerate(panels,1):
            img = panel.figure.to_html(full_html=False,include_plotlyjs=False,
                  div_id="plot-"+panel.table,config={"responsive":True,"displaylogo":False,
                  "toImageButtonOptions":{"format":"svg","filename":panel.table}})
            links = [f'<a href="figures/{panel.table}.{ext}">{ext.upper()}</a>' for ext in formats]
            links.append(f'<a href="tables/{panel.table}.csv">Exact counts (CSV)</a>')
            sections.append(f'<section id="{panel.table}"><figure aria-label="{escape(panel.title,quote=True)}">'
                f'<div class="plot">{img}</div><figcaption><b>Figure {i}.</b> {escape(panel.caption)}</figcaption>'
                f'</figure><div class="links">{" ".join(links)}</div></section>')
        return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{STYLE}</style><script>{plotly_js()}</script></head><body><main>
<header><h1>{title}</h1><p class="meta">{meta['episodes']:,} culture episodes · {len(cohort)} hospitals ·
{len(self.data.drugs)} antibiotics · {len(self.data.dx)} named diagnosis indicators</p>
<p>Target antibiotic: <b>{escape(self.data.target)}</b>. Each episode is counted once per eligible opportunity for each drug.</p></header>
<section><h2>Cohort and eligibility</h2><div class="table-wrap"><table><thead><tr><th>Hospital</th><th>Episodes</th><th>Patients within site</th><th>Eligible for all selected drugs</th><th>All selected results observed</th><th>Also complete on clinical covariates</th></tr></thead><tbody>{rows}</tbody></table></div>
<p>The last column also requires known age band, year, specimen and all clinical variables with explicit missingness indicators. Individual diagnosis columns are excluded from this completeness calculation.</p>
<p>Eligibility is specific to the drug. A usable S, I or R result counts as observed. An absent or conflicting result in an eligible episode counts as missing. The recovery input combines those two reasons. Ineligible opportunities have no defined missingness indicator.</p>
<p>Each diagnosis refers to documentation before culture. A zero means no qualifying prior record. A blank means the evidence leaves prior status unknown.</p>
<p>Percentages describe the supplied episodes. Year, clinical strata and upstream-result comparisons can reveal differences in recording. They cannot establish the laboratory decision process, missing-at-random assumptions or recoverability.</p>
<p><small>Figures suppress cells when the denominator, nonzero numerator or nonzero complement is below {self.small_cell}. Supp. marks a suppressed rate. A dash indicates no denominator. Temporal lines break at either condition. Linked CSVs contain exact local aggregates, including small cells; review disclosure rules before sharing the bundle.</small></p>
<a href="tables/cohort.csv">Cohort counts (CSV)</a><nav aria-label="Figures">{nav}</nav></section>
{''.join(sections)}
{self._diagnosis_browser(tables['diagnoses'])}
<section><h2>Reproducibility</h2><p>Source: {escape(meta['source'])}. Episode keys, indicators, eligibility and allowed result values were validated before aggregation. Tables use the full source cohort without imputation. No patient or order identifiers are exported.</p>
<p><a href="provenance.json">Input fingerprint, software version and report settings</a></p></section>
</main></body></html>"""
