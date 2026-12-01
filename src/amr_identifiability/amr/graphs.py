"""The revised m-graphs for selectively observed AST in ARMD (Stanford, ECUH, UTSW): amr.graphs.

One annotated edge list; every model is built from it, so the models, the DAGitty files and the
documentation (docs/m_graph_design.md) cannot drift apart. Each edge carries its mechanism, an
example, the evidence it rests on, and the models it belongs to:

    evidence  "data"        an association seen in the audited ARMD tables (does not establish
                            the arrow, but the arrow is needed to explain it)
              "domain"      laboratory or clinical practice documented in the literature
              "assumption"  a modelling choice (time order, measurement, information flow)

Models
    M1    conditional observation (primary)
    M2    M1 + an unmeasured common cause of resistance and testing (U_C -> U_B, U_C -> U_W)
    M3    M1 + outcome-dependent observation (Yk -> R_Yk)
    M1Q   M1 + the laboratory uses the upstream MIC, not only the released S/I/R
          (U_B -> Qj -> Yj and Qj -> R_Yk, Qj latent)

Node roles
    observed      I, T, G, S, W, K, C_rec, A_rec, H_rec, N_rec, PR_rec        (fully observed)
    partial       D (ADI), Yj..., Yk                                            (R_X, X_star)
    latent        C, A, H, N, PR, PC  (true histories)
                  U_Out (care outside the system), U_B (resistance biology), U_Sev (acute
                  severity), U_W / U_L / U_E (testing, reporting, extraction), U_PriorAST,
                  U_C (M2), Qj (M1Q)

The true clinical histories are latent and their recorded versions are fully observed children
(measurement, not missingness): ARMD cannot tell a missing record from an absent event, so no
indicator R_C, R_A, ... can be computed, and an m-graph indicator must be recorded.
"""

from __future__ import annotations

from dataclasses import dataclass

from amr_identifiability.mgraph import MGraph

ALL = ("M1", "M2", "M3", "M1Q")


@dataclass(frozen=True)
class Edge:
    a: str
    b: str
    block: str
    mechanism: str
    example: str
    evidence: str = "domain"
    models: tuple[str, ...] = ALL


NODES = {
    # observed
    "I": ("observed", "Institution: Stanford, ECUH or UTSW"),
    "T": ("observed", "Laboratory era at the culture date, coded from each site's panel eras (data summary, Section 4)"),
    "G": ("observed", "Age band (harmonised)"),
    "S": ("observed", "Specimen category: urine, blood, respiratory, other"),
    "W": ("observed", "Care setting: inpatient or outpatient, with ICU and ED-admission flags"),
    "K": ("observed", "Depth of the patient's record in the system before the culture (days since the first recorded event); "
                      "measures historical-record completeness (U_Hist in the draft). To be constructed"),
    "C_rec": ("observed", "Recorded comorbidity burden: valid categories documented more than 90 days before the culture"),
    "A_rec": ("observed", "Recorded antibiotic exposure, days 1-90 before the culture"),
    "H_rec": ("observed", "Recorded prior organism, days 1-365"),
    "N_rec": ("observed", "Recorded nursing-facility visit, days 1-365 (rare; positivity is limited)"),
    "PR_rec": ("observed", "Recorded prior resistance, days 1-365, excluding same-day rows (must be rebuilt at ECUH and UTSW, "
                           "where the current table leaks the index culture)"),
    # partially observed
    "B": ("observed", "Sex category after excluding the 38 episodes with an empty source field"),
    "D": ("partial", "Area deprivation (ADI national percentile); missing 21% at Stanford, about 4% elsewhere"),
    "Yk": ("partial", "Resistance to the downstream antibiotic k (meropenem; cefepime for the demonstration)"),
    # latent
    "C": ("latent", "True comorbidity burden"),
    "A": ("latent", "True antibiotic exposure, days 1-90 (inside or outside the system)"),
    "H": ("latent", "True prior infection with an identified organism, days 1-365"),
    "N": ("latent", "True nursing-facility residence or care, days 1-365"),
    "PR": ("latent", "True prior resistant isolate, days 1-365"),
    "PC": ("latent", "True relevant procedure or device, days 1-90"),
    "U_Out": ("latent", "Care received outside the system (not visible in ARMD)"),
    "U_P": ("latent", "Entry into the cultured E. coli cohort (selection), which links age, sex and illness"),
    "U_PriorAST": ("latent", "Whether earlier isolates were tested and reported (earlier laboratory practice)"),
    "U_B": ("latent", "Bacterial resistance determinants: lineage, genes, plasmids, co-resistance"),
    "U_Sev": ("latent", "Acute severity at presentation"),
    "U_W": ("latent", "AST panel and add-on requests for this isolate"),
    "U_L": ("latent", "Interpretation, suppression and cascade-reporting configuration"),
    "U_E": ("latent", "Research extraction of results"),
    "U_C": ("latent", "M2: unrecorded clinical concern or exposure that affects both the infecting organism and testing"),
    "Qj": ("latent", "M1Q: the upstream MIC (finer than the released S/I/R)"),
}


def _upstream(n: int) -> list[str]:
    return ["Yj"] if n == 1 else [f"Yj{i}" for i in range(1, n + 1)]


def edges(n_upstream: int = 1, reporting: tuple[tuple[str, str], ...] = ()) -> list[Edge]:
    Y = _upstream(n_upstream)
    E: list[Edge] = []
    add = lambda *a, **k: E.append(Edge(*a, **k))  # noqa: E731

    # ---------------------------------------------------------------- site, era and cohort entry
    for v, why, ex in (("G", "Age mix differs by site.", "Catchment populations differ."),
                       ("B", "Sex mix differs by site.", "Case mix of cultured patients differs."),
                       ("D", "Deprivation differs by site.", "ADI median 2 at Stanford, 80 at ECUH, 48 at UTSW (data summary)."),
                       ("C", "Disease burden differs by site.", "Referral populations of a quaternary centre."),
                       ("A", "Regional prescribing differs.", "Recorded antibiotics in 90 days: 29% Stanford, 14% ECUH, 30% UTSW."),
                       ("H", "Culture practice and infection burden differ by site.", "Recorded prior organism (365 days): 29%, 21%, 10%."),
                       ("N", "Facility use differs by region.", "Rural catchment of ECUH."),
                       ("PR", "Local resistance differs by site.", "Prior resistant isolates are commoner where resistance is common.")):
        add("I", v, "site and era", why, ex, "data")
    add("I", "T", "site and era", "The era is coded from each site's own panel eras, and the sites cover different years.",
        "ECUH data start in 2014; meropenem eras begin in 2017, 2020 and 2012 at the three sites.", "data")
    add("T", "U_P", "site and era", "Who is cultured changes over calendar time.", "Changes in culture guidance and admission criteria.")
    add("T", "A", "site and era", "Prescribing changes over calendar time.", "Stewardship programmes reduced fluoroquinolone use.")
    add("T", "H", "site and era", "Culture practice changes over calendar time.", "Urine culture guidance changed.")
    add("U_P", "G", "site and era", "Only cultured E. coli episodes enter the cohort; entry depends on age, sex and illness.",
        "Older women with urinary symptoms are cultured more often, so age and sex are associated in the cohort.", "assumption")
    add("U_P", "B", "site and era", "Cohort entry depends on sex.", "Urinary infection is commoner in women.", "assumption")
    add("U_P", "C", "site and era", "Cohort entry depends on illness.", "Patients with chronic disease are cultured more often.", "assumption")

    # ---------------------------------------------------------------- patient characteristics -> true history
    add("B", "C", "patient", "Disease profiles differ by sex.", "Some chronic diseases have different prevalence in men and women.")
    add("G", "C", "patient", "Comorbidity accumulates with age.", "Older patients more often have several chronic conditions.")
    add("D", "C", "patient", "Deprivation affects disease risk and control.", "Living conditions and access to care affect diabetes and kidney disease.")
    add("B", "H", "patient", "Infection history differs by sex.", "Recurrent urinary infection is commoner in women.")
    add("G", "H", "patient", "Infection history differs by age.", "Older patients have more recurrent infections and cultures.")
    add("C", "H", "patient", "Chronic disease raises infection risk.", "Patients on dialysis have repeated bloodstream infections.")
    add("G", "N", "patient", "Facility care depends on age.", "Nursing-facility residence rises steeply after 80.")
    add("C", "N", "patient", "Facility care depends on illness.", "Dementia or stroke can require facility care.")
    for p, why, ex in (("B", "Prescribing differs by sex.", "More antibiotic courses for urinary infection in women."),
                       ("G", "Prescribing differs by age.", "Older patients receive more courses."),
                       ("C", "Comorbidity drives treatment.", "Patients with COPD receive courses for exacerbations."),
                       ("D", "Access to care shapes prescribing.", "Deprived areas have different primary-care prescribing."),
                       ("H", "A prior infection is usually treated.", "A positive culture last month was followed by a course."),
                       ("N", "Facility residents receive more antibiotics.", "Empirical treatment of suspected infection in facilities."),
                       ("PR", "Known resistance changes the drug chosen.", "Prior ceftriaxone resistance leads to a carbapenem.")):
        add(p, "A", "patient", why, ex)
    add("H", "PR", "patient", "A prior resistant isolate is a prior organism.", "Prior resistance can only exist where an organism was isolated.", "assumption")
    add("C", "PC", "patient", "Chronic disease leads to procedures and devices.", "Urinary catheters in patients with neurological disease.")

    # ---------------------------------------------------------------- recording of history (measurement)
    for v in ("C", "A", "H", "N", "PR"):
        add(v, f"{v}_rec", "recording", f"The record reflects the true {v} when the event occurs inside the system.",
            "A diagnosis made at this hospital appears in the record.", "assumption")
        add("K", f"{v}_rec", "recording", "Shorter observable history means fewer recorded events.",
            "A patient first seen last month has little recorded history, whatever happened before.", "data")
        add("U_Out", f"{v}_rec", "recording", "Events outside the system are missing from the record.",
            "Ciprofloxacin prescribed by an outside clinic is not in ARMD.", "assumption")
    add("U_PriorAST", "PR_rec", "recording", "Prior resistance is recorded only if the earlier isolate was tested and reported.",
        "An earlier isolate tested on a short panel has no ceftriaxone result.", "domain")
    add("I", "U_PriorAST", "recording", "Earlier laboratory practice differs by site.", "Panel eras differ (data summary, Section 4).", "data")
    add("T", "U_PriorAST", "recording", "Earlier laboratory practice changes over time.", "Meropenem became routine at Stanford in 2017.", "data")
    add("T", "K", "recording", "Earlier cultures have shorter accessible records.", "The EHR extract starts in a fixed year.", "data")
    add("I", "K", "recording", "Record depth differs by site.", "Sites joined the extract at different dates.", "data")
    add("G", "K", "recording", "Older patients have longer histories in the system.", "A 90-year-old has decades of encounters.", "domain")
    add("C", "K", "recording", "Patients with chronic disease use more care, so their records are longer.", "A dialysis patient has years of encounters.", "domain")
    add("B", "K", "recording", "Care use differs by sex.", "More primary-care encounters among women.", "domain")
    add("I", "C_rec", "recording", "Diagnosis coding practice differs by site.", "Undated comorbidity rows at UTSW (12.6%).", "data")
    add("T", "C_rec", "recording", "Diagnosis coding practice changes over time.", "ICD-9 to ICD-10 in 2015.", "domain")

    # ---------------------------------------------------------------- care pathway
    for p, why, ex in (("G", "Age affects admission.", "Frail older patients are admitted more often."),
                       ("B", "Care pathways differ by sex.", "Different presentation of urosepsis."),
                       ("C", "Chronic disease raises the need for inpatient care.", "Heart failure with infection."),
                       ("D", "Access to care affects where patients present.", "Deprived patients present later, through the ED."),
                       ("A", "Recent treatment that failed leads to admission.", "Persistent fever after an oral course."),
                       ("N", "Facility residents are transferred to hospital.", "Transfer from a nursing facility to the ED."),
                       ("PR_rec", "Known resistance can require intravenous therapy.", "Prior ESBL isolate, admitted for a carbapenem."),
                       ("U_Sev", "Severe illness leads to admission or ICU.", "Septic shock is admitted to the ICU."),
                       ("I", "Case mix differs by site.", "86% inpatient at ECUH against about 52% elsewhere (data summary).")):
        add(p, "W", "care", why, ex, "data" if p == "I" else "domain")
    for p, why, ex in (("G", "The suspected source differs by age.", "Urine cultures dominate in older women."),
                       ("B", "The suspected source differs by sex.", "Urinary infection is commoner in women."),
                       ("C", "Chronic disease changes the suspected source.", "Catheter-related bloodstream infection."),
                       ("H_rec", "Known recurrent infection guides the specimen.", "Recurrent urinary infection prompts a urine culture."),
                       ("U_Sev", "Sepsis prompts blood cultures.", "A febrile, hypotensive patient has blood drawn."),
                       ("W", "Specimens differ by care setting.", "Blood and respiratory cultures are commoner in the ICU.")):
        add(p, "S", "care", why, ex)
    add("C", "U_Sev", "care", "Comorbidity worsens acute illness.", "Infection in a patient with cirrhosis.")
    add("G", "U_Sev", "care", "Age worsens acute illness.", "Sepsis mortality rises with age.")
    add("U_B", "U_Sev", "care", "A resistant organism makes initial therapy fail.",
        "An ESBL infection treated with ceftriaxone worsens before the culture is drawn.", "domain")

    # ---------------------------------------------------------------- biology of resistance
    for p, why, ex in (("A", "Antibiotic exposure selects resistant organisms.", "Fluoroquinolone courses select fluoroquinolone-resistant E. coli (Costelloe et al. 2010)."),
                       ("H", "Recurrent infection may involve the same strain.", "Relapse of a previous urinary isolate."),
                       ("PR", "A previous resistant strain may persist or recur.", "Prior ESBL colonisation predicts ESBL infection (MacFadden et al. 2014)."),
                       ("N", "Facilities are reservoirs of resistant organisms.", "ESBL carriage in long-term care (van Buul et al. 2012)."),
                       ("PC", "Devices and procedures select hospital strains.", "Catheter-associated infection with resistant organisms."),
                       ("C", "Immune and healthcare factors change the organisms acquired.", "Transplant recipients carry more resistant organisms."),
                       ("D", "Community transmission differs by area.", "Household crowding and local resistance prevalence."),
                       ("G", "Strain types differ by age.", "Some resistant lineages are commoner in older patients."),
                       ("T", "Resistance mechanisms change over calendar time.", "Spread of CTX-M ESBLs."),
                       ("I", "Local epidemiology differs by site.", "Ceftriaxone resistance 12% at Stanford, 5% at UTSW (data summary).")):
        add(p, "U_B", "biology", why, ex, "data" if p == "I" else "domain")
    for y in Y + ["Yk"]:
        add("U_B", y, "biology", "Shared determinants cause resistance to several drugs.", "A plasmid carrying ESBL and other resistance genes.")
        add("A", y, "biology", "Drug-specific selection beyond shared determinants.", "Ciprofloxacin exposure and ciprofloxacin resistance.")

    # ---------------------------------------------------------------- laboratory process
    for p, why, ex, ev in (("I", "Panels differ by site.", "Different meropenem eras by site.", "data"),
                           ("T", "Panels change over time.", "Meropenem routine from 2017 at Stanford, 2020 at ECUH.", "data"),
                           ("S", "Panels differ by specimen.", "Urine panels include nitrofurantoin; blood panels add carbapenems.", "domain"),
                           ("W", "Clinicians request broader testing for the critically ill.", "ICU isolates get extended panels.", "domain"),
                           ("PR_rec", "Documented prior resistance prompts expanded testing.", "A prior ESBL isolate in the chart prompts carbapenem testing.", "domain"),
                           ("H_rec", "A documented prior organism guides requests.", "A prior resistant organism on file.", "domain"),
                           ("A_rec", "Documented recent antibiotics prompt add-on testing.", "Failure of a recorded oral course prompts broader AST.", "domain"),
                           ("C_rec", "Documented comorbidity changes treatment needs.", "Renal transplant recipients get extended panels.", "domain"),
                           ("N_rec", "Documented facility residence prompts broader testing.", "Facility residents are screened for ESBL.", "domain"),
                           ("K", "Little known history prompts broader empirical testing.", "A new patient with no history.", "assumption")):
        add(p, "U_W", "laboratory", why, ex, ev)
    for p, ev in (("I", "data"), ("T", "data"), ("S", "domain"), ("W", "domain")):
        add(p, "U_L", "laboratory", "Reporting and suppression rules differ by site, era, specimen and setting.",
            "Carbapenems suppressed for urine isolates susceptible to first-line drugs (Wu et al. 2023).", ev)
    add("I", "U_E", "laboratory", "Extraction differs by site.", "Different research extracts.", "data")
    add("T", "U_E", "laboratory", "Extraction differs by era.", "Changes of laboratory system.", "domain")
    for y in Y + ["Yk"]:
        for u in ("U_W", "U_L", "U_E"):
            add(u, f"R_{y}", "observation", "Testing, reporting and extraction decide whether a result is available.",
                "Meropenem is absent because it was not tested, was suppressed, or was not extracted.", "domain")
    # cascade: upstream result -> downstream availability (through the released category)
    for y in Y:
        add(y, "R_Yk", "observation", "Cascade reporting: the downstream result is released according to the upstream result.",
            "Meropenem released after ceftriaxone resistance: 98.8% if R against 84.7% if S at Stanford (data summary, Section 7).",
            "data", ("M1", "M2", "M3"))
    for a, b in reporting:
        add(a, f"R_{b}", "observation", "Cascade between upstream drugs.", "Ceftriaxone released according to the ciprofloxacin result.", "data")

    # ---------------------------------------------------------------- covariate missingness
    # Sex is complete after the stated restriction that excludes the 38 empty source fields.
    # It therefore has no missingness indicator in the analysis graph.
    for p, why, ev in (("I", "ADI linkage and geographic coverage differ by site.", "data"),
                       ("T", "Address and geocoding practice changes over time.", "domain"),
                       ("W", "Addresses are collected differently by care setting.", "domain"),
                       ("G", "Residential information differs by age.", "domain"),
                       ("D", "Deprivation affects address stability and linkage (self-masking of D).", "assumption")):
        add(p, "R_D", "covariate missingness", why, "ADI is missing for 21% at Stanford, 4% elsewhere.", ev)

    # ---------------------------------------------------------------- model variants
    add("U_C", "U_B", "M2", "Unrecorded exposure changes the organism.", "Recent admission at another hospital.", "assumption", ("M2",))
    add("U_C", "U_W", "M2", "The same unrecorded concern changes testing.", "A clinician worried about resistance requests carbapenems.", "assumption", ("M2",))
    add("Yk", "R_Yk", "M3", "The downstream result is released according to its own category.", "A resistant carbapenem result is always released; a susceptible one is suppressed.", "assumption", ("M3",))
    for y in Y:
        add("U_B", "Qj", "M1Q", "The MIC reflects resistance biology.", "A borderline-susceptible ceftriaxone MIC.", "domain", ("M1Q",))
        add("Qj", y, "M1Q", "The released category is a threshold of the MIC.", "S/I/R from EUCAST breakpoints.", "domain", ("M1Q",))
        add("Qj", "R_Yk", "M1Q", "The laboratory uses the MIC, not only the category, to decide downstream testing.",
            "A raised but susceptible ceftriaxone MIC prompts carbapenem testing.", "assumption", ("M1Q",))
    return E


# Layered layout, top to bottom: site and era; patient characteristics; true histories (latent);
# recorded histories and record depth; care pathway; laboratory; indicators and recorded results.
# Biology on the right, covariate missingness on the left. Units as in the explorer's models.
_POS = {
    "U_P": (0.0, 0.0), "I": (4.0, 0.0), "T": (8.0, 0.0),
    "B": (0.0, 1.6), "G": (2.0, 1.6), "D": (4.0, 1.6), "C": (6.0, 1.6),
    "H": (1.0, 3.2), "N": (2.6, 3.2), "PR": (4.2, 3.2), "PC": (5.8, 3.2), "A": (7.4, 3.2),
    "U_Out": (9.2, 3.2), "U_PriorAST": (9.2, 4.8),
    "K": (-0.6, 4.8), "C_rec": (1.0, 4.8), "H_rec": (2.6, 4.8), "N_rec": (4.2, 4.8), "PR_rec": (5.8, 4.8), "A_rec": (7.4, 4.8),
    "U_Sev": (2.6, 6.4), "W": (4.6, 6.4), "S": (6.6, 6.4),
    "U_B": (11.0, 3.2), "U_C": (13.2, 4.8), "Qj": (11.0, 4.8),
    "U_W": (5.6, 8.0), "U_L": (7.6, 8.0), "U_E": (9.6, 8.0),
    "R_B": (-2.4, 0.8), "B_star": (-2.4, 2.4), "R_D": (-2.4, 6.4), "D_star": (-2.4, 8.0),
}


def _positions(n_upstream: int) -> dict:
    pos = dict(_POS)
    # stagger alternate nodes of each row, so an arrow between two nodes of a row never runs
    # through the nodes between them
    rows: dict[float, list[str]] = {}
    for k, (x, y) in pos.items():
        if x >= -1.0:
            rows.setdefault(y, []).append(k)
    for y, ks in rows.items():
        for i, k in enumerate(sorted(ks, key=lambda k: pos[k][0])):
            if i % 2:
                pos[k] = (pos[k][0], y + 0.55)
    ys = _upstream(n_upstream)
    xs = [10.4 + 1.4 * i for i in range(len(ys) + 1)]
    for x, y in zip(xs, ys + ["Yk"]):
        pos[y] = (x, 6.4)
        pos[f"R_{y}"] = (x, 9.6)
        pos[f"{y}_star"] = (x, 11.2)
    return pos


def build(model: str = "M1", n_upstream: int = 1, reporting: tuple[tuple[str, str], ...] = ()) -> MGraph:
    """The model as an MGraph, with proxies X_star for every partially observed X."""
    if model not in ALL:
        raise ValueError(f"model must be one of {ALL}")
    es = [e for e in edges(n_upstream, reporting) if model in e.models]
    pairs = [(e.a, e.b) for e in es]
    nodes = {n for p in pairs for n in p}
    partial = {"D", "Yk", *_upstream(n_upstream)}
    for v in partial:
        pairs += [(v, f"{v}_star"), (f"R_{v}", f"{v}_star")]
        nodes |= {f"R_{v}", f"{v}_star"}
    latent = {n for n in nodes if NODES.get(n, ("",))[0] == "latent"}
    pos = {k: v for k, v in _positions(n_upstream).items() if k in nodes}
    return MGraph(pairs, latent=latent, nodes=nodes, name=f"{model} ({n_upstream} upstream)", positions=pos)


def dagitty(model: str = "M1", n_upstream: int = 1, reporting=()) -> str:
    g = build(model, n_upstream, reporting)
    lines = ["dag {"]
    for n in sorted(g.nodes):
        attrs = (["latent"] if n in g.latent else []) + ([f'pos="{g.positions[n][0]:.2f},{g.positions[n][1]:.2f}"'] if n in g.positions else [])
        lines.append(f"  {n} [{','.join(attrs)}]" if attrs else f"  {n}")
    lines.append("")
    lines += [f"  {a} -> {b}" for a, b in sorted(g.edges)]
    lines.append("}")
    return "\n".join(lines) + "\n"


ARMD_REPORTING = (("Yj1", "Yj2"), ("Yj3", "Yj2"), ("Yj4", "Yj2"), ("Yj3", "Yj4"))
UPSTREAM_DRUGS = {"Yj": "ceftriaxone", "Yj1": "ampicillin", "Yj2": "ceftriaxone", "Yj3": "ciprofloxacin",
                  "Yj4": "trimethoprim/sulfamethoxazole"}


def write_files(folder) -> list:
    """DAGitty files for every model, with one upstream antibiotic and with four (the ARMD
    within-upstream cascade), plus an offline explorer page with all of them."""
    from pathlib import Path

    from amr_identifiability.viz import Explorer

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out, graphs = [], []
    for m in ALL:
        for n, tag in ((1, "single"), (4, "multiple")):
            rep = ARMD_REPORTING if n == 4 else ()
            path = folder / f"{m}_{tag}.txt"
            path.write_text(dagitty(m, n, rep), encoding="utf-8")
            out.append(path)
            graphs.append(build(m, n, rep))
    page = folder / "explorer.html"
    Explorer(graphs, title="Revised m-graphs (ARMD)", tab="missing").save(page)
    out.append(page)
    return out
