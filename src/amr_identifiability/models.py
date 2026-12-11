"""The three candidate m-DAGs, built from one shared edge list.

    M1  primary model
    M2  M1 plus an unmeasured clinical-selection factor U_C -> U_B, U_C -> U_W
    M3  M1 plus downstream self-masking Yk -> R_Yk

Each model exists with one upstream antibiotic (node Yj) or several (Yj1 ... Yjn). The
edges are defined once here, so the three models cannot drift apart; the tests check them
against DAGitty files of the same models. A laboratory's selective-reporting rules between upstream
drugs (one result deciding whether another is released) are specific to the laboratory and are
passed as `reporting`; study configurations name them by drug.

Sex (B), age group (G), comorbidity burden (C), prior organism (H) and nursing-facility visits
(N) are fully observed in the culture data; area deprivation (D) is partially observed, with
indicator R_D. Recorded history (A, C, H) is measured before the culture, so it can depend on
the calendar period through the length of the record (the EHR starts in 2008).
"""

from __future__ import annotations

from typing import Iterable

from mgraph_explorer.graph.mgraph import MGraph

MODEL_NAMES = ("M1", "M2", "M3")

NODE_DESCRIPTIONS = {
    "A": "recorded antibiotic exposure in the 90 days before the culture",
    "B": "sex",
    "G": "age group",
    "C": "baseline comorbidity burden (Elixhauser categories)",
    "D": "area deprivation (ADI)", "D_star": "recorded ADI", "R_D": "ADI missingness",
    "H": "prior infecting organism recorded before the exposure window",
    "N": "recorded nursing-facility visit",
    "S": "specimen category",
    "W": "care setting at the culture (inpatient, outpatient, emergency, ICU)",
    "T": "calendar period",
    "U_P": "who enters the culture cohort (unobserved; links sex and age)",
    "U_B": "unobserved shared resistance factors",
    "U_W": "unrecorded AST panel assignment",
    "U_L": "reporting configuration",
    "U_C": "unmeasured clinical selection factors, such as the originating facility (M2 only)",
    "Yk": "resistance to the downstream antibiotic",
    "R_Yk": "downstream result missingness",
    "Yk_star": "recorded downstream resistance",
}

_POSITIONS_MULTIPLE = {
    "A": (-1.458, -4.206), "B": (-4.146, -0.830), "C": (-1.466, -8.858), "D": (-3.417, -8.977),
    "D_star": (-4.900, -10.300), "G": (-3.663, -6.720), "H": (-2.503, 0.566), "N": (-0.816, -7.077),
    "R_D": (-6.300, -9.000), "R_Yj1": (-0.675, -0.221), "R_Yj2": (7.218, 4.086), "R_Yj3": (8.501, 2.664),
    "R_Yj4": (9.400, 1.163), "R_Yk": (5.216, -9.516), "S": (1.071, 5.918), "T": (3.817, -2.111),
    "W": (3.034, 6.210), "U_B": (1.507, -9.594), "U_C": (7.500, -8.500), "U_L": (5.229, 4.963),
    "U_P": (-5.600, -3.800), "U_W": (-0.752, 4.983), "Yj1": (-1.252, -1.176), "Yj1_star": (-1.830, 4.320),
    "Yj2": (5.665, -2.306), "Yj2_star": (5.999, -0.883), "Yj3": (7.103, -3.027), "Yj3_star": (7.629, -1.156),
    "Yj4": (8.347, -3.690), "Yj4_star": (8.925, -1.760), "Yk": (1.982, -1.293), "Yk_star": (3.599, 0.422),
}

_POSITIONS_SINGLE = {
    "A": (-1.458, -4.206), "B": (-4.146, -0.830), "C": (-1.466, -8.858), "D": (-3.417, -8.977),
    "D_star": (-4.900, -10.300), "G": (-3.663, -6.720), "H": (-2.503, 0.566), "N": (-0.816, -7.077),
    "R_D": (-6.300, -9.000), "R_Yj": (-0.825, -2.087), "R_Yk": (3.859, -7.730), "S": (2.189, 5.515),
    "T": (5.300, -4.500), "U_B": (1.161, -8.977), "U_C": (5.300, -8.500), "U_L": (2.901, 2.189),
    "U_P": (-5.600, -3.800), "U_W": (0.827, 1.833), "W": (4.175, 5.456), "Yj": (0.616, -3.295),
    "Yj_star": (-0.878, 2.447), "Yk": (2.110, -2.780), "Yk_star": (2.971, 0.249),
}

# The rules in ARMD (Stanford): ceftriaxone is released according to the ampicillin,
# ciprofloxacin and trimethoprim/sulfamethoxazole results (mostly before 2015), and
# trimethoprim/sulfamethoxazole according to ciprofloxacin. Upstream order as in the study.
ARMD_REPORTING = (("Yj1", "Yj2"), ("Yj3", "Yj2"), ("Yj4", "Yj2"), ("Yj3", "Yj4"))


def upstream_names(n_upstream: int) -> list[str]:
    if n_upstream < 1:
        raise ValueError("n_upstream must be at least 1")
    return ["Yj"] if n_upstream == 1 else [f"Yj{i}" for i in range(1, n_upstream + 1)]


def _edges(n_upstream: int) -> list[tuple[str, str]]:
    up = upstream_names(n_upstream)
    edges = [
        # who enters the cohort: E. coli cultures are mostly from young women and older adults
        ("U_P", "B"), ("U_P", "G"),
        # baseline history (recorded before the exposure window; T: length of the record)
        ("B", "C"), ("G", "C"), ("D", "C"), ("T", "C"),
        ("B", "H"), ("G", "H"), ("C", "H"), ("T", "H"),
        ("G", "N"), ("C", "N"),
        ("B", "A"), ("G", "A"), ("C", "A"), ("D", "A"), ("H", "A"), ("N", "A"), ("T", "A"),
        # care setting, then the specimen taken there
        ("B", "W"), ("G", "W"), ("C", "W"), ("D", "W"), ("H", "W"), ("N", "W"), ("A", "W"), ("T", "W"),
        ("B", "S"), ("G", "S"), ("C", "S"), ("D", "S"), ("H", "S"), ("N", "S"), ("A", "S"), ("W", "S"), ("T", "S"),
        # shared resistance factors
        ("A", "U_B"), ("B", "U_B"), ("C", "U_B"), ("D", "U_B"), ("G", "U_B"), ("H", "U_B"), ("N", "U_B"),
        ("S", "U_B"), ("W", "U_B"), ("T", "U_B"),
        # panel assignment (laboratory rules and clinicians' requests) and reporting configuration
        ("A", "U_W"), ("B", "U_W"), ("C", "U_W"), ("G", "U_W"), ("H", "U_W"), ("N", "U_W"),
        ("S", "U_W"), ("W", "U_W"), ("T", "U_W"),
        ("S", "U_L"), ("T", "U_L"), ("W", "U_L"),
        # ADI linkage: improves over time; established local patients have an address on file
        ("A", "R_D"), ("B", "R_D"), ("C", "R_D"), ("G", "R_D"), ("H", "R_D"), ("N", "R_D"), ("T", "R_D"), ("W", "R_D"),
        ("D", "D_star"), ("R_D", "D_star"),
        # downstream outcome
        ("A", "Yk"), ("U_B", "Yk"), ("U_L", "R_Yk"), ("U_W", "R_Yk"), ("Yk", "Yk_star"), ("R_Yk", "Yk_star"),
    ]
    for y in up:
        edges += [
            ("A", y), ("U_B", y),                       # resistance
            ("U_L", f"R_{y}"), ("U_W", f"R_{y}"),       # its own result's availability
            (y, "R_Yk"),                                # cascade: upstream result drives downstream availability
            (y, f"{y}_star"), (f"R_{y}", f"{y}_star"),  # recorded proxy
        ]
    return edges


def build_model(name: str = "M1", n_upstream: int = 4, reporting: Iterable[tuple[str, str]] = ()) -> MGraph:
    """Build M1, M2 or M3 with one or several upstream antibiotics.

    `reporting` lists pairs (Yi, Yj) of upstream nodes where the laboratory releases Yj's result
    according to Yi's (edge Yi -> R_Yj), e.g. ARMD_REPORTING for the ARMD study."""
    if name not in MODEL_NAMES:
        raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
    edges = _edges(n_upstream)
    up = upstream_names(n_upstream)
    for a, b in reporting:
        if a not in up or b not in up or a == b:
            raise ValueError(f"reporting rule {a} -> R_{b}: both must be different upstream nodes of {up}")
        edges.append((a, f"R_{b}"))
    latent = {"U_B", "U_L", "U_P", "U_W"}
    if name == "M2":
        edges += [("U_C", "U_B"), ("U_C", "U_W")]
        latent.add("U_C")
    if name == "M3":
        edges.append(("Yk", "R_Yk"))
    positions = _POSITIONS_SINGLE if n_upstream == 1 else _POSITIONS_MULTIPLE
    label = f"{name} ({n_upstream} upstream)" if n_upstream > 1 else f"{name} (single upstream)"
    graph = MGraph(edges, latent=latent, name=label)
    graph.positions = {n: p for n, p in positions.items() if n in graph.nodes}
    return graph
