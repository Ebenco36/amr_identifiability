"""Missingness graphs for antimicrobial resistance surveillance.

Main entry points:

    MGraph                    an m-DAG with node roles and conditional-independence queries
    build_model(name, n)      the M1, M2 and M3 models, built from one shared edge list
    load_dagitty(path)        read a DAGitty file into an MGraph
    ordered_factorisation     check a recovery formula step by step (Mohan & Pearl 2021)
    find_recovery             search for orderings and covariate sets that recover a target
    ConditionCatalogue        every minimal conditional independence, by node and by pair
    viz.Explorer              interactive explorer (offline HTML) and figure export
    MissingDataModel          identify / test / estimate / bound / sensitivity / report for one
                              target, from a DataFrame with NaN where values are missing
"""

from amr_identifiability.mgraph import Independence, MGraph, PathReport
from amr_identifiability.dagitty import load_dagitty, parse_dagitty, to_dagitty
from amr_identifiability.models import MODEL_NAMES, NODE_DESCRIPTIONS, build_model
from amr_identifiability.catalogue import ConditionCatalogue, PairConditions
from amr_identifiability.recovery import (
    Recovery,
    Step,
    find_recovery,
    ordered_factorisation,
    r_factorisation_problems,
)



def __getattr__(name):
    # MissingDataModel needs pandas and SciPy, so it is imported on first use
    if name in ("MissingDataModel", "Status"):
        from amr_identifiability import model

        return getattr(model, name)
    if name in ("Study", "ColumnMap", "Variable", "StudyError", "ValidationReport"):
        from amr_identifiability import study

        return getattr(study, name)
    raise AttributeError(name)


__all__ = [
    "MissingDataModel",
    "Status",
    "Study",
    "ColumnMap",
    "Variable",
    "StudyError",
    "ValidationReport",
    "Independence",
    "MGraph",
    "PathReport",
    "load_dagitty",
    "parse_dagitty",
    "to_dagitty",
    "MODEL_NAMES",
    "NODE_DESCRIPTIONS",
    "build_model",
    "Recovery",
    "Step",
    "find_recovery",
    "ordered_factorisation",
    "r_factorisation_problems",
    "ConditionCatalogue",
    "PairConditions",
]

__version__ = "0.2.0"
