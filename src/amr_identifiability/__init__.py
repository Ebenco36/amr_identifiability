"""amr_identifiability: the antimicrobial resistance application of mGraph Explorer (the companion
paper). The tool itself is the separate package mgraph-explorer (import mgraph_explorer).

    amr_identifiability.models          the M1, M2 and M3 models (build_model, MODEL_NAMES)
    amr_identifiability.amr             the meropenem family, cascade families, observation and
                                        measurement design for ARMD (Stanford, ECUH, UTSW)
    amr_identifiability.pipeline        the multi-site pipeline: plan, site stages, combine, report
    amr_identifiability.analysis_table  the m-graph's columns from a processed E. coli folder
    amr_identifiability.teaching        the cefepime teaching scenarios
    amr-mdag                            mgraph's command line plus the ARMD commands

Importing it registers the AMR models, node descriptions and processed-folder reader with
mgraph_explorer.plugins, so the explorer and the local server show them. Since mgraph-explorer 0.5
the tool's modules are no longer reachable under this package's name: import them from
mgraph_explorer (for example mgraph_explorer.identification.engine).
"""

from __future__ import annotations

from mgraph_explorer import plugins as _plugins

from amr_identifiability.models import MODEL_NAMES, NODE_DESCRIPTIONS, build_model  # noqa: F401

__version__ = "0.5.0"


# ---------------------------------------------------------------- plug into the tool (lazily)

def _builtin_models():
    from amr_identifiability.explorer_models import builtin_payloads

    return builtin_payloads()


def _describe(node: str) -> str:
    from amr_identifiability.explorer_models import describe

    return describe(node)


def _read_folder(path):
    from amr_identifiability.analysis_table import read_processed_folder

    return read_processed_folder(path)


_plugins.builtin_models = _builtin_models
if _describe not in _plugins.node_describers:
    _plugins.node_describers.append(_describe)
if _read_folder not in _plugins.folder_readers:
    _plugins.folder_readers.append(_read_folder)

