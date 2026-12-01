"""The antimicrobial-resistance application: everything specific to ARMD lives here.

    amr.graphs   the revised m-graphs for selectively observed AST (M1, M2, M3, M1Q), with every
                 arrow annotated; build(), dagitty(), write_files()
    amr.data     the audited ARMD E. coli files as a MissingDataModel data frame (armd_frame)

The rest of the package (model, engine, bounds, design, pattern, verma, viz, adapters) is
general: it knows nothing about bacteria or antibiotics. The older built-in M1-M3 (models.py)
and the multi-site pipeline (pipeline/, which reads the ARMD raw format) are AMR-specific too.
"""

from amr_identifiability.amr.data import armd_frame
from amr_identifiability.amr.graphs import ALL, ARMD_REPORTING, NODES, build, dagitty, edges, write_files

__all__ = ["ALL", "ARMD_REPORTING", "NODES", "armd_frame", "build", "dagitty", "edges", "write_files"]
