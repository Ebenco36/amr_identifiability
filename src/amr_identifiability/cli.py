"""Command line: amr-mdag <command> [options]: mgraph's commands on the AMR models, plus the ARMD
commands.

    amr-mdag show                                       roles, structural problems, self-masking
    amr-mdag query "Yk _||_ R_Yk | Yj1, Yj2, Yj3, Yj4, S, W, T" [--explain]
    amr-mdag compare "Yk _||_ R_Yk | Yj1, Yj2, Yj3, Yj4, S, W, T"   the same query in M1, M2, M3
    amr-mdag paths Yk R_Yk --given A B C G H N S T W [--open]
    amr-mdag implications [--recorded]                  testable implications of the graph
    amr-mdag recover --target Yk [--order Yj1 ... Yk] [--covariates A B C G H N S T W]
    amr-mdag conditions [--node Yk] [--testable] [--csv out.csv]   every minimal independence
    amr-mdag viz [--out explorer.html] [--open] [--statement "..."]  interactive explorer
    amr-mdag figure out.pdf --statement "..."           figure as .svg or .pdf (needs Node.js)
    amr-mdag export                                     DAGitty text
    amr-mdag analysis-table data/processed/<run> --out table.csv   one column per node, for the Data tab
    amr-mdag serve --data ECU=table.csv [--data ...] [--open]   the explorer with a local server for large tables
    amr-mdag pipeline plan|site|combine|report|run|slurm study.toml   the end-to-end, multi-site pipeline (HPC)
    amr-mdag observed table.csv [--by site]             which columns are fully observed, partially observed or mostly missing
    amr-mdag observation-summary [--out reports/observation_summary]
                                                        what is fully observed, partially observed or not
                                                        measured, per node and site, and what drives it
    amr-mdag check-data data/processed/<run> [--truth 0.128] [--out report.md]
                                                        test the graph on data with DAGitty (needs R),
                                                        then recover the prevalence of --target
    amr-mdag meropenem-analysis | meropenem-tests | cascade-screen | cascade-families |
             family-analysis | measurement-design | nursing-check | family-combine | config | preflight

Choose the graph with --model M1|M2|M3 and --upstream N (default 4), or --file path.txt.
"""

from __future__ import annotations

import sys

import amr_identifiability  # noqa: F401  (registers the AMR models with the explorer)
from mgraph_explorer import cli as _cli

from amr_identifiability.models import MODEL_NAMES, build_model


def _upstream(parser) -> None:
    parser.add_argument("--upstream", type=int, default=4, help="number of upstream antibiotics (default 4)")


def _explorer(args):
    from mgraph_explorer.viz import Explorer

    # the explorer opens on the meropenem family unless an earlier model is asked for by name; a
    # statement or node opens the first built-in model that has its nodes (Explorer does this)
    chosen = any(a.split("=")[0] in ("--model", "--upstream") for a in getattr(args, "argv", []))
    select = f"{args.graph_name}-{args.upstream}" if chosen else None
    graphs = None
    if args.upstream not in (1, 4):
        graphs = [build_model(name, args.upstream) for name in MODEL_NAMES]
        select = args.graph_name if chosen else None
    return Explorer(graphs, select=select, statement=args.statement, node=args.node)


SOURCE = _cli.GraphSource(MODEL_NAMES, "M1", lambda name, args: build_model(name, args.upstream), option="--model",
                          help="the AMR model", add_options=_upstream, explorer=_explorer, target="Yk")


def build_parser():
    from amr_identifiability.commands import data, families, pipeline, production

    return _cli.build_parser(SOURCE, prog="amr-mdag", description=__doc__,
                             extra=(data.register, pipeline.register, families.register, production.register))


def main(argv: list[str] | None = None) -> int:
    return _cli.main(argv, build_parser())


if __name__ == "__main__":
    sys.exit(main())
