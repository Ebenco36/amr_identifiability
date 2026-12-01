
"""Diagnose Cascade eligibility mismatches without publishing an export.

Place alongside build_ecoli_opportunities.py.
Reads the same cohort files and reference mappings.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import tempfile

from collections import defaultdict
from pathlib import Path

from build_ecoli_opportunities import (
    ARMDEcoliOpportunityBuilder,
    SITES,
)


class EcoliEligibilityDiagnostics:
    """Rebuild SQL tables and decompose eligibility exclusions."""

    EXPECTED_INTRINSIC = 627_176
    EXPECTED_OPERATIONAL = 1_735_328
    EXPECTED_OBSERVED = 2_475_967

    def __init__(
        self,
        builder: ARMDEcoliOpportunityBuilder,
        out: Path,
    ):
        self.builder = builder
        self.out = Path(out)

    @staticmethod
    def write_csv(
        path: Path,
        rows: list[dict],
        columns: list[str],
    ) -> None:
        with path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=columns,
            )
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def decompose(
        db: sqlite3.Connection,
    ) -> tuple[list[dict], list[dict], list[dict], dict]:
        # Unique culture episodes per site and five-year era.
        strata = db.execute(
            """
            SELECT site, era, COUNT(*) AS n
            FROM episodes
            GROUP BY site, era
            ORDER BY site, era
            """
        ).fetchall()

        # Identify which of the 46 antibiotics
        # match the intrinsic exclusion reference.
        drugs = db.execute(
            """
            SELECT
                d.antibiotic,
                CASE
                    WHEN i.antibiotic IS NULL
                    THEN 0 ELSE 1
                END
            FROM drugs d
            LEFT JOIN intrinsic i
              ON i.antibiotic = d.antibiotic
            ORDER BY d.antibiotic
            """
        ).fetchall()

        # Observed support for each site-era-antibiotic.
        operational = {
            (site, era, antibiotic): int(n)
            for site, era, antibiotic, n in db.execute(
                """
                SELECT
                    site,
                    era,
                    antibiotic,
                    observed_episodes
                FROM operational
                """
            )
        }

        site_era = defaultdict(
            lambda: defaultdict(int)
        )

        by_drug = defaultdict(
            lambda: defaultdict(int)
        )

        cells = []

        # Small cross-product:
        # ~46 antibiotics x a few site-era strata.
        # No millions-of-rows Cartesian product.
        for drug, is_intrinsic in drugs:
            for site, era, episode_count in strata:
                support = operational.get(
                    (site, era, drug),
                    0,
                )

                initial = int(episode_count)

                biological = (
                    initial if is_intrinsic else 0
                )

                op_missing = (
                    initial
                    if (
                        not is_intrinsic
                        and support == 0
                    )
                    else 0
                )

                eligible = (
                    initial
                    if (
                        not is_intrinsic
                        and support > 0
                    )
                    else 0
                )

                cells.append({
                    "site": site,
                    "era": era,
                    "antibiotic": drug,
                    "episodes": initial,
                    "is_intrinsic": int(is_intrinsic),
                    "operationally_supported": int(
                        support > 0
                    ),
                    "intrinsic_excluded": biological,
                    "operational_excluded": op_missing,
                    "eligible_opportunities": eligible,
                    "observed_ast_episodes": support,
                })

                contributions = {
                    "initial_grid": initial,
                    "intrinsic_excluded": biological,
                    "operational_excluded": op_missing,
                    "eligible_opportunities": eligible,
                    "observed_ast_episodes": (
                        support
                        if not is_intrinsic
                        else 0
                    ),
                }

                for key, value in contributions.items():
                    site_era[
                        (site, era)
                    ][key] += value

                    by_drug[drug][key] += value

                by_drug[drug][
                    "is_intrinsic"
                ] = int(is_intrinsic)

        by_site_era = [
            {
                "site": site,
                "era": era,
                **dict(summary),
            }
            for (site, era), summary
            in sorted(site_era.items())
        ]

        by_antibiotic = [
            {
                "antibiotic": drug,
                **dict(summary),
            }
            for drug, summary
            in sorted(by_drug.items())
        ]

        totals = {
            key: sum(
                row.get(key, 0)
                for row in by_site_era
            )
            for key in (
                "initial_grid",
                "intrinsic_excluded",
                "operational_excluded",
                "eligible_opportunities",
                "observed_ast_episodes",
            )
        }

        totals[
            "intrinsic_excluded_antibiotics"
        ] = sum(
            int(is_intrinsic)
            for _, is_intrinsic in drugs
        )

        totals["antibiotics_in_pool"] = len(drugs)

        # Independent check: count directly observed,
        # biologically eligible episode-drug outcomes.
        totals[
            "observed_eligible_direct_ast_sql"
        ] = db.execute(
            """
            SELECT COUNT(*)
            FROM ast a
            LEFT JOIN intrinsic i
              ON i.antibiotic = a.antibiotic
            WHERE a.valid_rows > 0
              AND i.antibiotic IS NULL
            """
        ).fetchone()[0]

        assert totals["initial_grid"] == (
            sum(n for _, _, n in strata)
            * len(drugs)
        )

        assert (
            totals["intrinsic_excluded"]
            + totals["operational_excluded"]
            + totals["eligible_opportunities"]
            == totals["initial_grid"]
        )

        assert (
            totals["observed_eligible_direct_ast_sql"]
            == totals["observed_ast_episodes"]
        )

        return (
            by_site_era,
            by_antibiotic,
            cells,
            totals,
        )

    def run(self) -> None:
        self.out.mkdir(
            parents=True,
            exist_ok=True,
        )

        with tempfile.TemporaryDirectory(
            prefix="eligibility_diag_",
            dir=self.out,
        ) as scratch:
            db = sqlite3.connect(
                str(
                    Path(scratch)
                    / "audit.sqlite"
                )
            )

            try:
                self.builder._setup_database(db)

                self.builder._ingest_cohorts(db)

                reproduction, _ = (
                    self.builder._build_eligibility(db)
                )

                (
                    site_era,
                    drugs,
                    cells,
                    totals,
                ) = self.decompose(db)

            finally:
                db.close()

        self.write_csv(
            self.out / "by_site_era.csv",
            site_era,
            [
                "site",
                "era",
                "initial_grid",
                "intrinsic_excluded",
                "operational_excluded",
                "eligible_opportunities",
                "observed_ast_episodes",
            ],
        )

        self.write_csv(
            self.out / "by_antibiotic.csv",
            drugs,
            [
                "antibiotic",
                "initial_grid",
                "intrinsic_excluded",
                "operational_excluded",
                "eligible_opportunities",
                "observed_ast_episodes",
                "is_intrinsic",
            ],
        )

        self.write_csv(
            self.out / "by_site_era_antibiotic.csv",
            cells,
            [
                "site",
                "era",
                "antibiotic",
                "episodes",
                "is_intrinsic",
                "operationally_supported",
                "observed_ast_episodes",
                "intrinsic_excluded",
                "operational_excluded",
                "eligible_opportunities",
            ],
        )

        result = {
            "reproduction": reproduction,
            "totals": totals,
            "original_cascade": {
                "intrinsic_excluded":
                    self.EXPECTED_INTRINSIC,
                "operational_excluded":
                    self.EXPECTED_OPERATIONAL,
                "observed_eligible_direct_ast":
                    self.EXPECTED_OBSERVED,
            },
            "differences": {
                "intrinsic": (
                    totals["intrinsic_excluded"]
                    - self.EXPECTED_INTRINSIC
                ),
                "operational": (
                    totals["operational_excluded"]
                    - self.EXPECTED_OPERATIONAL
                ),
                "observed_eligible_ast": (
                    totals[
                        "observed_eligible_direct_ast_sql"
                    ]
                    - self.EXPECTED_OBSERVED
                ),
            },
        }

        (
            self.out / "summary.json"
        ).write_text(
            json.dumps(
                result,
                indent=2,
                default=int,
            ) + "\n",
            encoding="utf-8",
        )

        print(
            json.dumps(
                {
                    "totals": totals,
                    "differences": result["differences"],
                },
                indent=2,
            )
        )

        print(
            f"Reports written to {self.out}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    for site in SITES:
        parser.add_argument(
            f"--{site}",
            type=Path,
            required=True,
        )

    parser.add_argument(
        "--intrinsic",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--antibiotic-map",
        type=Path,
    )

    parser.add_argument(
        "--assay-exclusions",
        type=Path,
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "reports/audit/step02/diagnostics"
        ),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=25_000,
    )

    args = parser.parse_args()

    builder = ARMDEcoliOpportunityBuilder(
        roots={
            site: getattr(args, site)
            for site in SITES
        },
        intrinsic=args.intrinsic,
        output=(
            args.out / "not_published.csv"
        ),
        antibiotic_map=args.antibiotic_map,
        assay_exclusions=args.assay_exclusions,
        batch_size=args.batch_size,
        strict=True,
    )

    EcoliEligibilityDiagnostics(
        builder,
        args.out,
    ).run()


if __name__ == "__main__":
    main()
