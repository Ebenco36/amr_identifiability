
"""Stage 1: audit all ARMD source tables without modifying them.

Purpose
-------
Determine raw table availability and column-level completeness.
Do not infer clinical-history completeness or m-DAG observability.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class SiteSource:
    """Location of one original ARMD dataset."""

    name: str
    root: Path


class ARMDSourceAuditor:
    """Full-row, memory-bounded inventory of ARMD CSV data."""

    # Do not include "NA" because it may be a valid category.
    NULL_TOKENS = frozenset({
        "",
        "null",
        "none",
        "nan",
    })

    REQUIRED = frozenset({
        "cohort",
        "demographics",
        "ward_info",
    })

    ALIASES = {
        "priorprocedures": "prior_procedures",
    }

    def __init__(
        self,
        sites: list[SiteSource],
        chunk_size: int = 50_000,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        names = [site.name for site in sites]

        if len(names) != len(set(names)):
            raise ValueError("Duplicate site names")

        self.sites = sites
        self.chunk_size = chunk_size

    @classmethod
    def table_name(cls, path: Path) -> str:
        """Normalise source filenames across institutions."""

        name = re.sub(
            r"^\d+_",
            "",
            path.stem.lower(),
        )

        name = re.sub(
            r"^microbiology_cultures_",
            "",
            name,
        )

        return cls.ALIASES.get(name, name)

    @staticmethod
    def checksum(path: Path) -> str:
        """Calculate a reproducible source-file fingerprint."""

        digest = hashlib.sha256()

        with path.open("rb") as stream:
            for block in iter(
                lambda: stream.read(1024 * 1024),
                b"",
            ):
                digest.update(block)

        return digest.hexdigest()

    @staticmethod
    def check_header(path: Path) -> list[str]:
        """Reject empty or duplicate CSV column names."""

        with path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as stream:
            header = next(csv.reader(stream), [])

        if not header or any(
            not column.strip() for column in header
        ):
            raise ValueError(
                f"Empty or unnamed column in {path.name}"
            )

        if len(header) != len(set(header)):
            raise ValueError(
                f"Duplicate column names in {path.name}"
            )

        return header

    def scan(
        self,
        site: str,
        root: Path,
        path: Path,
    ) -> tuple[dict, list[dict]]:
        """Scan every row and count missing source values."""

        header = self.check_header(path)

        missing_counts = {
            column: 0
            for column in header
        }

        total_rows = 0

        # String loading avoids accidental numeric/date coercion.
        # Chunking avoids loading the full table into memory.
        for chunk in pd.read_csv(
            path,
            dtype="string",
            encoding="utf-8-sig",
            keep_default_na=False,
            na_filter=False,
            chunksize=self.chunk_size,
            on_bad_lines="error",
        ):
            total_rows += len(chunk)

            for column in header:
                values = (
                    chunk[column]
                    .str.strip()
                    .str.casefold()
                )

                missing_counts[column] += int(
                    values.isin(self.NULL_TOKENS).sum()
                )

        metadata = {
            "site": site,
            "table": self.table_name(path),
            "source_file": path.relative_to(root).as_posix(),
            "rows": total_rows,
            "columns": len(header),
            "sha256": self.checksum(path),
        }

        profiles = []

        for column in header:
            missing = missing_counts[column]

            if total_rows == 0:
                status = "empty_table"
            elif missing == total_rows:
                status = "all_null_in_source_rows"
            elif missing == 0:
                status = "no_null_in_source_rows"
            else:
                status = "some_null_in_source_rows"

            profiles.append({
                "site": site,
                "table": metadata["table"],
                "column": column,
                "rows": total_rows,
                "null_rows": missing,
                "non_null_rows": total_rows - missing,
                "null_fraction": (
                    round(missing / total_rows, 6)
                    if total_rows
                    else None
                ),
                "raw_status": status,
            })

        return metadata, profiles

    def run(self, output: Path) -> None:
        """Audit the supplied institutions and write reports."""

        tables = []
        columns = []

        for source in self.sites:
            root = source.root.resolve()

            if not root.is_dir():
                raise FileNotFoundError(
                    f"Site directory not found: {root}"
                )

            paths = sorted(root.rglob("*.csv"))

            if not paths:
                raise FileNotFoundError(
                    f"No CSV files found for {source.name}"
                )

            table_names = [
                self.table_name(path)
                for path in paths
            ]

            if len(table_names) != len(set(table_names)):
                raise ValueError(
                    f"Multiple files map to the same table "
                    f"at {source.name}"
                )

            for table in sorted(
                self.REQUIRED - set(table_names)
            ):
                raise ValueError(
                    f"Required table missing at "
                    f"{source.name}: {table}"
                )

            for path in paths:
                metadata, profiles = self.scan(
                    site=source.name,
                    root=root,
                    path=path,
                )

                tables.append(metadata)
                columns.extend(profiles)

                print(
                    f"{source.name}: "
                    f"{metadata['table']} — "
                    f"{metadata['rows']:,} rows"
                )

        output.mkdir(
            parents=True,
            exist_ok=True,
        )

        pd.DataFrame(tables).to_csv(
            output / "source_tables.csv",
            index=False,
        )

        pd.DataFrame(columns).to_csv(
            output / "source_columns.csv",
            index=False,
        )

        manifest = {
            "stage": "01_raw_inventory",
            "analysis_unit": (
                "source_table_row_NOT_culture_episode"
            ),
            "null_tokens": sorted(self.NULL_TOKENS),
            "sites": [
                source.name
                for source in self.sites
            ],
            "tables_scanned": len(tables),
            "columns_profiled": len(columns),
            "warning": (
                "Zero raw nulls does not establish "
                "complete clinical ascertainment."
            ),
        }

        (output / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Full-row ARMD source inventory"
    )

    for name in ("stanford", "ecuh", "utsw"):
        parser.add_argument(
            f"--{name}",
            type=Path,
            required=True,
        )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/audit/step01"),
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=50_000,
    )

    args = parser.parse_args()

    auditor = ARMDSourceAuditor(
        sites=[
            SiteSource(
                name,
                getattr(args, name),
            )
            for name in ("stanford", "ecuh", "utsw")
        ],
        chunk_size=args.chunk_size,
    )

    auditor.run(args.out)


if __name__ == "__main__":
    main()
