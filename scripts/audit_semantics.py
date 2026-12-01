
"""ARMD Stage 1B: raw value and AST row-context audit.

Read-only, chunked, cross-site.
No AST missingness indicators are inferred at this stage.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


class ARMDValueSemanticsAuditor:
    TARGETS = {
        "cohort": (
            "order_proc_id_coded",
            "was_positive",
            "organism",
            "antibiotic",
            "susceptibility",
            "ordering_mode",
            "culture_description",
        ),
        "demographics": (
            "order_proc_id_coded",
            "age",
            "gender",
        ),
        "adi_scores": (
            "order_proc_id_coded",
            "adi_score",
            "adi_state_rank",
        ),
        "ward_info": (
            "order_proc_id_coded",
            "hosp_ward_IP",
            "hosp_ward_OP",
            "hosp_ward_ER",
            "hosp_ward_ICU",
        ),
        "labs": (
            "order_proc_id_coded",
            "Period_Day",
            "median_cr",
            "median_lactate",
        ),
    }

    WARD = (
        "hosp_ward_IP",
        "hosp_ward_OP",
        "hosp_ward_ER",
        "hosp_ward_ICU",
    )

    def __init__(
        self,
        inventory: Path,
        roots: dict[str, Path],
        chunk_size: int = 50_000,
    ):
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")

        self.inventory = inventory
        self.roots = {
            name: root.resolve()
            for name, root in roots.items()
        }
        self.chunk_size = chunk_size

    @staticmethod
    def classify_tokens(series: pd.Series) -> pd.Series:
        """Keep distinct representations of missing values."""

        normalised = (
            series.fillna("")
            .astype("string")
            .str.strip()
            .str.casefold()
        )

        result = pd.Series(
            "value",
            index=series.index,
            dtype="string",
        )

        categories = {
            "": "blank",
            "null": "literal_null",
            "none": "literal_none",
            "nan": "literal_nan",
            "na": "review_na",
            "n/a": "review_n_slash_a",
            "\\n": "review_backslash_n",
        }

        for token, category in categories.items():
            result.loc[normalised.eq(token)] = category

        return result

    @classmethod
    def present(cls, series: pd.Series) -> pd.Series:
        """Only unambiguous non-placeholder values count."""

        return cls.classify_tokens(series).eq("value")

    @staticmethod
    def positivity(series: pd.Series) -> pd.Series:
        """Classify the raw culture positivity flag."""

        values = (
            series.fillna("")
            .str.strip()
            .str.casefold()
        )

        result = pd.Series(
            "other_or_missing",
            index=series.index,
            dtype="string",
        )

        result.loc[
            values.isin(["1", "true", "t", "yes"])
        ] = "positive"

        result.loc[
            values.isin(["0", "false", "f", "no"])
        ] = "negative"

        return result

    def run(self, output_dir: Path) -> None:
        inventory = pd.read_csv(
            self.inventory,
            dtype="string",
        )

        required_columns = {
            "site",
            "table",
            "source_file",
        }

        if not required_columns.issubset(
            inventory.columns
        ):
            missing = required_columns - set(
                inventory.columns
            )
            raise ValueError(
                f"Inventory missing columns: {sorted(missing)}"
            )

        token_counts = defaultdict(int)
        contexts = Counter()
        ward_patterns = Counter()
        susceptibility_values = Counter()
        included_tables = set()

        for record in inventory.itertuples(index=False):
            site = str(record.site)
            table = str(record.table)

            if table not in self.TARGETS:
                continue

            if site not in self.roots:
                raise ValueError(
                    f"Missing source root for {site}"
                )

            root = self.roots[site]
            path = (
                root / str(record.source_file)
            ).resolve()

            if (
                not path.is_relative_to(root)
                or not path.is_file()
            ):
                raise ValueError(
                    f"Missing or unsafe source path: {path}"
                )

            if (site, table) in included_tables:
                raise ValueError(
                    f"Duplicate table mapping: {site}/{table}"
                )

            included_tables.add((site, table))

            header = pd.read_csv(
                path,
                nrows=0,
                encoding="utf-8-sig",
            ).columns.tolist()

            wanted = [
                name
                for name in self.TARGETS[table]
                if name in header
            ]

            if table == "cohort":
                essential = {
                    "was_positive",
                    "organism",
                    "antibiotic",
                    "susceptibility",
                }

                if not essential.issubset(wanted):
                    raise ValueError(
                        f"Incomplete cohort schema: {site}"
                    )

            reader = pd.read_csv(
                path,
                usecols=wanted,
                dtype="string",
                keep_default_na=False,
                na_filter=False,
                chunksize=self.chunk_size,
                encoding="utf-8-sig",
                on_bad_lines="error",
            )

            for chunk in reader:
                # 1. Inspect literal placeholder encoding.
                for column in wanted:
                    counts = self.classify_tokens(
                        chunk[column]
                    ).value_counts(dropna=False)

                    for token_class, count in counts.items():
                        key = (
                            site,
                            table,
                            column,
                            str(token_class),
                        )
                        token_counts[key] += int(count)

                # 2. Distinguish culture-row contexts.
                if table == "cohort":
                    frame = pd.DataFrame({
                        "positivity": self.positivity(
                            chunk["was_positive"]
                        ),
                        "organism": self.present(
                            chunk["organism"]
                        ),
                        "antibiotic": self.present(
                            chunk["antibiotic"]
                        ),
                        "susceptibility": self.present(
                            chunk["susceptibility"]
                        ),
                    })

                    grouped = frame.groupby(
                        list(frame.columns),
                        dropna=False,
                    ).size()

                    for key, count in grouped.items():
                        contexts[
                            (
                                site,
                                str(key[0]),
                                bool(key[1]),
                                bool(key[2]),
                                bool(key[3]),
                            )
                        ] += int(count)

                    values = (
                        chunk["susceptibility"]
                        .str.strip()
                        .str.casefold()
                        .value_counts()
                    )

                    for value, count in values.items():
                        susceptibility_values[
                            (
                                site,
                                "susceptibility",
                                str(value),
                            )
                        ] += int(count)

                # 3. Inspect ward indicator combinations.
                if (
                    table == "ward_info"
                    and set(self.WARD).issubset(wanted)
                ):
                    flags = chunk[
                        list(self.WARD)
                    ].apply(
                        lambda col: (
                            col.str.strip().str.casefold()
                        )
                    )

                    valid = flags.isin(
                        ["0", "1"]
                    ).all(axis=1)

                    active = flags.eq("1").sum(axis=1)

                    ward_patterns[
                        (site, "unrecognised_flag")
                    ] += int((~valid).sum())

                    ward_patterns[
                        (site, "zero_active")
                    ] += int(
                        (valid & active.eq(0)).sum()
                    )

                    ward_patterns[
                        (site, "one_active")
                    ] += int(
                        (valid & active.eq(1)).sum()
                    )

                    ward_patterns[
                        (site, "multiple_active")
                    ] += int(
                        (valid & active.gt(1)).sum()
                    )

            print(f"Audited {site}: {table}")

        required_tables = {
            "cohort",
            "demographics",
            "adi_scores",
            "ward_info",
        }

        for site in self.roots:
            present_tables = {
                table
                for observed_site, table in included_tables
                if observed_site == site
            }

            missing = required_tables - present_tables

            if missing:
                raise ValueError(
                    f"Missing tables at {site}: "
                    f"{sorted(missing)}"
                )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        pd.DataFrame(
            [
                (site, table, column, category, count)
                for (
                    site,
                    table,
                    column,
                    category,
                ), count in sorted(token_counts.items())
            ],
            columns=[
                "site",
                "table",
                "column",
                "token_class",
                "rows",
            ],
        ).to_csv(
            output_dir / "token_classes.csv",
            index=False,
        )

        pd.DataFrame(
            [
                (
                    site,
                    positive,
                    organism,
                    antibiotic,
                    susceptibility,
                    count,
                )
                for (
                    site,
                    positive,
                    organism,
                    antibiotic,
                    susceptibility,
                ), count in sorted(contexts.items())
            ],
            columns=[
                "site",
                "positivity",
                "organism_present",
                "antibiotic_present",
                "susceptibility_present",
                "rows",
            ],
        ).to_csv(
            output_dir / "cohort_row_context.csv",
            index=False,
        )

        pd.DataFrame(
            [
                (site, pattern, count)
                for (
                    site,
                    pattern,
                ), count in sorted(ward_patterns.items())
            ],
            columns=[
                "site",
                "ward_flag_pattern",
                "rows",
            ],
        ).to_csv(
            output_dir / "ward_flag_patterns.csv",
            index=False,
        )

        pd.DataFrame(
            [
                (site, field, value, count)
                for (
                    site,
                    field,
                    value,
                ), count in sorted(
                    susceptibility_values.items()
                )
            ],
            columns=[
                "site",
                "column",
                "normalised_value",
                "rows",
            ],
        ).to_csv(
            output_dir / "susceptibility_values.csv",
            index=False,
        )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--inventory",
        type=Path,
        default=Path(
            "reports/audit/step01/source_tables.csv"
        ),
    )

    for site in ("stanford", "ecuh", "utsw"):
        parser.add_argument(
            f"--{site}",
            required=True,
            type=Path,
        )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/audit/step01b"),
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=50_000,
    )

    args = parser.parse_args()

    auditor = ARMDValueSemanticsAuditor(
        inventory=args.inventory,
        roots={
            site: getattr(args, site)
            for site in (
                "stanford",
                "ecuh",
                "utsw",
            )
        },
        chunk_size=args.chunk_size,
    )

    auditor.run(args.out)


if __name__ == "__main__":
    main()
