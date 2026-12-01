
"""Build an audit-ready, eligible E. coli episode–antibiotic CSV from raw ARMD.

The 46-drug universe is built from direct S/I/R records after therapeutic
assay exclusions.

Intrinsic and interpretative exclusions remove opportunities, not drugs.

Operational availability requires at least one directly observed S/I/R
result per site and five-year era.

Absent/inconclusive results do not establish whether an antibiotic was
actually tested, suppressed or omitted during reporting.

The output is published only after strict Cascade reproduction checks
pass, unless --allow-baseline-mismatch is explicitly supplied.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sqlite3
import tempfile

from collections import Counter
from datetime import datetime
from pathlib import Path


# ============================================================
# 1. CONFIGURATION AND EXPECTED CASCADE RESULTS
# ============================================================

SITES = (
    "stanford",
    "ecuh",
    "utsw",
)

KEY = (
    "anon_id",
    "pat_enc_csn_id_coded",
    "order_proc_id_coded",
)

EXPECTED_EPISODES = {
    "stanford": 61_364,
    "ecuh": 56_136,
    "utsw": 39_294,
}

EXPECTED = {
    "episodes": 156_794,
    "antibiotics": 46,
    "initial_grid": 7_212_524,
    "biological_excluded": 627_176,
    "operational_excluded": 1_735_328,
    "eligible_opportunities": 4_850_020,
    "observed_eligible_ast": 2_475_967,
}

MISSING = frozenset({
    "",
    "null",
    "none",
    "nan",
    "n/a",
    "na",
})

# Crucial UTSW correction:
# ESBL ESCHERICHIA COLI is an E. coli phenotype annotation,
# not a different species.
ECOLI = re.compile(
    r"^(?:esbl\s+)?"
    r"(?:escherichia\s+coli|e\.\s*coli)"
    r"(?:\b|$)",
    re.IGNORECASE,
)

OUTPUT_COLUMNS = (
    "source_site",
    *KEY,
    "order_time_jittered",
    "organism",
    "antibiotic",
    "is_eligible",
    "ast_observed",
    "ast_interpretation",
    "ast_conflict",
    "raw_ast_rows",
    "noninterpretable_rows",
    "era",
)


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def norm(value: object) -> str:
    """Normalise source values for comparisons."""

    return re.sub(
        r"\s+",
        " ",
        str(value or "").strip(),
    ).casefold()


def is_ecoli(value: object) -> bool:
    """Recognise E. coli, including ESBL phenotype annotations."""

    return bool(
        ECOLI.match(
            str(value or "").strip()
        )
    )


def positive(value: object) -> bool:
    """Interpret source positive-culture indicators."""

    return norm(value) in {
        "1",
        "true",
        "t",
        "yes",
    }


def sir(value: object) -> str:
    """Map directly recorded AST interpretations to S/I/R.

    Other values, including inconclusive and NULL,
    are not considered directly observed S/I/R results.
    """

    return {
        "s": "S",
        "susceptible": "S",

        "i": "I",
        "intermediate": "I",

        "r": "R",
        "resistant": "R",
    }.get(
        norm(value),
        "-",
    )


def read_timestamp(
    value: object,
) -> tuple[str, str]:
    """Validate shifted timestamp and assign its five-year era.

    Preserve the source's shifted timestamp representation.
    Do not attempt to reverse de-identification date shifts.
    """

    original = str(
        value or ""
    ).strip()

    if norm(original) in MISSING:
        raise ValueError(
            "Missing shifted culture timestamp"
        )

    try:
        parsed = datetime.fromisoformat(
            original.replace(
                "Z",
                "+00:00",
            )
        )

    except ValueError as exc:
        raise ValueError(
            "Unparseable culture timestamp: "
            f"{original!r}"
        ) from exc

    start = (
        parsed.year // 5
    ) * 5

    era = (
        f"{start}-{start + 4}"
    )

    return original, era


def sha256(
    path: Path,
) -> str:
    """Calculate SHA-256 for immutable input provenance."""

    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def read_reference(
    path: Path,
    required: tuple[str, ...],
) -> list[dict[str, str]]:
    """Read a comma- or semicolon-separated reference file."""

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as stream:

        first = stream.readline()

        stream.seek(0)

        delimiter = (
            ";"
            if first.count(";")
            > first.count(",")
            else ","
        )

        reader = csv.DictReader(
            stream,
            delimiter=delimiter,
        )

        if (
            not reader.fieldnames
            or len(set(reader.fieldnames))
            != len(reader.fieldnames)
        ):
            raise ValueError(
                f"Invalid reference header: {path}"
            )

        missing_columns = (
            set(required)
            - set(reader.fieldnames)
        )

        if missing_columns:
            raise ValueError(
                f"{path}: missing columns "
                f"{missing_columns}"
            )

        return list(reader)


# ============================================================
# 3. MAIN BUILDER CLASS
# ============================================================

class ARMDEcoliOpportunityBuilder:
    """Build the eligible E. coli opportunity space.

    The builder:

    1. Reads cohort files incrementally.
    2. Harmonises E. coli and antibiotic labels.
    3. Stores episodes and AST rows in disk-backed SQLite.
    4. Deduplicates episode-antibiotic results.
    5. Constructs biological and operational eligibility.
    6. Validates the Cascade denominator.
    7. Exports the eligible opportunity table.

    It does not load all raw AST rows into Python memory.
    """

    def __init__(
        self,
        *,
        roots: dict[str, Path],
        intrinsic: Path,
        out: Path,
        antibiotic_map: Path | None = None,
        assay_exclusions: Path | None = None,
        interpretability_exclusions: Path | None = None,
        batch_size: int = 25_000,
        strict: bool = True,
    ) -> None:

        if (
            set(roots) != set(SITES)
            or batch_size < 1
        ):
            raise ValueError(
                "Provide all three sites and "
                "batch_size >= 1"
            )

        self.roots = {
            site: Path(path).resolve()
            for site, path in roots.items()
        }

        self.intrinsic_path = (
            Path(intrinsic).resolve()
        )

        self.out = Path(out).resolve()

        self.map_path = (
            Path(antibiotic_map).resolve()
            if antibiotic_map
            else None
        )

        self.assay_path = (
            Path(assay_exclusions).resolve()
            if assay_exclusions
            else None
        )

        self.interpret_path = (
            Path(
                interpretability_exclusions
            ).resolve()
            if interpretability_exclusions
            else None
        )

        self.batch_size = batch_size
        self.strict = strict

        self.cohort_paths: dict[
            str,
            Path,
        ] = {}

        self.source_stats: dict[
            str,
            dict,
        ] = {}

        self.raw_labels: Counter[
            tuple[str, str]
        ] = Counter()

        # References are loaded in this order so that
        # all subsequent eligibility operations use
        # canonical antibiotic names.
        self.map = self._load_map()

        self.assay_blocked = (
            self._load_assay_exclusions()
        )

        self.original_intrinsic = (
            self._load_original_intrinsic()
        )

        self.interpret_excluded = (
            self._load_interpretative()
        )

        overlap = (
            self.original_intrinsic
            & self.interpret_excluded
        )

        if overlap:
            raise ValueError(
                "Interpretative reference duplicates "
                "original intrinsic exclusions: "
                f"{sorted(overlap)}"
            )

        self.biologically_blocked = (
            self.original_intrinsic
            | self.interpret_excluded
        )

    # ========================================================
    # 4. ANTIBIOTIC HARMONISATION
    # ========================================================

    def _canonical(
        self,
        drug: object,
    ) -> str:
        """Map a source antibiotic name to its canonical name."""

        raw = norm(drug)

        return self.map.get(
            raw,
            raw,
        )

    def _load_map(
        self,
    ) -> dict[str, str]:

        if self.map_path is None:
            return {}

        mapping = {}

        rows = read_reference(
            self.map_path,
            (
                "raw_antibiotic",
                "canonical_antibiotic",
            ),
        )

        for row in rows:

            raw = norm(
                row["raw_antibiotic"]
            )

            canonical = norm(
                row["canonical_antibiotic"]
            )

            if (
                raw in MISSING
                or canonical in MISSING
            ):
                raise ValueError(
                    "Blank antibiotic mapping entry"
                )

            if (
                raw in mapping
                and mapping[raw] != canonical
            ):
                raise ValueError(
                    f"Conflicting antibiotic mapping: {raw}"
                )

            mapping[raw] = canonical

        return mapping

    # ========================================================
    # 5. ASSAY EXCLUSIONS
    # ========================================================

    def _load_assay_exclusions(
        self,
    ) -> set[str]:
        """Exclude screening and non-therapeutic assays."""

        if self.assay_path is None:
            return set()

        blocked = set()

        rows = read_reference(
            self.assay_path,
            (
                "antibiotic",
                "reason",
            ),
        )

        for row in rows:

            drug = self._canonical(
                row["antibiotic"]
            )

            reason = norm(
                row["reason"]
            )

            if (
                drug in MISSING
                or reason in MISSING
            ):
                raise ValueError(
                    "Assay exclusions require "
                    "antibiotic and reason"
                )

            blocked.add(drug)

        return blocked

    # ========================================================
    # 6. ORIGINAL INTRINSIC RESISTANCE REFERENCE
    # ========================================================

    def _load_original_intrinsic(
        self,
    ) -> set[str]:
        """Read original E. coli intrinsic exclusions."""

        rows = read_reference(
            self.intrinsic_path,
            (
                "microorganism",
                "antibiotic",
            ),
        )

        return {
            self._canonical(
                row["antibiotic"]
            )
            for row in rows
            if (
                is_ecoli(
                    row["microorganism"]
                )
                and norm(
                    row["antibiotic"]
                ) not in MISSING
            )
        }

    # ========================================================
    # 7. ADDITIONAL INTERPRETATIVE EXCLUSIONS
    # ========================================================

    def _load_interpretative(
        self,
    ) -> set[str]:
        """Load versioned organism-specific interpretative exclusions.

        These exclusions do not remove drugs from the
        initial 46-drug universe.

        They remove eligible episode-drug opportunities.
        """

        if self.interpret_path is None:
            return set()

        blocked = set()

        rows = read_reference(
            self.interpret_path,
            (
                "microorganism",
                "antibiotic",
                "reason",
            ),
        )

        for row in rows:

            organism = row[
                "microorganism"
            ]

            if not is_ecoli(organism):
                raise ValueError(
                    "Interpretative exclusions "
                    "must be specific to E. coli"
                )

            drug = self._canonical(
                row["antibiotic"]
            )

            reason = norm(
                row["reason"]
            )

            if (
                drug in MISSING
                or reason in MISSING
            ):
                raise ValueError(
                    "Interpretative exclusions "
                    "require antibiotic and reason"
                )

            if drug in blocked:
                raise ValueError(
                    "Duplicate interpretative "
                    f"exclusion: {drug}"
                )

            blocked.add(drug)

        if not blocked:
            raise ValueError(
                "Interpretative reference is empty"
            )

        return blocked

    # ========================================================
    # 8. LOCATE SITE-SPECIFIC COHORT FILES
    # ========================================================

    @staticmethod
    def find_cohort(
        root: Path,
    ) -> Path:
        """Locate exactly one cohort CSV per hospital."""

        if not root.is_dir():
            raise FileNotFoundError(root)

        matches = [
            path
            for path in root.rglob("*.csv")
            if re.fullmatch(
                r"(?:\d+_)?"
                r"microbiology_cultures_cohort\.csv",
                path.name,
                re.IGNORECASE,
            )
        ]

        if len(matches) != 1:
            raise ValueError(
                "Expected exactly one cohort CSV "
                f"in {root}; found {matches}"
            )

        return matches[0]

    # ========================================================
    # 9. INITIALISE SQLITE TABLES
    # ========================================================

    @staticmethod
    def setup(
        db: sqlite3.Connection,
    ) -> None:
        """Create disk-backed tables for episodes and AST."""

        db.executescript(
            """
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            PRAGMA temp_store=FILE;
            PRAGMA cache_size=-131072;

            CREATE TABLE episodes (
                id INTEGER PRIMARY KEY,

                site TEXT NOT NULL,
                anon_id TEXT NOT NULL,
                pat_enc_csn_id_coded TEXT NOT NULL,
                order_proc_id_coded TEXT NOT NULL,
                order_time_jittered TEXT NOT NULL,
                era TEXT NOT NULL,

                UNIQUE (
                    site,
                    anon_id,
                    pat_enc_csn_id_coded,
                    order_proc_id_coded,
                    order_time_jittered
                )
            );

            CREATE TABLE raw_ast (
                site TEXT NOT NULL,
                anon_id TEXT NOT NULL,
                pat_enc_csn_id_coded TEXT NOT NULL,
                order_proc_id_coded TEXT NOT NULL,
                order_time_jittered TEXT NOT NULL,
                antibiotic TEXT NOT NULL,
                interpretation TEXT NOT NULL
            );
            """
        )

    # ========================================================
    # 10. INGEST ALL THREE COHORT TABLES
    # ========================================================

    def ingest(
        self,
        db: sqlite3.Connection,
    ) -> None:
        """Stream E. coli episodes and AST rows into SQLite."""

        insert_episode = """
            INSERT OR IGNORE INTO episodes (
                site,
                anon_id,
                pat_enc_csn_id_coded,
                order_proc_id_coded,
                order_time_jittered,
                era
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """

        insert_ast = """
            INSERT INTO raw_ast (
                site,
                anon_id,
                pat_enc_csn_id_coded,
                order_proc_id_coded,
                order_time_jittered,
                antibiotic,
                interpretation
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """

        for site in SITES:

            path = self.find_cohort(
                self.roots[site]
            )

            self.cohort_paths[site] = path

            stats = Counter()

            episodes = []
            results = []

            with path.open(
                "r",
                encoding="utf-8-sig",
                newline="",
            ) as stream:

                reader = csv.DictReader(
                    stream
                )

                required = set(KEY) | {
                    "organism",
                    "antibiotic",
                    "susceptibility",
                    "was_positive",
                }

                if (
                    not reader.fieldnames
                    or not required.issubset(
                        reader.fieldnames
                    )
                ):
                    raise ValueError(
                        "Missing cohort columns "
                        f"at {site}: "
                        f"{required - set(reader.fieldnames or [])}"
                    )

                time_col = next(
                    (
                        column
                        for column in (
                            "order_time_jittered_utc",
                            "order_time_jittered",
                        )
                        if column in reader.fieldnames
                    ),
                    None,
                )

                if time_col is None:
                    raise ValueError(
                        "Missing culture timestamp "
                        f"column at {site}"
                    )

                with db:

                    for row in reader:

                        stats[
                            "all_source_rows"
                        ] += 1

                        if (
                            not positive(
                                row["was_positive"]
                            )
                            or not is_ecoli(
                                row["organism"]
                            )
                        ):
                            continue

                        stats[
                            "positive_ecoli_source_rows"
                        ] += 1

                        identities = tuple(
                            (
                                row[column] or ""
                            ).strip()
                            for column in KEY
                        )

                        if any(
                            norm(value) in MISSING
                            for value in identities
                        ):
                            raise ValueError(
                                "Missing E. coli "
                                "episode identifier "
                                f"at {site}"
                            )

                        shifted_time, era = (
                            read_timestamp(
                                row[time_col]
                            )
                        )

                        identity = (
                            site,
                            *identities,
                            shifted_time,
                        )

                        episodes.append(
                            (*identity, era)
                        )

                        raw_drug = norm(
                            row["antibiotic"]
                        )

                        if raw_drug not in MISSING:

                            self.raw_labels[
                                (
                                    site,
                                    raw_drug,
                                )
                            ] += 1

                            drug = self._canonical(
                                raw_drug
                            )

                            if drug in self.assay_blocked:

                                stats[
                                    "assay_rows_excluded"
                                ] += 1

                            else:

                                interpretation = sir(
                                    row["susceptibility"]
                                )

                                results.append(
                                    (
                                        *identity,
                                        drug,
                                        interpretation,
                                    )
                                )

                                stats[
                                    "ast_labelled_rows"
                                ] += 1

                        else:

                            stats[
                                "rows_without_antibiotic"
                            ] += 1

                        # Batch writes prevent unbounded
                        # Python list growth.
                        if (
                            len(episodes)
                            >= self.batch_size
                        ):

                            db.executemany(
                                insert_episode,
                                episodes,
                            )

                            episodes.clear()

                            if results:

                                db.executemany(
                                    insert_ast,
                                    results,
                                )

                                results.clear()

                    # Flush remaining rows.
                    if episodes:
                        db.executemany(
                            insert_episode,
                            episodes,
                        )

                    if results:
                        db.executemany(
                            insert_ast,
                            results,
                        )

            self.source_stats[
                site
            ] = dict(stats)

            print(
                f"{site}: "
                f"{stats['positive_ecoli_source_rows']:,} "
                "positive E. coli source rows"
            )

        # Aggregate at episode-antibiotic level.
        # A conflicting S/R or S/I/R combination
        # is retained as observed but flagged.
        db.executescript(
            """
            CREATE INDEX raw_ast_identity
            ON raw_ast (
                site,
                anon_id,
                pat_enc_csn_id_coded,
                order_proc_id_coded,
                order_time_jittered
            );

            CREATE TABLE ast AS

            SELECT
                e.id AS episode_id,
                r.antibiotic,

                COUNT(*) AS raw_rows,

                SUM(
                    CASE
                        WHEN r.interpretation
                        IN ('S', 'I', 'R')
                        THEN 1
                        ELSE 0
                    END
                ) AS valid_rows,

                SUM(
                    CASE
                        WHEN r.interpretation
                        NOT IN ('S', 'I', 'R')
                        THEN 1
                        ELSE 0
                    END
                ) AS noninterpretable_rows,

                COUNT(
                    DISTINCT CASE
                        WHEN r.interpretation
                        IN ('S', 'I', 'R')
                        THEN r.interpretation
                    END
                ) AS distinct_sir,

                MIN(
                    CASE
                        WHEN r.interpretation
                        IN ('S', 'I', 'R')
                        THEN r.interpretation
                    END
                ) AS result

            FROM raw_ast r

            JOIN episodes e
              ON r.site = e.site
             AND r.anon_id = e.anon_id
             AND r.pat_enc_csn_id_coded =
                 e.pat_enc_csn_id_coded
             AND r.order_proc_id_coded =
                 e.order_proc_id_coded
             AND r.order_time_jittered =
                 e.order_time_jittered

            GROUP BY
                e.id,
                r.antibiotic;

            CREATE UNIQUE INDEX ast_episode_drug
            ON ast (
                episode_id,
                antibiotic
            );

            DROP TABLE raw_ast;
            """
        )

    # ========================================================
    # 11. CONSTRUCT ELIGIBILITY AND VERIFY DENOMINATORS
    # ========================================================

    def construct(
        self,
        db: sqlite3.Connection,
    ) -> tuple[dict, str]:
        """Construct the original eligible opportunity population."""

        db.executescript(
            """
            CREATE TABLE drugs AS
            SELECT DISTINCT antibiotic
            FROM ast
            WHERE valid_rows > 0;

            CREATE UNIQUE INDEX drug_idx
            ON drugs (
                antibiotic
            );

            CREATE TABLE operational AS

            SELECT
                e.site,
                e.era,
                a.antibiotic,
                COUNT(*) AS observed_episodes

            FROM ast a

            JOIN episodes e
              ON a.episode_id = e.id

            WHERE a.valid_rows > 0

            GROUP BY
                e.site,
                e.era,
                a.antibiotic;

            CREATE UNIQUE INDEX operational_idx
            ON operational (
                site,
                era,
                antibiotic
            );

            CREATE TABLE biological_exclusions (
                antibiotic TEXT PRIMARY KEY,
                origin TEXT NOT NULL
            );
            """
        )

        # Separate provenance of original intrinsic
        # and additional interpretative exclusions.
        db.executemany(
            """
            INSERT INTO biological_exclusions
            VALUES (?, ?)
            """,
            [
                (
                    antibiotic,
                    "original_intrinsic",
                )
                for antibiotic in sorted(
                    self.original_intrinsic
                )
            ]
            +
            [
                (
                    antibiotic,
                    "interpretative_extension",
                )
                for antibiotic in sorted(
                    self.interpret_excluded
                )
            ],
        )

        count_by_site = dict(
            db.execute(
                """
                SELECT site, COUNT(*)
                FROM episodes
                GROUP BY site
                """
            ).fetchall()
        )

        n_episodes = sum(
            count_by_site.values()
        )

        n_drugs = db.execute(
            """
            SELECT COUNT(*)
            FROM drugs
            """
        ).fetchone()[0]

        n_initial = (
            n_episodes * n_drugs
        )

        # Each biologically excluded antibiotic
        # contributes one excluded opportunity per episode.
        n_bio = db.execute(
            """
            SELECT COUNT(*)
            FROM drugs d

            JOIN biological_exclusions b
              USING (antibiotic)
            """
        ).fetchone()[0] * n_episodes

        # Operational exclusions are counted only
        # after biological exclusions, avoiding
        # double-counting.
        n_op = db.execute(
            """
            WITH strata AS (
                SELECT
                    site,
                    era,
                    COUNT(*) AS n

                FROM episodes

                GROUP BY
                    site,
                    era
            )

            SELECT COALESCE(
                SUM(s.n),
                0
            )

            FROM strata s

            CROSS JOIN drugs d

            LEFT JOIN biological_exclusions b
              ON b.antibiotic = d.antibiotic

            LEFT JOIN operational o
              ON o.site = s.site
             AND o.era = s.era
             AND o.antibiotic = d.antibiotic

            WHERE b.antibiotic IS NULL
              AND o.antibiotic IS NULL
            """
        ).fetchone()[0]

        n_eligible = (
            n_initial
            - n_bio
            - n_op
        )

        # Every directly observed, biologically eligible
        # episode-drug pair must be operationally supported
        # by construction.
        n_observed = db.execute(
            """
            SELECT COUNT(*)

            FROM ast a

            LEFT JOIN biological_exclusions b
              ON b.antibiotic = a.antibiotic

            WHERE a.valid_rows > 0
              AND b.antibiotic IS NULL
            """
        ).fetchone()[0]

        n_conflicts = db.execute(
            """
            SELECT COUNT(*)

            FROM ast a

            LEFT JOIN biological_exclusions b
              ON b.antibiotic = a.antibiotic

            WHERE a.valid_rows > 0
              AND a.distinct_sir > 1
              AND b.antibiotic IS NULL
            """
        ).fetchone()[0]

        actual = {
            "episodes": n_episodes,
            "antibiotics": n_drugs,
            "initial_grid": n_initial,
            "biological_excluded": n_bio,
            "operational_excluded": n_op,
            "eligible_opportunities": n_eligible,
            "observed_eligible_ast": n_observed,
        }

        errors = {
            key: {
                "actual": actual[key],
                "expected": expected,
            }
            for key, expected in EXPECTED.items()
            if actual[key] != expected
        }

        if count_by_site != EXPECTED_EPISODES:

            errors["episodes_by_site"] = {
                "actual": count_by_site,
                "expected": EXPECTED_EPISODES,
            }

        if n_observed > n_eligible:
            raise AssertionError(
                "Observed eligible AST exceeds "
                "eligible opportunity denominator"
            )

        # Record full provenance and reproduction results.
        diagnostics = {
            "matches_cascade": not errors,

            "actual": actual,
            "expected": EXPECTED,

            "episodes_by_site": count_by_site,

            "expected_episodes_by_site": (
                EXPECTED_EPISODES
            ),

            "differences": errors,

            "observed_with_conflicting_SIR": (
                n_conflicts
            ),

            "antibiotics_biologically_excluded_in_universe": [
                row[0]
                for row in db.execute(
                    """
                    SELECT d.antibiotic

                    FROM drugs d

                    JOIN biological_exclusions b
                      USING (antibiotic)

                    ORDER BY 1
                    """
                )
            ],

            "original_intrinsic_names": sorted(
                self.original_intrinsic
            ),

            "interpretative_extension_names": sorted(
                self.interpret_excluded
            ),

            "source_stats": (
                self.source_stats
            ),

            "cohort_sha256": {
                site: sha256(path)
                for site, path
                in self.cohort_paths.items()
            },

            "reference_sha256": {
                "intrinsic": sha256(
                    self.intrinsic_path
                ),

                "antibiotic_map": (
                    sha256(self.map_path)
                    if self.map_path
                    else None
                ),

                "assay_exclusions": (
                    sha256(self.assay_path)
                    if self.assay_path
                    else None
                ),

                "interpretability_exclusions": (
                    sha256(self.interpret_path)
                    if self.interpret_path
                    else None
                ),
            },

            "caution": (
                "Matching aggregate counts is not "
                "proof of record-level identity with "
                "the historical Cascade Platform. "
                "Missing AST means absent direct S/I/R "
                "results, not necessarily no testing."
            ),
        }

        # Only operationally eligible and biologically
        # interpretable episode-drug combinations
        # are exported.
        sql = """
            SELECT
                e.site,
                e.anon_id,
                e.pat_enc_csn_id_coded,
                e.order_proc_id_coded,
                e.order_time_jittered,

                'Escherichia coli' AS organism,

                o.antibiotic,

                1 AS is_eligible,

                CASE
                    WHEN COALESCE(a.valid_rows, 0) > 0
                    THEN 1
                    ELSE 0
                END AS ast_observed,

                CASE
                    WHEN a.distinct_sir > 1
                    THEN 'CONFLICT'

                    WHEN a.valid_rows > 0
                    THEN a.result

                    ELSE ''
                END AS ast_interpretation,

                CASE
                    WHEN a.distinct_sir > 1
                    THEN 1
                    ELSE 0
                END AS ast_conflict,

                COALESCE(
                    a.raw_rows,
                    0
                ) AS raw_ast_rows,

                COALESCE(
                    a.noninterpretable_rows,
                    0
                ) AS noninterpretable_rows,

                e.era

            FROM episodes e

            JOIN operational o
              ON o.site = e.site
             AND o.era = e.era

            LEFT JOIN biological_exclusions b
              ON b.antibiotic = o.antibiotic

            LEFT JOIN ast a
              ON a.episode_id = e.id
             AND a.antibiotic = o.antibiotic

            WHERE b.antibiotic IS NULL

            ORDER BY
                e.site,
                e.id,
                o.antibiotic
        """

        return diagnostics, sql

    # ========================================================
    # 12. WRITE AUDIT AND PROVENANCE REPORTS
    # ========================================================

    def _write_report(
        self,
        db: sqlite3.Connection,
        diagnostics: dict,
    ) -> None:
        """Write diagnostics even if strict validation fails."""

        audit_path = self.out.with_suffix(
            ".audit.json"
        )

        audit_path.write_text(
            json.dumps(
                diagnostics,
                indent=2,
                sort_keys=True,
            ) + "\n",
            encoding="utf-8",
        )

        # Raw -> canonical antibiotic labels.
        labels_path = self.out.with_suffix(
            ".antibiotic_labels.csv"
        )

        with labels_path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as stream:

            writer = csv.writer(stream)

            writer.writerow((
                "site",
                "raw_antibiotic",
                "canonical_antibiotic",
                "excluded_assay",
                "source_rows",
            ))

            for (
                site,
                raw,
            ), n in sorted(
                self.raw_labels.items()
            ):

                canonical = self._canonical(
                    raw
                )

                writer.writerow((
                    site,
                    raw,
                    canonical,
                    int(
                        canonical
                        in self.assay_blocked
                    ),
                    n,
                ))

        # Site-era operational AST availability.
        availability_path = self.out.with_suffix(
            ".site_era_availability.csv"
        )

        with availability_path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as stream:

            writer = csv.writer(stream)

            writer.writerow((
                "site",
                "era",
                "antibiotic",
                "observed_episodes",
            ))

            writer.writerows(
                db.execute(
                    """
                    SELECT
                        site,
                        era,
                        antibiotic,
                        observed_episodes

                    FROM operational

                    ORDER BY
                        site,
                        era,
                        antibiotic
                    """
                )
            )

        # Drug-level provenance and direct AST support.
        eligibility_path = self.out.with_suffix(
            ".eligibility_by_antibiotic.csv"
        )

        with eligibility_path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as stream:

            writer = csv.writer(stream)

            writer.writerow((
                "antibiotic",
                "exclusion_origin",
                "observed_episodes",
            ))

            writer.writerows(
                db.execute(
                    """
                    SELECT
                        d.antibiotic,

                        COALESCE(
                            b.origin,
                            ''
                        ),

                        (
                            SELECT COUNT(*)

                            FROM ast a

                            WHERE
                                a.antibiotic =
                                d.antibiotic

                            AND a.valid_rows > 0
                        )

                    FROM drugs d

                    LEFT JOIN biological_exclusions b
                      USING (antibiotic)

                    ORDER BY
                        d.antibiotic
                    """
                )
            )

    # ========================================================
    # 13. EXECUTION AND ATOMIC OUTPUT PUBLICATION
    # ========================================================

    def run(
        self,
    ) -> dict:
        """Execute the complete local opportunity construction."""

        self.out.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Never silently replace an existing
        # validated opportunity export.
        if self.out.exists():
            raise FileExistsError(
                "Refusing to overwrite existing output: "
                f"{self.out}"
            )

        # SQLite uses an isolated temporary directory.
        # Its scratch files are deleted on completion.
        with tempfile.TemporaryDirectory(
            prefix="ecoli_build_",
            dir=self.out.parent,
        ) as temporary_directory:

            database_path = (
                Path(temporary_directory)
                / "scratch.sqlite"
            )

            db = sqlite3.connect(
                str(database_path)
            )

            try:

                # Stage 1: Initialise tables.
                self.setup(db)

                # Stage 2: Ingest raw cohort records.
                self.ingest(db)

                # Stage 3: Construct eligibility.
                diagnostics, sql = (
                    self.construct(db)
                )

                # Stage 4: Write audit reports.
                self._write_report(
                    db,
                    diagnostics,
                )

                # Stage 5: Strict validation gate.
                if (
                    self.strict
                    and not diagnostics[
                        "matches_cascade"
                    ]
                ):
                    raise ValueError(
                        "Cascade reproduction failed; "
                        "inspect "
                        f"{self.out.with_suffix('.audit.json')}"
                    )

                # Stage 6: Stream eligible records
                # into a temporary CSV.
                temporary_output = (
                    Path(temporary_directory)
                    / "eligible_opportunities.csv"
                )

                written = 0

                with temporary_output.open(
                    "w",
                    newline="",
                    encoding="utf-8",
                ) as stream:

                    writer = csv.writer(
                        stream
                    )

                    writer.writerow(
                        OUTPUT_COLUMNS
                    )

                    cursor = db.execute(
                        sql
                    )

                    while True:

                        rows = cursor.fetchmany(
                            self.batch_size
                        )

                        if not rows:
                            break

                        writer.writerows(
                            rows
                        )

                        written += len(
                            rows
                        )

                expected_rows = diagnostics[
                    "actual"
                ]["eligible_opportunities"]

                if written != expected_rows:
                    raise AssertionError(
                        f"Exported {written:,} rows "
                        f"but expected "
                        f"{expected_rows:,}"
                    )

                # Stage 7: Publish complete output.
                # A failed run never leaves behind
                # a partially written primary CSV.
                temporary_output.replace(
                    self.out
                )

                print(
                    f"Wrote {written:,} eligible "
                    f"opportunities to {self.out}"
                )

                return diagnostics

            finally:
                db.close()


# ============================================================
# 14. COMMAND-LINE INTERFACE
# ============================================================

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
        default=Path(
            "../amr_cascade_platform/"
            "data/reference/"
            "intrinsic_resistance.csv"
        ),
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
        "--interpretability-exclusions",
        type=Path,
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "reports/audit/step02/"
            "eligible_opportunities.csv"
        ),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=25_000,
    )

    parser.add_argument(
        "--allow-baseline-mismatch",
        action="store_true",
    )

    args = parser.parse_args()

    builder = ARMDEcoliOpportunityBuilder(
        roots={
            site: getattr(
                args,
                site,
            )
            for site in SITES
        },

        intrinsic=args.intrinsic,

        out=args.out,

        antibiotic_map=args.antibiotic_map,

        assay_exclusions=args.assay_exclusions,

        interpretability_exclusions=(
            args.interpretability_exclusions
        ),

        batch_size=args.batch_size,

        strict=(
            not args.allow_baseline_mismatch
        ),
    )

    summary = builder.run()

    print(
        json.dumps(
            {
                "matches_cascade": (
                    summary["matches_cascade"]
                ),

                "actual": summary["actual"],

                "differences": (
                    summary["differences"]
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
