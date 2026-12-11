
from pathlib import Path

import pandas as pd
import pytest

from scripts.audit_semantics import (
    ARMDValueSemanticsAuditor,
)


def create_fixture(root: Path):
    rows = []
    roots = {}

    for site in ("stanford", "ecuh", "utsw"):
        folder = root / site
        folder.mkdir()
        roots[site] = folder

        tables = {
            "cohort": pd.DataFrame({
                "was_positive": ["1", "0", "1", "1"],
                "organism": [
                    "E. coli", "", "E. coli", "NULL"
                ],
                "antibiotic": [
                    "Meropenem", "", "NULL",
                    "Ciprofloxacin",
                ],
                "susceptibility": [
                    "Resistant", "", "", "NULL"
                ],
            }),
            "demographics": pd.DataFrame({
                "age": ["40", "NULL"],
                "gender": ["M", "F"],
            }),
            "adi_scores": pd.DataFrame({
                "adi_score": ["NULL", "36"],
                "adi_state_rank": ["N/A", "2"],
            }),
            "ward_info": pd.DataFrame({
                "hosp_ward_IP": ["1", "0", "1", "NULL"],
                "hosp_ward_OP": ["0", "0", "1", "0"],
                "hosp_ward_ER": ["0", "0", "0", "0"],
                "hosp_ward_ICU": ["0", "0", "0", "0"],
            }),
        }

        for table, frame in tables.items():
            filename = (
                f"microbiology_cultures_{table}.csv"
            )
            frame.to_csv(
                folder / filename,
                index=False,
            )
            rows.append({
                "site": site,
                "table": table,
                "source_file": filename,
            })

    pd.DataFrame(rows).to_csv(
        root / "inventory.csv",
        index=False,
    )

    return roots


def test_literal_null_is_not_a_valid_result():
    values = pd.Series([
        "NULL", " null ", "None", "NaN",
        "", "N/A", "Resistant"
    ])

    output = (
        ARMDValueSemanticsAuditor
        .classify_tokens(values)
        .tolist()
    )

    assert output == [
        "literal_null",
        "literal_null",
        "literal_none",
        "literal_nan",
        "blank",
        "review_n_slash_a",
        "value",
    ]


def test_row_context_and_ward_patterns(tmp_path):
    roots = create_fixture(tmp_path)

    auditor = ARMDValueSemanticsAuditor(
        inventory=tmp_path / "inventory.csv",
        roots=roots,
        chunk_size=2,
    )

    auditor.run(tmp_path / "output")

    tokens = pd.read_csv(
        tmp_path / "output/token_classes.csv"
    )

    subset = tokens.loc[
        (tokens["site"] == "stanford")
        & (tokens["table"] == "cohort")
        & (tokens["column"] == "susceptibility")
    ]

    counts = dict(zip(
        subset["token_class"],
        subset["rows"],
    ))

    assert counts == {
        "blank": 2,
        "literal_null": 1,
        "value": 1,
    }

    contexts = pd.read_csv(
        tmp_path / "output/cohort_row_context.csv"
    )

    stanford = contexts.loc[
        contexts["site"] == "stanford"
    ]

    assert stanford["rows"].sum() == 4

    ward = pd.read_csv(
        tmp_path / "output/ward_flag_patterns.csv"
    )

    ward = ward.loc[
        ward["site"] == "stanford"
    ]

    patterns = dict(zip(
        ward["ward_flag_pattern"],
        ward["rows"],
    ))

    assert patterns == {
        "multiple_active": 1,
        "one_active": 1,
        "unrecognised_flag": 1,
        "zero_active": 1,
    }


def test_missing_required_table_fails(tmp_path):
    roots = create_fixture(tmp_path)

    inventory = pd.read_csv(
        tmp_path / "inventory.csv"
    )

    inventory = inventory.loc[
        ~(
            (inventory["site"] == "utsw")
            & (inventory["table"] == "ward_info")
        )
    ]

    inventory.to_csv(
        tmp_path / "inventory.csv",
        index=False,
    )

    auditor = ARMDValueSemanticsAuditor(
        inventory=tmp_path / "inventory.csv",
        roots=roots,
    )

    with pytest.raises(
        ValueError,
        match="Missing tables",
    ):
        auditor.run(tmp_path / "output")
