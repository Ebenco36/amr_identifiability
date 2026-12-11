
"""Tests for the raw ARMD source inventory."""

from pathlib import Path

import pandas as pd
import pytest

from scripts.audit_source import (
    ARMDSourceAuditor,
    SiteSource,
)


def make_site(path: Path) -> None:
    path.mkdir()

    pd.DataFrame({
        "order_proc_id_coded": ["o1", "o2", "o3"],
        "ordering_mode": ["Inpatient", "", "NULL"],
        "organism": ["E. coli", "E. coli", "E. coli"],
    }).to_csv(
        path / "microbiology_cultures_cohort.csv",
        index=False,
    )

    pd.DataFrame({
        "age": ["60", "65"],
        "gender": ["0", ""],
    }).to_csv(
        path / "microbiology_cultures_demographics.csv",
        index=False,
    )

    pd.DataFrame({
        "hosp_ward_IP": ["1", "0"],
    }).to_csv(
        path / "microbiology_cultures_ward_info.csv",
        index=False,
    )


def test_full_row_counts_and_missingness(tmp_path):
    site = tmp_path / "stanford"
    make_site(site)

    output = tmp_path / "output"

    auditor = ARMDSourceAuditor(
        [SiteSource("stanford", site)],
        chunk_size=1,
    )

    auditor.run(output)

    report = pd.read_csv(
        output / "source_columns.csv"
    )

    result = report.loc[
        (report["table"] == "cohort")
        & (report["column"] == "ordering_mode")
    ].iloc[0]

    assert result["rows"] == 3
    assert result["null_rows"] == 2
    assert result["non_null_rows"] == 1
    assert (
        result["raw_status"]
        == "some_null_in_source_rows"
    )

    assert (output / "manifest.json").exists()


def test_missing_required_table_fails(tmp_path):
    site = tmp_path / "stanford"
    site.mkdir()

    (
        site / "microbiology_cultures_cohort.csv"
    ).write_text("x\n1\n", encoding="utf-8")

    auditor = ARMDSourceAuditor([
        SiteSource("stanford", site)
    ])

    with pytest.raises(
        ValueError,
        match="Required table missing",
    ):
        auditor.run(tmp_path / "output")


def test_site_specific_filename_normalisation():
    assert ARMDSourceAuditor.table_name(
        Path("04_microbiology_cultures_comorbidity.csv")
    ) == "comorbidity"

    assert ARMDSourceAuditor.table_name(
        Path("microbiology_cultures_priorprocedures.csv")
    ) == "prior_procedures"
