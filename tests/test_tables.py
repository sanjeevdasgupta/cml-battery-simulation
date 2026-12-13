from pathlib import Path

import pandas as pd
import pytest

from batsim.evaluation.labels import (
    ESTIMATORS,
    EXTENSION_SCENARIOS,
    OUTCOMES,
    SCENARIOS,
)
from batsim.evaluation.tables import (
    appendix_sections,
    load_appendix_results,
    relative,
    signed,
    table_frame,
    write_tables,
)
from conftest import SYNTHETIC_RUN


@pytest.mark.parametrize(
    ("value", "text"),
    [(1.234, "+1.23"), (-0.3, "−0.30"), (0.004, "0.00"), (-0.004, "0.00")],
)
def test_signed_uses_minus_and_drops_sign_of_zero(
    value: float, text: str
) -> None:
    assert signed(value) == text


@pytest.mark.parametrize(
    ("share", "text"),
    [
        (0.134, "+13%"),
        (-1.07, "−107%"),
        (0.001, "0%"),
        (12.0, "> +999%"),
        (-12.0, "< −999%"),
        (float("nan"), "–"),
    ],
)
def test_relative_truncates_and_marks_missing(share: float, text: str) -> None:
    assert relative(share) == text


def test_main_tables_have_a_block_per_scenario(
    synthetic_results: Path,
) -> None:
    main, _ = appendix_sections(
        load_appendix_results(synthetic_results, SYNTHETIC_RUN)
    )
    assert len(main.tables) == len(OUTCOMES)
    table = main.tables[0]
    assert len(table.blocks) == len(SCENARIOS)
    assert all(len(block.rows) == len(ESTIMATORS) for block in table.blocks)
    exact = table.blocks[0].rows[list(ESTIMATORS).index("bid_based")]
    assert exact[1:3] == ("0.00 (0.00)", "0%")


def test_sum_row_adds_groups_replication_by_replication(
    synthetic_results: Path,
) -> None:
    results = load_appendix_results(synthetic_results, SYNTHETIC_RUN)
    _, extensions = appendix_sections(results)
    table = extensions.tables[0]
    outcome = next(iter(OUTCOMES))
    reps = results.group_replications
    chosen = reps[
        (reps["scenario"] == EXTENSION_SCENARIOS[0])
        & (reps["outcome"] == outcome)
        & (reps["estimator"] == "supply_stack")
        & (reps["target"] == "total")
    ]
    sums: pd.DataFrame = chosen.groupby("replication")[
        ["true_effect", "estimate"]
    ].sum()
    bias = float((sums["estimate"] - sums["true_effect"]).mean())
    total_row = table.blocks[0].rows[-1]
    assert total_row[0] == "Sum of groups"
    assert total_row[8].startswith(signed(bias))


def test_write_tables_writes_a_csv_per_table(
    synthetic_results: Path, tmp_path: Path
) -> None:
    sections = appendix_sections(
        load_appendix_results(synthetic_results, SYNTHETIC_RUN)
    )
    paths = write_tables(sections, tmp_path / "tables", SYNTHETIC_RUN)
    tables = [table for section in sections for table in section.tables]
    assert len(paths) == len(tables) + 1
    first = pd.read_csv(paths[0], encoding="utf-8-sig", dtype=str)
    assert list(first.columns) == list(tables[0].columns)
    assert first.iloc[0, 0] == tables[0].blocks[0].header
    assert len(first) == sum(1 + len(block.rows) for block in tables[0].blocks)


def test_table_frame_prefixes_column_groups(synthetic_results: Path) -> None:
    _, extensions = appendix_sections(
        load_appendix_results(synthetic_results, SYNTHETIC_RUN)
    )
    columns = list(table_frame(extensions.tables[0]).columns)
    assert columns[0] == "Group"
    assert columns[-1] == "E3a against the total effect: Cov. (%)"
