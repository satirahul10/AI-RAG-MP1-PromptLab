"""
Graded Mini Project 1 - Prompt Lab.

M8: Experiment Integration Tests.

Verify that the candidate, deterministic evaluation,
judge and comparison results remain consistent.

These tests only read existing experiment files.
They do not make any API calls.
"""

import json

import pandas as pd
import pytest

from mp1.mp1_prompt_lab import RESULTS_DIR

from mp1.prompts import STRATEGIES

from mp1.comparison import (
    load_judged_results,
    build_dataframe,
    aggregate_strategies,
)


# ============================================================
# M8 - SECTION 9: EXPERIMENT RESULT FIXTURES
#
# Purpose:
# Load previously generated results for integration tests.
#
# Concepts:
#   1. Pytest fixtures
#   2. Module fixture scope
#   3. JSON file loading
# ============================================================

@pytest.fixture(scope="module")
def candidate_results():

    path = RESULTS_DIR / "candidate_results.json"

    return json.loads(
        path.read_text(encoding="utf-8")
    )


@pytest.fixture(scope="module")
def scored_results():

    path = RESULTS_DIR / "scored_results.json"

    return json.loads(
        path.read_text(encoding="utf-8")
    )


@pytest.fixture(scope="module")
def judged_results():

    return load_judged_results()


# ============================================================
# M8 - SECTION 10: RESULT COMPLETENESS
#
# Purpose:
# Verify that no records were lost between experiment
# stages.
# ============================================================

def test_all_experiment_stages_have_40_records(
    candidate_results,
    scored_results,
    judged_results,
):

    assert len(candidate_results) == 40

    assert len(scored_results) == 40

    assert len(judged_results) == 40


def test_each_strategy_has_10_records(judged_results):

    for strategy in STRATEGIES:

        matching = [
            record
            for record in judged_results
            if record["strategy"] == strategy
        ]

        assert len(matching) == 10


def test_unique_strategy_snippet_pairs(judged_results):

    pairs = {
        (
            row["strategy"],
            row["snippet_id"],
        )
        for row in judged_results
    }

    assert len(pairs) == len(judged_results)


# ============================================================
# M8 - SECTION 11: RESULT CONSISTENCY
#
# Purpose:
# Verify that the judge stage preserves candidate results
# and deterministic evaluation scores.
# ============================================================

def test_judged_results_preserve_candidate_outputs(
    candidate_results,
    judged_results,
):

    candidate_lookup = {
        (
            row["strategy"],
            row["snippet_id"],
        ): row
        for row in candidate_results
    }

    for row in judged_results:

        key = (
            row["strategy"],
            row["snippet_id"],
        )

        original = candidate_lookup[key]

        assert (
            row["raw_response"]
            == original["raw_response"]
        )

        assert (
            row["parsed_extraction"]
            == original["parsed_extraction"]
        )

        assert (
            row["cost_usd"]
            == original["cost_usd"]
        )


def test_judged_results_preserve_accuracy(
    scored_results,
    judged_results,
):

    score_lookup = {
        (
            row["strategy"],
            row["snippet_id"],
        ): row["accuracy"]
        for row in scored_results
    }

    for row in judged_results:

        key = (
            row["strategy"],
            row["snippet_id"],
        )

        assert row["accuracy"] == score_lookup[key]


def test_field_level_scores_are_consistent(
    judged_results,
):

    for row in judged_results:

        assert row["accuracy"] == sum(
            row["field_matches"].values()
        )

        assert 0 <= row["accuracy"] <= 3


def test_judge_scores_are_valid(judged_results):

    for row in judged_results:

        assert row["judge_error"] is None

        assert 1 <= row["llm_judge_score"] <= 25

        assert 1 <= row["llm_judge_score_4"] <= 4

        assert row["judge_justification"].strip()


# ============================================================
# M8 - SECTION 12: COMPARISON AGGREGATION TESTS
#
# Purpose:
# Ensure Pandas aggregation produces correct and
# reproducible summary values.
# ============================================================

def test_comparison_contains_four_strategies(
    judged_results,
):

    df = build_dataframe(judged_results)

    summary = aggregate_strategies(df)

    assert len(summary) == 4

    assert set(summary["strategy"]) == set(STRATEGIES)

    assert summary["n_queries"].sum() == 40


def test_comparison_cost_totals(judged_results):

    df = build_dataframe(judged_results)

    summary = aggregate_strategies(df)

    assert (
        summary["total_cost_usd"].sum()
        == pytest.approx(df["cost_usd"].sum())
    )

    assert (
        summary["total_judge_cost_usd"].sum()
        == pytest.approx(df["judge_cost_usd"].sum())
    )

    expected_total = (
        df["cost_usd"].sum()
        + df["judge_cost_usd"].sum()
    )

    assert (
        summary["combined_cost_usd"].sum()
        == pytest.approx(expected_total)
    )


def test_comparison_accuracy_aggregation(
    judged_results,
):

    df = build_dataframe(judged_results)

    summary = aggregate_strategies(df)

    for row in summary.itertuples(index=False):

        strategy_rows = df[
            df["strategy"] == row.strategy
        ]

        expected_accuracy = (
            strategy_rows["accuracy"].mean()
        )

        assert (
            row.mean_accuracy
            == pytest.approx(expected_accuracy)
        )

        assert (
            row.accuracy_pct
            == pytest.approx(
                expected_accuracy / 3 * 100
            )
        )


def test_saved_csv_matches_recalculated_results(
    judged_results,
):

    df = build_dataframe(judged_results)

    calculated = aggregate_strategies(df)

    saved = pd.read_csv(
        RESULTS_DIR / "comparison.csv"
    )

    # Compare both DataFrames while allowing harmless
    # floating-point differences introduced by CSV export.
    pd.testing.assert_frame_equal(
        calculated,
        saved,
        check_dtype=False,
        check_exact=False,
        rtol=1e-9,
        atol=1e-12,
    )
