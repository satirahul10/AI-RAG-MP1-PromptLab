"""
Graded Mini Project 1 - Prompt Lab.

M7: Strategy Comparison and Aggregation.

Combine candidate extraction results, deterministic
evaluation scores and LLM judge scores into a single
comparison table.

This module does not make any LLM API calls.
"""

import json
from pathlib import Path

import pandas as pd

from mp1.mp1_prompt_lab import (
    RESULTS_DIR,
    load_datasets,
)

from mp1.prompts import STRATEGIES


# ============================================================
# GRADED MINI PROJECT 1
# M7 - SECTION 1: CONFIGURATION
#
# Purpose:
# Define the input and output files for the comparison.
#
# Concepts:
#   1. Centralized configuration
#   2. Pathlib
#   3. Separation of application responsibilities
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

JUDGED_RESULTS_FILE = (
    RESULTS_DIR / "judged_results.json"
)

COMPARISON_CSV_FILE = (
    RESULTS_DIR / "comparison.csv"
)

COMPARISON_MD_FILE = (
    BASE_DIR / "mp1_comparison.md"
)


# ============================================================
# M7 - SECTION 2: LOAD AND VALIDATE EXPERIMENT RESULTS
#
# Purpose:
# Load the existing results and ensure that the experiment
# is complete before calculating summary statistics.
#
# Concepts:
#   1. JSON deserialization
#   2. Data validation
#   3. Set comparison
#   4. Defensive programming
# ============================================================

def load_judged_results() -> list[dict]:
    """
    Load the saved candidate and judge results.

    Validate that every prompting strategy has exactly
    one result for every job snippet.
    """

    if not JUDGED_RESULTS_FILE.exists():
        raise FileNotFoundError(
            f"Judged results not found: "
            f"{JUDGED_RESULTS_FILE}"
        )

    results = json.loads(
        JUDGED_RESULTS_FILE.read_text(
            encoding="utf-8"
        )
    )

    # Load the official golden set.
    _, golden = load_datasets()

    # Construct the expected strategy/snippet combinations.
    #
    # 4 strategies x 10 snippets = 40 combinations.
    expected_pairs = {
        (strategy, snippet_id)
        for strategy in STRATEGIES
        for snippet_id in golden
    }

    # Identify the combinations present in our results.
    actual_pairs = [
        (
            row["strategy"],
            row["snippet_id"],
        )
        for row in results
    ]

    # Reject duplicate experiment records.
    if len(actual_pairs) != len(set(actual_pairs)):
        raise ValueError(
            "Duplicate experiment records found."
        )

    # Reject missing or unexpected experiment records.
    if set(actual_pairs) != expected_pairs:
        raise ValueError(
            "Experiment contains missing or "
            "unexpected records."
        )

    # Validate every candidate and judge response.
    for row in results:

        identifier = (
            f"{row['strategy']} "
            f"{row['snippet_id']}"
        )

        if row["error"] is not None:
            raise ValueError(
                f"Candidate API failure: {identifier}"
            )

        if row["judge_error"] is not None:
            raise ValueError(
                f"Judge failure: {identifier}"
            )

        if not 0 <= row["accuracy"] <= 3:
            raise ValueError(
                f"Invalid accuracy: {identifier}"
            )

        if not 1 <= row["llm_judge_score"] <= 25:
            raise ValueError(
                f"Invalid judge score: {identifier}"
            )

        if not 1 <= row["llm_judge_score_4"] <= 4:
            raise ValueError(
                f"Invalid judge band: {identifier}"
            )

        # Unknown costs must not silently become zero.
        for field in (
            "cost_usd",
            "judge_cost_usd",
            "latency_s",
        ):
            value = row[field]

            if value is None or value < 0:
                raise ValueError(
                    f"Invalid or missing {field}: "
                    f"{identifier}"
                )

    return results


# ============================================================
# M7 - SECTION 3: BUILD THE PANDAS DATAFRAME
#
# Purpose:
# Convert individual experiment records into a tabular
# representation suitable for statistical aggregation.
#
# Concepts:
#   1. Pandas DataFrame
#   2. Columns and rows
#   3. Boolean-to-integer conversion
# ============================================================

def build_dataframe(
    results: list[dict],
) -> pd.DataFrame:
    """
    Convert experiment records into a DataFrame.
    """

    df = pd.DataFrame(results)

    # True becomes 1 and False becomes 0.
    #
    # This allows us to calculate the parse success rate
    # and the total number of perfect extractions.
    df["parse_success"] = (
        df["parse_success"].astype(int)
    )

    df["perfect_extraction"] = (
        df["accuracy"] == 3
    ).astype(int)

    return df


# ============================================================
# M7 - SECTION 4: AGGREGATE BY PROMPTING STRATEGY
#
# Purpose:
# Calculate experiment-level metrics for each strategy.
#
# Concepts:
#   1. groupby()
#   2. Named aggregation
#   3. Average accuracy
#   4. Parse success rate
#   5. Median latency
#   6. Token cost aggregation
# ============================================================

def aggregate_strategies(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Produce one summary row for each prompting strategy.
    """

    summary = (
        df.groupby("strategy")
        .agg(
            n_queries=(
                "snippet_id",
                "count",
            ),

            mean_accuracy=(
                "accuracy",
                "mean",
            ),

            parse_rate_pct=(
                "parse_success",
                "mean",
            ),

            perfect_answers=(
                "perfect_extraction",
                "sum",
            ),

            mean_judge_score=(
                "llm_judge_score",
                "mean",
            ),

            mean_judge_band=(
                "llm_judge_score_4",
                "mean",
            ),

            total_cost_usd=(
                "cost_usd",
                "sum",
            ),

            mean_cost_usd=(
                "cost_usd",
                "mean",
            ),

            median_latency_s=(
                "latency_s",
                "median",
            ),

            total_judge_cost_usd=(
                "judge_cost_usd",
                "sum",
            ),
        )
    )

    # Convert the accuracy score from a 0-3 scale
    # into a percentage.
    summary["accuracy_pct"] = (
        summary["mean_accuracy"] / 3
    ) * 100

    # Convert the parse success fraction to a percentage.
    summary["parse_rate_pct"] *= 100

    # Calculate combined candidate and judge cost.
    summary["combined_cost_usd"] = (
        summary["total_cost_usd"]
        + summary["total_judge_cost_usd"]
    )

    # Maintain the original experiment strategy order.
    summary = summary.reindex(
        list(STRATEGIES)
    )

    # Convert the strategy index back into a column.
    return summary.reset_index()


# ============================================================
# M7 - SECTION 5: FORMAT THE COMPARISON TABLE
#
# Purpose:
# Present the main grading metrics in a readable format.
#
# Concepts:
#   1. DataFrame column selection
#   2. Column renaming
#   3. Formatted strings
#   4. Markdown tables
# ============================================================

def format_comparison(
    summary: pd.DataFrame,
) -> pd.DataFrame:
    """
    Format the comparison for human readers.

    The original summary retains numeric values for
    further calculations and CSV exports.
    """

    display = summary[
        [
            "strategy",
            "n_queries",
            "mean_accuracy",
            "parse_rate_pct",
            "mean_judge_score",
            "total_cost_usd",
            "median_latency_s",
        ]
    ].copy()

    display["mean_accuracy"] = (
        display["mean_accuracy"]
        .map(lambda value: f"{value:.2f}/3")
    )

    display["parse_rate_pct"] = (
        display["parse_rate_pct"]
        .map(lambda value: f"{value:.1f}%")
    )

    display["mean_judge_score"] = (
        display["mean_judge_score"]
        .map(lambda value: f"{value:.2f}/25")
    )

    display["total_cost_usd"] = (
        display["total_cost_usd"]
        .map(lambda value: f"${value:.6f}")
    )

    display["median_latency_s"] = (
        display["median_latency_s"]
        .map(lambda value: f"{value:.2f}")
    )

    return display.rename(
        columns={
            "strategy": "Strategy",
            "n_queries": "Queries",
            "mean_accuracy": "Accuracy",
            "parse_rate_pct": "Parse rate",
            "mean_judge_score": "Judge score",
            "total_cost_usd": "Candidate cost (USD)",
            "median_latency_s": "Median latency (s)",
        }
    )


# ============================================================
# M7 - SECTION 6: IDENTIFY THE BEST STRATEGIES
#
# Purpose:
# Determine the best-performing strategy for each metric.
#
# Concepts:
#   1. Maximum and minimum values
#   2. Boolean filtering
#   3. Handling ties fairly
# ============================================================

def show_best_strategies(
    summary: pd.DataFrame,
) -> None:
    """
    Identify the strongest strategy for each metric.

    There may be multiple winners when strategies tie.
    """

    metrics = [
        (
            "Highest accuracy",
            "mean_accuracy",
            "max",
        ),
        (
            "Highest parse rate",
            "parse_rate_pct",
            "max",
        ),
        (
            "Highest judge score",
            "mean_judge_score",
            "max",
        ),
        (
            "Lowest candidate cost",
            "total_cost_usd",
            "min",
        ),
        (
            "Lowest median latency",
            "median_latency_s",
            "min",
        ),
    ]

    print("\nBest-performing strategies:")

    for label, column, direction in metrics:

        if direction == "max":
            best_value = summary[column].max()

        else:
            best_value = summary[column].min()

        winners = summary.loc[
            summary[column] == best_value,
            "strategy",
        ].tolist()

        print(
            f"{label:<25}: "
            f"{', '.join(winners)}"
        )


# ============================================================
# M7 - SECTION 7: SAVE THE COMPARISON REPORT
#
# Purpose:
# Save both machine-readable and human-readable reports.
#
# Concepts:
#   1. CSV export
#   2. Markdown export
#   3. Reproducible experiment reporting
# ============================================================

def save_comparison(
    summary: pd.DataFrame,
    df: pd.DataFrame,
    markdown_table: str,
) -> None:
    """
    Save comparison metrics without making new API calls.
    """

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Preserve numeric values in the CSV.
    summary.to_csv(
        COMPARISON_CSV_FILE,
        index=False,
    )

    candidate_cost = df["cost_usd"].sum()
    judge_cost = df["judge_cost_usd"].sum()
    combined_cost = candidate_cost + judge_cost

    correct_fields = int(
        df["accuracy"].sum()
    )

    total_fields = len(df) * 3

    perfect_answers = int(
        df["perfect_extraction"].sum()
    )

    report = f"""# MP1 - Prompt Strategy Comparison

## Experiment configuration

- Candidate model: {df["model"].iloc[0]}
- Judge model: {df["judge_model"].iloc[0]}
- Candidate temperature: {df["temperature"].iloc[0]}
- Prompting strategies: {len(STRATEGIES)}
- Total candidate responses: {len(df)}
- Total successful judgments: {len(df)}

## Strategy comparison

{markdown_table}

## Overall experiment results

- Correct fields: {correct_fields}/{total_fields}
- Perfect extractions: {perfect_answers}/{len(df)}
- Overall accuracy: {correct_fields / total_fields * 100:.2f}%
- JSON parse rate: {df["parse_success"].mean() * 100:.2f}%
- Mean judge score: {df["llm_judge_score"].mean():.2f}/25

## Recorded model costs

- Candidate extraction: ${candidate_cost:.6f}
- LLM-as-a-Judge: ${judge_cost:.6f}
- Combined recorded cost: ${combined_cost:.6f}

The comparison table reports candidate cost and candidate
latency separately from judge evaluation costs.

## Evaluation methodology

- Deterministic accuracy awards one point per correct field.
- Company and role are compared after case and whitespace
  normalization.
- Experience values are normalized before comparison.
- Parse rate measures successful JSON-object extraction.
- Candidate latency is summarized using the median.
- The LLM judge provides a semantic score from 1 to 25.

The deterministic evaluator does not remove trailing
punctuation from company names.

The judge also records a derived 1-4 rubric band in the
CSV. This is a project-defined mapping, not an official
conversion between the two grading scales.

## Limitations

- The dataset contains only ten job snippets.
- Each strategy was evaluated once per snippet.
- The judge scores are model-generated assessments,
  not independent human judgments.
- Costs are calculated using the configured token prices
  and recorded usage, rather than actual billing records.
"""

    COMPARISON_MD_FILE.write_text(
        report,
        encoding="utf-8",
    )


# ============================================================
# M7 - SECTION 8: MAIN EXECUTION
#
# Purpose:
# Coordinate the complete comparison workflow.
#
# Concepts:
#   1. Separation of responsibilities
#   2. Function composition
#   3. Main entry point
# ============================================================

def main() -> None:
    """
    Load, aggregate, display and save experiment results.
    """

    # Step 1: Load and validate existing results.
    results = load_judged_results()

    # Step 2: Convert the results into a DataFrame.
    df = build_dataframe(results)

    # Step 3: Calculate strategy-level statistics.
    summary = aggregate_strategies(df)

    # Step 4: Format the results.
    display = format_comparison(summary)

    markdown_table = display.to_markdown(
        index=False,
        disable_numparse=True,
    )

    print("\n" + "=" * 75)
    print("M7 - PROMPT STRATEGY COMPARISON")
    print("=" * 75)

    print(markdown_table)

    # Step 5: Identify winners for each metric.
    show_best_strategies(summary)

    # Step 6: Display experiment costs.
    print("\nExperiment expenditure:")

    candidate_cost = df["cost_usd"].sum()
    judge_cost = df["judge_cost_usd"].sum()

    print(
        f"Candidate cost : "
        f"${candidate_cost:.6f}"
    )

    print(
        f"Judge cost     : "
        f"${judge_cost:.6f}"
    )

    print(
        f"Combined cost  : "
        f"${candidate_cost + judge_cost:.6f}"
    )

    # Step 7: Save the CSV and Markdown reports.
    save_comparison(
        summary,
        df,
        markdown_table,
    )

    print("\nGenerated files:")

    print("CSV report      :", COMPARISON_CSV_FILE)
    print("Markdown report :", COMPARISON_MD_FILE)

    print(
        "\nStrategy comparison completed successfully."
    )

    print("No additional LLM API calls were made.")


if __name__ == "__main__":
    main()
