"""
Graded Mini Project 1 - Prompt Lab.

Purpose:
    Compare four prompting strategies on a structured
    information extraction task.

Course references:
    Week 1 - LLM fundamentals and measurement
    Week 2 - Async execution and validation
    Week 3 - Testing and exception handling
    Week 4 - Structured output and token costs
    Week 5 - Prompt engineering and evaluation
"""

import json
from pathlib import Path


# ============================================================
# SECTION 0: PROJECT CONFIGURATION
#
# Purpose:
# Centralise project paths and experiment settings.
#
# Concepts:
#   1. Pathlib
#   2. Constants
#   3. Project configuration
#   4. Absolute and relative paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

SNIPPETS_FILE = DATA_DIR / "job_snippets.jsonl"
GOLDEN_FILE = DATA_DIR / "golden_set.jsonl"

EXPECTED_RECORDS = 10

MODEL = "gpt-4o-mini"
JUDGE_MODEL = "gpt-4o"
TEMPERATURE = 0.0

EXTRACTION_FIELDS = (
    "company",
    "role",
    "years_experience_required",
)


# ============================================================
# SECTION 1: LOAD THE JSONL FILES
#
# Purpose:
# Read the instructor's original datasets into Python.
#
# Concepts:
#   1. JSON Lines
#   2. File handling
#   3. json.loads()
#   4. Lists and dictionaries
#   5. Exception handling
# ============================================================

def load_jsonl(file_path: Path) -> list[dict]:
    """Load a JSONL file into a list of dictionaries."""

    # Ensure the dataset exists.
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    records = []

    # Read the file one line at a time.
    with file_path.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            # Ignore blank lines.
            if not line.strip():
                continue

            try:
                # Convert JSON text into a Python object.
                record = json.loads(line)

            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {file_path.name}, "
                    f"line {line_number}: {exc.msg}"
                ) from exc

            # Each record must be a dictionary.
            if not isinstance(record, dict):
                raise ValueError(
                    f"{file_path.name}, line {line_number}: "
                    "expected a JSON object."
                )

            records.append(record)

    return records


# ============================================================
# SECTION 2: DATA VALIDATION
#
# Purpose:
# Ensure the datasets are complete, correctly structured,
# and matched by their unique record IDs.
#
# Concepts:
#   1. Data validation
#   2. Sets
#   3. Duplicate detection
#   4. Type checking
#   5. None values
# ============================================================

def validate_text_field(record: dict, field: str) -> None:
    """Verify that a required field is a non-empty string."""

    value = record.get(field)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Record {record.get('id', 'UNKNOWN')}: "
            f"'{field}' must be a non-empty string."
        )


def validate_datasets(
    snippets: list[dict],
    golden_records: list[dict],
) -> None:
    """Validate both official datasets."""

    # CHECK 1: Verify expected record counts.
    if len(snippets) != EXPECTED_RECORDS:
        raise ValueError(
            f"Expected 10 snippets, found {len(snippets)}."
        )

    if len(golden_records) != EXPECTED_RECORDS:
        raise ValueError(
            f"Expected 10 golden records, "
            f"found {len(golden_records)}."
        )

    # CHECK 2: Validate input records.
    for record in snippets:
        validate_text_field(record, "id")
        validate_text_field(record, "snippet")

    # CHECK 3: Validate golden-set records.
    for record in golden_records:

        validate_text_field(record, "id")
        validate_text_field(record, "company")
        validate_text_field(record, "role")

        if "years_experience_required" not in record:
            raise ValueError(
                f"{record['id']}: missing experience field."
            )

        years = record["years_experience_required"]

        # None means experience is unspecified.
        # Zero means no experience is required.
        # Otherwise, experience must be a positive integer.

        if years is not None:
            if type(years) is not int or years < 0:
                raise ValueError(
                    f"{record['id']}: invalid experience "
                    f"value {years!r}."
                )

    # CHECK 4: Verify unique IDs.
    snippet_ids = [
        record["id"] for record in snippets
    ]

    golden_ids = [
        record["id"] for record in golden_records
    ]

    if len(snippet_ids) != len(set(snippet_ids)):
        raise ValueError("Duplicate job snippet IDs found.")

    if len(golden_ids) != len(set(golden_ids)):
        raise ValueError("Duplicate golden-set IDs found.")

    # CHECK 5: Verify matching IDs.
    if set(snippet_ids) != set(golden_ids):
        raise ValueError(
            "Job snippet IDs and golden-set IDs do not match."
        )


# ============================================================
# SECTION 3: PREPARE EXPERIMENT DATA
#
# Purpose:
# Load and validate the datasets, then index the reference
# answers by record ID for deterministic evaluation.
#
# Concepts:
#   1. Function composition
#   2. Dictionary comprehension
#   3. Dictionary lookup
#   4. Separation of input and reference data
# ============================================================

def load_datasets() -> tuple[list[dict], dict[str, dict]]:
    """Load, validate and organise the official datasets."""

    snippets = load_jsonl(SNIPPETS_FILE)
    golden_records = load_jsonl(GOLDEN_FILE)

    validate_datasets(snippets, golden_records)

    golden = {
        record["id"]: record
        for record in golden_records
    }

    return snippets, golden


# ============================================================
# SECTION 4: DATASET VERIFICATION REPORT
#
# Purpose:
# Display the dataset validation results before making
# any real LLM API calls.
#
# Concepts:
#   1. Formatted output
#   2. List comprehensions
#   3. Data inspection
#   4. Engineering checkpoints
# ============================================================

def show_dataset_summary(
    snippets: list[dict],
    golden: dict[str, dict],
) -> None:
    """Display information about the validated datasets."""

    print("\n" + "=" * 60)
    print("GRADED MINI PROJECT 1 - DATASET VALIDATION")
    print("=" * 60)

    print("Job snippets       :", len(snippets))
    print("Golden-set records :", len(golden))
    print("Duplicate IDs      : 0")
    print("Matching IDs       : YES")
    print("Field validation   : PASSED")

    print("\nRecord IDs:")
    print(", ".join(record["id"] for record in snippets))

    # Find records explicitly requiring zero experience.
    zero_experience = [
        record_id
        for record_id, record in golden.items()
        if record["years_experience_required"] == 0
    ]

    # Find records where the requirement is unspecified.
    unspecified_experience = [
        record_id
        for record_id, record in golden.items()
        if record["years_experience_required"] is None
    ]

    print("\nEdge cases:")
    print("Zero experience    :", zero_experience)
    print("Unspecified years  :", unspecified_experience)

    print("\nDataset validation completed successfully.")
    print("No LLM API calls were made.")


# ============================================================
# SECTION 5: PROGRAM ENTRY POINT
#
# Purpose:
# Execute the dataset validation when this Python file
# is run directly.
#
# Concepts:
#   1. main() function
#   2. __name__
#   3. __main__ guard
#   4. Import safety
# ============================================================

def main() -> None:

    snippets, golden = load_datasets()

    show_dataset_summary(snippets, golden)


# ============================================================
# GRADED MINI PROJECT 1
# M9 - FINAL PIPELINE INTEGRATION
#
# Purpose:
# Coordinate the complete prompt strategy experiment
# through a single application entry point.
#
# Concepts:
#   1. Modular application architecture
#   2. Separation of responsibilities
#   3. Command-line arguments
#   4. Async application execution
#   5. Cached experiment results
#   6. End-to-end pipeline integration
# ============================================================

def run_pipeline() -> None:
    """
    Execute the complete experiment or an individual stage.

    Existing candidate and judge caches are reused by
    their respective modules where applicable.
    """

    import argparse
    import asyncio
    import sys

    # Support both direct script execution and module
    # execution from the project root.
    if __package__ in (None, ""):

        project_root = str(BASE_DIR.parent)

        if project_root not in sys.path:

            sys.path.insert(0, project_root)

    # Define the available execution stages.
    parser = argparse.ArgumentParser(
        description="MP1 - Prompt Strategy Comparison"
    )

    parser.add_argument(
        "--stage",
        choices=[
            "validate",
            "candidate",
            "evaluate",
            "judge",
            "report",
            "all",
        ],
        default="all",
        help=(
            "Select an experiment stage. "
            "Use report for offline report generation."
        ),
    )

    args = parser.parse_args()

    print("=" * 70)
    print("GRADED MINI PROJECT 1 - PROMPT LAB")
    print("=" * 70)

    print("Selected stage:", args.stage)

    # --------------------------------------------------------
    # STAGE 1: DATASET VALIDATION
    # --------------------------------------------------------

    # Reuse the original dataset validation entry point.
    main()

    if args.stage == "validate":
        return

    # --------------------------------------------------------
    # STAGE 2: CANDIDATE EXPERIMENT
    # --------------------------------------------------------

    if args.stage in ("candidate", "all"):

        from mp1 import candidate

        print("\n--- CANDIDATE EXPERIMENT ---")

        asyncio.run(candidate.main())

    # --------------------------------------------------------
    # STAGE 3: DETERMINISTIC EVALUATION
    # --------------------------------------------------------

    if args.stage in ("evaluate", "all"):

        from mp1 import evaluation

        print("\n--- DETERMINISTIC EVALUATION ---")

        evaluation.main()

    # --------------------------------------------------------
    # STAGE 4: LLM-AS-A-JUDGE
    # --------------------------------------------------------

    if args.stage in ("judge", "all"):

        from mp1 import judge

        print("\n--- LLM-AS-A-JUDGE ---")

        asyncio.run(judge.main())

    # --------------------------------------------------------
    # STAGE 5: STRATEGY COMPARISON
    # --------------------------------------------------------

    if args.stage in ("report", "all"):

        from mp1 import comparison

        print("\n--- STRATEGY COMPARISON ---")

        comparison.main()

    print("\n" + "=" * 70)

    print(
        f"Stage '{args.stage}' completed successfully."
    )

    print("=" * 70)


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":
    run_pipeline()
