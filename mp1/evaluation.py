"""
Graded Mini Project 1 - Deterministic Evaluation.

Purpose:
    Evaluate candidate extractions against the official
    golden reference answers without making additional
    LLM API calls.

Evaluation metrics:
    1. Field-level accuracy (0 to 3)
    2. JSON parse success (True or False)

Course references:
    Week 2 - Data validation
    Week 3 - Deterministic testing
    Week 5 - Golden-set evaluation
"""

import json
import re
from statistics import mean

from mp1.mp1_prompt_lab import (
    EXTRACTION_FIELDS,
    RESULTS_DIR,
    load_datasets,
)

from mp1.candidate import load_saved_results

from mp1.prompts import STRATEGIES


# ============================================================
# SECTION 0: EVALUATION CONFIGURATION
#
# Purpose:
# Define evaluation settings and supported experience
# normalization rules.
#
# Concepts:
#   1. Constants
#   2. Dictionaries
#   3. File paths
#   4. Data normalization
# ============================================================

SCORED_RESULTS_FILE = RESULTS_DIR / "scored_results.json"

MAX_ACCURACY = len(EXTRACTION_FIELDS)

# Convert common spelled-out numbers into integers.
NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

# Supported alternative field names.
#
# The instructor FAQ permits consistent normalization
# of alternative field names before scoring.
FIELD_ALIASES = {
    "company": ("company_name",),
    "role": ("job_title",),
    "years_experience_required": ("years_required",),
}


# ============================================================
# SECTION 1: STRING NORMALIZATION
#
# Purpose:
# Compare text values without penalising differences
# in case or surrounding whitespace.
#
# Concepts:
#   1. String methods
#   2. strip()
#   3. casefold()
#   4. Type checking
#
# Course reference:
#   Official MP1 FAQ
# ============================================================

def normalize_text(value) -> str | None:
    """Normalize a string for case-insensitive comparison."""

    if not isinstance(value, str):
        return None

    normalized = value.strip().casefold()

    return normalized if normalized else None


# ============================================================
# SECTION 2: EXPERIENCE NORMALIZATION
#
# Purpose:
# Convert equivalent experience expressions into
# comparable integer values.
#
# Examples:
#   5            -> 5
#   "5+"         -> 5
#   "around 6"   -> 6
#   "3 to 5"     -> 3
#   "three"      -> 3
#   None         -> None
#
# Concepts:
#   1. Regular expressions
#   2. Type checking
#   3. Dictionaries
#   4. Numeric conversion
#   5. Tuple return values
#   6. Handling null values
#
# Course reference:
#   Official MP1 FAQ and golden-set notes
# ============================================================

def number_to_int(value: str) -> int:
    """Convert a numeric string or number word to an integer."""

    if value.isdigit():
        return int(value)

    return NUMBER_WORDS[value]


def normalize_years(value) -> tuple[bool, int | None]:
    """
    Normalize an experience value.

    Returns:
        (True, normalized_value) for a valid value.
        (False, None) for an invalid value.

    This allows us to distinguish valid null values
    from invalid values.
    """

    # Explicit null means experience was not specified.
    if value is None:
        return True, None

    # Accept valid non-negative integers.
    # Reject Boolean values, even though bool is related to int.
    if type(value) is int:

        if value >= 0:
            return True, value

        return False, None

    # Other values must be strings.
    if not isinstance(value, str):
        return False, None

    text = value.strip().casefold()

    if not text:
        return False, None

    # Standardise common Unicode range separators.
    text = text.replace("–", "-").replace("—", "-")

    # Construct a pattern supporting digits and number words.
    words = "|".join(NUMBER_WORDS)

    number = rf"(?:[0-9]+|{words})"

    # --------------------------------------------------------
    # APPROACH 1: EXPERIENCE RANGE
    #
    # Examples:
    #   "3-5"
    #   "3 to 5 years"
    #   "between three and five years"
    #
    # The minimum stated experience is selected.
    # --------------------------------------------------------

    range_pattern = (
        rf"(?:between\s+)?"
        rf"(?P<low>{number})"
        rf"\s*(?:-|to|and)\s*"
        rf"(?P<high>{number})"
        rf"(?:\s*(?:years?|yrs?))?"
    )

    range_match = re.fullmatch(
        range_pattern,
        text,
    )

    if range_match:

        low = number_to_int(
            range_match.group("low")
        )

        high = number_to_int(
            range_match.group("high")
        )

        if low <= high:
            return True, low

        return False, None

    # --------------------------------------------------------
    # APPROACH 2: SINGLE EXPERIENCE VALUE
    #
    # Examples:
    #   "5"
    #   "5+"
    #   "around 6 years"
    #   "at least 4 years"
    #   "three"
    # --------------------------------------------------------

    single_pattern = (
        rf"(?:(?:around|about|approximately|"
        rf"at least|minimum(?: of)?)\s+)?"
        rf"(?P<number>{number})"
        rf"\s*\+?"
        rf"(?:\s*(?:years?|yrs?))?"
    )

    single_match = re.fullmatch(
        single_pattern,
        text,
    )

    if single_match:

        years = number_to_int(
            single_match.group("number")
        )

        return True, years

    # Do not guess a number from arbitrary text.
    return False, None


# ============================================================
# SECTION 3: EXTRACT A FIELD FOR SCORING
#
# Purpose:
# Locate an expected field while supporting consistent
# alternative field names.
#
# Concepts:
#   1. Dictionary membership
#   2. Tuple return values
#   3. Missing fields
#   4. Defensive programming
# ============================================================

def get_candidate_field(
    extracted: dict,
    field: str,
) -> tuple[bool, object]:
    """
    Return whether a field exists and its value.

    The canonical field name takes priority.
    """

    if field in extracted:
        return True, extracted[field]

    for alias in FIELD_ALIASES.get(field, ()):

        if alias in extracted:
            return True, extracted[alias]

    return False, None


# ============================================================
# SECTION 4: FIELD-LEVEL ACCURACY
#
# Purpose:
# Compare each of the three candidate extraction fields
# against its corresponding golden reference value.
#
# Concepts:
#   1. Deterministic comparison
#   2. Boolean values
#   3. Field-level evaluation
#   4. Golden-set scoring
#
# Course reference:
#   Week 3 and Week 5
# ============================================================

def score_fields(
    extracted: dict | None,
    gold: dict,
) -> dict[str, bool]:
    """Return the match result for each extraction field."""

    matches = {
        field: False
        for field in EXTRACTION_FIELDS
    }

    # A response that could not be parsed scores zero.
    if not isinstance(extracted, dict):
        return matches

    for field in EXTRACTION_FIELDS:

        present, candidate_value = get_candidate_field(
            extracted,
            field,
        )

        # A missing field must not receive credit.
        if not present:
            continue

        expected_value = gold[field]

        if field == "years_experience_required":

            valid, normalized_value = normalize_years(
                candidate_value
            )

            matches[field] = (
                valid
                and normalized_value == expected_value
            )

        else:

            candidate_text = normalize_text(
                candidate_value
            )

            expected_text = normalize_text(
                expected_value
            )

            matches[field] = (
                candidate_text is not None
                and candidate_text == expected_text
            )

    return matches


# ============================================================
# SECTION 5: OVERALL ACCURACY SCORE
#
# Purpose:
# Convert individual field matches into the assignment's
# required accuracy score from zero to three.
#
# Concepts:
#   1. Boolean aggregation
#   2. sum()
#   3. Deterministic scoring
#
# Course reference:
#   Official MP1 starter template
# ============================================================

def score_accuracy(
    extracted: dict | None,
    gold: dict,
) -> int:
    """Return the number of correctly extracted fields."""

    matches = score_fields(
        extracted,
        gold,
    )

    return sum(matches.values())


# ============================================================
# SECTION 6: EVALUATE ALL CANDIDATE RESULTS
#
# Purpose:
# Apply deterministic scoring to every strategy and
# snippet combination.
#
# Concepts:
#   1. Iteration
#   2. Dictionary lookup
#   3. Record enrichment
#   4. Parse-success measurement
#   5. Experiment integrity
# ============================================================

def evaluate_all(
    results: list[dict],
    golden: dict[str, dict],
) -> list[dict]:
    """Evaluate every saved candidate response."""

    # Verify all expected experiment combinations exist.
    expected_pairs = {
        (strategy, snippet_id)
        for strategy in STRATEGIES
        for snippet_id in golden
    }

    actual_pairs = {
        (row["strategy"], row["snippet_id"])
        for row in results
    }

    if (
        len(results) != len(expected_pairs)
        or actual_pairs != expected_pairs
    ):
        raise ValueError(
            "Candidate results are incomplete "
            "or contain duplicate experiment pairs."
        )

    # API failures should be resolved before evaluation.
    if any(
        row["error"] is not None
        for row in results
    ):
        raise ValueError(
            "Candidate API failures found. "
            "Complete M4 before continuing."
        )

    scored_results = []

    for result in results:

        snippet_id = result["snippet_id"]

        gold = golden[snippet_id]

        extracted = result["parsed_extraction"]

        # Parsing and correctness are separate metrics.
        parse_success = isinstance(extracted, dict)

        field_matches = score_fields(
            extracted,
            gold,
        )

        accuracy = sum(
            field_matches.values()
        )

        # Create a copy to preserve original candidate results.
        scored_result = dict(result)

        scored_result.update({
            "parse_success": parse_success,
            "field_matches": field_matches,
            "accuracy": accuracy,
        })

        scored_results.append(scored_result)

    return scored_results


# ============================================================
# SECTION 7: SAVE EVALUATION RESULTS
#
# Purpose:
# Persist deterministic scores for the LLM judge and
# final comparison report.
#
# Concepts:
#   1. JSON serialization
#   2. File handling
#   3. Data persistence
#   4. Reproducible evaluation
# ============================================================

def save_scored_results(
    results: list[dict],
) -> None:
    """Save deterministic evaluation results."""

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    SCORED_RESULTS_FILE.write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


# ============================================================
# SECTION 8: DISPLAY EVALUATION SUMMARY
#
# Purpose:
# Report overall and strategy-level extraction accuracy.
#
# Concepts:
#   1. Grouping
#   2. Mean calculation
#   3. Percentages
#   4. Field-level metrics
# ============================================================

def show_evaluation_summary(
    results: list[dict],
) -> None:
    """Display deterministic evaluation results."""

    print("\n" + "=" * 70)
    print("M5 - DETERMINISTIC EVALUATION SUMMARY")
    print("=" * 70)

    print("Evaluated records :", len(results))

    print(
        "Parsed records    :",
        sum(row["parse_success"] for row in results),
    )

    print(
        "Perfect answers   :",
        sum(
            row["accuracy"] == MAX_ACCURACY
            for row in results
        ),
    )

    print(
        "Correct fields    :",
        f"{sum(row['accuracy'] for row in results)}"
        f"/{len(results) * MAX_ACCURACY}",
    )

    print("\nStrategy-level results:\n")

    for strategy in STRATEGIES:

        rows = [
            row for row in results
            if row["strategy"] == strategy
        ]

        average = mean(
            row["accuracy"] for row in rows
        )

        parse_rate = mean(
            row["parse_success"] for row in rows
        ) * 100

        print(
            f"{strategy:<12} | "
            f"Accuracy: {average:.2f}/3 | "
            f"Parse rate: {parse_rate:.1f}%"
        )

        # Optional by-field analysis recommended in the FAQ.
        for field in EXTRACTION_FIELDS:

            correct = sum(
                row["field_matches"][field]
                for row in rows
            )

            print(
                f"  {field:<27}: "
                f"{correct}/{len(rows)}"
            )

    print("\nNon-perfect extractions:\n")

    imperfect = [
        row for row in results
        if row["accuracy"] < MAX_ACCURACY
    ]

    if not imperfect:
        print("None")

    for row in imperfect:

        incorrect_fields = [
            field
            for field, matched in row["field_matches"].items()
            if not matched
        ]

        print(
            f"{row['strategy']:<12} "
            f"{row['snippet_id']} | "
            f"Score: {row['accuracy']}/3 | "
            f"Incorrect: {', '.join(incorrect_fields)}"
        )

    print("\nResults saved:", SCORED_RESULTS_FILE)

    print("No additional LLM API calls were made.")


# ============================================================
# SECTION 9: PROGRAM ENTRY POINT
#
# Purpose:
# Load previously saved candidate responses, evaluate
# them and save their deterministic scores.
#
# Concepts:
#   1. Function composition
#   2. Program entry point
#   3. Separation of execution and evaluation
# ============================================================

def main() -> None:

    _, golden = load_datasets()

    candidate_results = load_saved_results()

    scored_results = evaluate_all(
        candidate_results,
        golden,
    )

    save_scored_results(scored_results)

    show_evaluation_summary(scored_results)


if __name__ == "__main__":
    main()
