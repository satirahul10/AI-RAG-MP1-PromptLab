"""
Graded Mini Project 1 - Prompt Lab.

M8: Automated Unit Tests.

Test individual application components without making
real LLM API calls.

Based on Week 3 Day 2:
    - Arrange-Act-Assert
    - Assertions
    - Parametrized testing
    - AsyncMock
    - Boundary replacement
"""

import json

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mp1.mp1_prompt_lab import (
    MODEL,
    TEMPERATURE,
    EXTRACTION_FIELDS,
    load_datasets,
)

from mp1.prompts import STRATEGIES

from mp1.candidate import (
    calculate_cost,
    parse_response,
    run_one,
)

from mp1.evaluation import (
    normalize_text,
    normalize_years,
    score_accuracy,
)

from mp1.judge import (
    validate_judge_response,
    judge_score_band,
)


# ============================================================
# M8 - SECTION 1: DATASET VALIDATION TESTS
#
# Purpose:
# Verify that the instructor's original dataset contains
# the expected records and edge cases.
#
# Concepts:
#   1. Assert statements
#   2. Dataset integrity
#   3. Set comparison
# ============================================================

def test_dataset_record_count():
    """Both datasets must contain exactly ten records."""

    # ARRANGE AND ACT
    snippets, golden = load_datasets()

    # ASSERT
    assert len(snippets) == 10
    assert len(golden) == 10


def test_golden_set_ids():
    """The golden set must contain IDs j01 to j10."""

    _, golden = load_datasets()

    expected_ids = {
        f"j{i:02d}"
        for i in range(1, 11)
    }

    assert set(golden) == expected_ids


def test_golden_set_required_fields():
    """Every golden record must contain the three fields."""

    _, golden = load_datasets()

    for record in golden.values():

        for field in EXTRACTION_FIELDS:

            assert field in record


def test_dataset_experience_edge_cases():
    """Zero experience and unspecified years are different."""

    _, golden = load_datasets()

    assert golden["j05"][
        "years_experience_required"
    ] == 0

    assert golden["j10"][
        "years_experience_required"
    ] is None


# ============================================================
# M8 - SECTION 2: PROMPT STRATEGY TESTS
#
# Purpose:
# Verify that all four prompting strategies are available
# and include the requested input.
#
# Concepts:
#   1. Function registries
#   2. Parametrized tests
#   3. Message structure validation
# ============================================================

def test_all_four_strategies_exist():
    """Verify the four required prompting strategies."""

    assert set(STRATEGIES) == {
        "zero_shot",
        "few_shot",
        "structured",
        "cot",
    }


@pytest.mark.parametrize(
    "strategy_name",
    [
        "zero_shot",
        "few_shot",
        "structured",
        "cot",
    ],
)
def test_prompt_contains_input(strategy_name):
    """Every strategy must include the supplied snippet."""

    # ARRANGE
    snippet = (
        "Example Corp is hiring a Python Developer "
        "with at least 3 years of experience."
    )

    # ACT
    messages = STRATEGIES[strategy_name](snippet)

    combined_content = "\n".join(
        message["content"]
        for message in messages
    )

    # ASSERT
    assert isinstance(messages, list)

    assert len(messages) > 0

    assert snippet in combined_content

    assert all(
        "role" in message
        and "content" in message
        for message in messages
    )


# ============================================================
# M8 - SECTION 3: TOKEN COST CALCULATION
#
# Purpose:
# Verify deterministic cost calculations using the prices
# configured in the application.
#
# Concepts:
#   1. Floating-point arithmetic
#   2. pytest.approx()
#   3. Boundary cases
# ============================================================

def test_candidate_cost_calculation():
    """Calculate cost for 1000 input and 500 output tokens."""

    result = calculate_cost(
        1000,
        500,
        model=MODEL,
    )

    assert result == pytest.approx(
        0.00045
    )


def test_zero_token_cost():
    """Zero input and output tokens must cost zero."""

    assert calculate_cost(
        0,
        0,
        model=MODEL,
    ) == 0.0


def test_judge_cost_calculation():
    """Verify the configured GPT-4o token prices."""

    result = calculate_cost(
        1000,
        500,
        model="gpt-4o",
    )

    assert result == pytest.approx(
        0.0075
    )


# ============================================================
# M8 - SECTION 4: JSON RESPONSE PARSING TESTS
#
# Purpose:
# Verify that model responses can be converted into usable
# Python dictionaries.
#
# Concepts:
#   1. JSON parsing
#   2. Invalid input handling
#   3. Markdown code-fence handling
# ============================================================

@pytest.mark.parametrize(
    "raw_response",
    [
        '{"company": "Example Corp"}',

        '```json\n'
        '{"company": "Example Corp"}'
        '\n```',

        'Here is the extracted information:\n'
        '{"company": "Example Corp"}',
    ],
)
def test_parse_valid_json(raw_response):
    """Extract JSON from different response formats."""

    result = parse_response(raw_response)

    assert result == {
        "company": "Example Corp",
    }


@pytest.mark.parametrize(
    "raw_response",
    [
        "",
        "This is not JSON",
        '{"company": ',
        "[1, 2, 3]",
        "null",
    ],
)
def test_parse_invalid_json(raw_response):
    """Invalid or unsupported responses return None."""

    assert parse_response(raw_response) is None


# ============================================================
# M8 - SECTION 5: NORMALIZATION TESTS
#
# Purpose:
# Verify consistent handling of strings and experience
# values before deterministic evaluation.
#
# Concepts:
#   1. Parametrization
#   2. Case normalization
#   3. Whitespace normalization
#   4. Null handling
#   5. Type validation
# ============================================================

@pytest.mark.parametrize(
    "value, expected",
    [
        (" Acme Corp ", "acme corp"),
        ("DATA ANALYST", "data analyst"),
        ("Northwind Ltd.", "northwind ltd."),
    ],
)
def test_normalize_text(value, expected):
    """Normalize case and surrounding whitespace."""

    assert normalize_text(value) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (5, (True, 5)),
        ("5+", (True, 5)),
        ("around 6 years", (True, 6)),
        ("3 to 5", (True, 3)),
        ("between three and five years", (True, 3)),
        ("three", (True, 3)),
        (0, (True, 0)),
        (None, (True, None)),
        (True, (False, None)),
        (-1, (False, None)),
        ("unknown", (False, None)),
    ],
)
def test_normalize_years(value, expected):
    """Exercise valid and invalid experience values."""

    assert normalize_years(value) == expected


# ============================================================
# M8 - SECTION 6: DETERMINISTIC SCORING TESTS
#
# Purpose:
# Verify the field-level scoring system.
#
# Concepts:
#   1. Exact-match evaluation
#   2. Partial credit
#   3. Missing values
#   4. Expected failure cases
# ============================================================

@pytest.fixture
def golden_example():
    """
    Return a reusable synthetic golden-set record.

    A fixture provides common test data to different
    test functions.
    """

    return {
        "company": "Sample Corp",
        "role": "Developer",
        "years_experience_required": 5,
    }


def test_perfect_extraction(golden_example):
    """All three correct fields should receive 3 points."""

    extracted = {
        "company": " sample corp ",
        "role": "developer",
        "years_experience_required": "5+",
    }

    assert score_accuracy(
        extracted,
        golden_example,
    ) == 3


def test_partial_extraction(golden_example):
    """Two correct fields should receive 2 points."""

    extracted = {
        "company": "Sample Corp",
        "role": "Manager",
        "years_experience_required": 5,
    }

    assert score_accuracy(
        extracted,
        golden_example,
    ) == 2


def test_invalid_extraction(golden_example):
    """An unparseable extraction should receive zero."""

    assert score_accuracy(
        None,
        golden_example,
    ) == 0


def test_punctuation_difference(golden_example):
    """
    Trailing punctuation remains significant under
    the deterministic evaluation rules.

    This protects the original scoring methodology.
    """

    extracted = {
        "company": "Sample Corp.",
        "role": "Developer",
        "years_experience_required": 5,
    }

    assert score_accuracy(
        extracted,
        golden_example,
    ) == 2


def test_zero_and_null_are_different():
    """Zero years must not match unspecified experience."""

    golden = {
        "company": "Sample Corp",
        "role": "Developer",
        "years_experience_required": None,
    }

    extracted = {
        "company": "Sample Corp",
        "role": "Developer",
        "years_experience_required": 0,
    }

    assert score_accuracy(
        extracted,
        golden,
    ) == 2


def test_missing_and_null_are_different():
    """A missing field must not match an explicit null."""

    golden = {
        "company": "Sample Corp",
        "role": "Developer",
        "years_experience_required": None,
    }

    extracted = {
        "company": "Sample Corp",
        "role": "Developer",
    }

    assert score_accuracy(
        extracted,
        golden,
    ) == 2


def test_explicit_null_matches():
    """An explicitly returned null should match null."""

    golden = {
        "company": "Sample Corp",
        "role": "Developer",
        "years_experience_required": None,
    }

    assert score_accuracy(
        golden.copy(),
        golden,
    ) == 3


# ============================================================
# M8 - SECTION 7: LLM JUDGE VALIDATION TESTS
#
# Purpose:
# Verify the judge response schema and score boundaries
# without calling the actual judge model.
#
# Concepts:
#   1. JSON response validation
#   2. Expected exceptions
#   3. Boundary-value analysis
# ============================================================

def test_valid_judge_response():
    """A valid integer score and justification are accepted."""

    raw = json.dumps({
        "score": 25,
        "justification": "All extracted fields are correct.",
    })

    result = validate_judge_response(raw)

    assert result is not None


@pytest.mark.parametrize(
    "raw",
    [
        '{"score": 26, "justification": "Invalid"}',
        '{"score": 0, "justification": "Invalid"}',
        '{"score": true, "justification": "Invalid"}',
        '{"score": 2.5, "justification": "Invalid"}',
        '{"score": 20}',
        "Not JSON",
    ],
)
def test_invalid_judge_response(raw):
    """Invalid judge responses must be rejected."""

    with pytest.raises(ValueError):
        validate_judge_response(raw)


@pytest.mark.parametrize(
    "score, expected_band",
    [
        (1, 1),
        (6, 1),
        (7, 2),
        (12, 2),
        (13, 3),
        (18, 3),
        (19, 4),
        (25, 4),
    ],
)
def test_judge_rubric_band(score, expected_band):
    """Verify every boundary of the derived rubric bands."""

    assert judge_score_band(
        score
    ) == expected_band


# ============================================================
# M8 - SECTION 8: ASYNCHRONOUS CANDIDATE TEST
#
# Purpose:
# Test the actual candidate execution function without
# connecting to OpenAI.
#
# Concepts:
#   1. AsyncMock
#   2. Awaitable functions
#   3. SimpleNamespace
#   4. Replacing an external boundary
#   5. Verifying API arguments
# ============================================================

@pytest.mark.asyncio
async def test_candidate_with_mocked_openai():
    """
    Replace the OpenAI completion method with AsyncMock.

    Verify that the application:
        1. Calls the configured model.
        2. Uses the configured temperature.
        3. Parses the returned JSON.
        4. Records token usage.
        5. Calculates the expected cost.
    """

    # ARRANGE
    snippets, golden = load_datasets()

    snippet = snippets[0]

    expected = {
        field: golden["j01"][field]
        for field in EXTRACTION_FIELDS
    }

    # Construct a fake OpenAI response.
    fake_response = SimpleNamespace(

        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(expected),
                ),
                finish_reason="stop",
            ),
        ],

        usage=SimpleNamespace(
            prompt_tokens=1000,
            completion_tokens=500,
            total_tokens=1500,
        ),
    )

    # Replace the external async completion method.
    mocked_create = AsyncMock(
        return_value=fake_response,
    )

    # Build a fake client with the same attribute structure
    # as the OpenAI client used by our application.
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=mocked_create,
            ),
        ),
    )

    # ACT
    result = await run_one(
        fake_client,
        "zero_shot",
        snippet,
    )

    # ASSERT
    mocked_create.assert_awaited_once()

    call_arguments = (
        mocked_create.call_args.kwargs
    )

    assert call_arguments["model"] == MODEL

    assert (
        call_arguments["temperature"]
        == TEMPERATURE
    )

    assert result["error"] is None

    assert result["parsed_extraction"] == expected

    assert result["input_tokens"] == 1000

    assert result["output_tokens"] == 500

    assert result["cost_usd"] == pytest.approx(
        0.00045
    )

    assert result["retries"] == 0
