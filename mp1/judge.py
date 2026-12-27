"""
Graded Mini Project 1 - LLM-as-Judge Evaluation.

Purpose:
    Evaluate saved candidate extractions using gpt-4o.

Responsibilities:
    1. Construct an evaluation rubric.
    2. Compare candidates against official golden answers.
    3. Validate judge responses.
    4. Execute asynchronous judge requests.
    5. Track judge costs and latency.
    6. Preserve evaluated results.

Course reference:
    Week 5 Day 2 - LLM-as-Judge.

Note:
    The assignment brief specifies scores from 1 to 25.
    The starter template specifies scores from 1 to 4.
    Both scales are reported using documented rubric bands.
"""

import asyncio
import json
import os
import time

from statistics import mean

from openai import AsyncOpenAI, OpenAIError

from mp1.mp1_prompt_lab import (
    JUDGE_MODEL,
    TEMPERATURE,
    RESULTS_DIR,
    EXTRACTION_FIELDS,
    load_datasets,
)

from mp1.candidate import (
    BATCH_SIZE,
    MAX_ATTEMPTS,
    REQUEST_TIMEOUT,
    RETRYABLE_ERRORS,
    calculate_cost,
    parse_response,
)

from mp1.evaluation import SCORED_RESULTS_FILE

from mp1.prompts import STRATEGIES


# ============================================================
# SECTION 0: JUDGE CONFIGURATION
#
# Purpose:
# Configure the evaluation model and output files.
#
# Concepts:
#   1. Constants
#   2. Centralised configuration
#   3. File paths
#   4. Model separation
# ============================================================

JUDGED_RESULTS_FILE = RESULTS_DIR / "judged_results.json"

JUDGE_RUBRIC_VERSION = "v1"


# ============================================================
# SECTION 1: EVALUATION RUBRIC
#
# Purpose:
# Define consistent instructions for judging every candidate.
#
# Concepts:
#   1. LLM-as-Judge
#   2. Rubric-based evaluation
#   3. System prompts
#   4. Grounded evaluation
#   5. Bias reduction
#
# Course reference:
#   Week 5 Day 2 and MP1 starter template
# ============================================================

JUDGE_SYSTEM_PROMPT = """
You are a strict and fair evaluator of structured information
extraction from job postings.

TASK:
Evaluate the candidate extraction against the original job
posting and the official golden reference.

Evaluate these three fields:
- company
- role
- years_experience_required

RUBRIC:

19-25:
All three fields are correct.

13-18:
Two fields are correct and no information has been fabricated.

7-12:
One field is correct, or the extraction fabricates information.

1-6:
No fields are correct, or the extraction is unusable.

EVALUATION RULES:

- Use the original job posting and golden reference.
- Ignore surrounding whitespace and differences in letter case.
- Recognise equivalent representations of experience values.
- Distinguish zero experience from unspecified experience.
- Penalise fabricated information.
- Do not reward unnecessary length.
- Do not prefer any prompting strategy.
- Do not invent facts.

Return only one valid JSON object with exactly these fields:

{
    "score": 25,
    "justification": "Brief evidence-based explanation."
}

The score must be an integer between 1 and 25.

The example score above describes the output format only.
Choose the actual score based on the supplied evidence.
"""


# ============================================================
# SECTION 2: BUILD THE JUDGE PROMPT
#
# Purpose:
# Supply the source posting, official reference and candidate
# extraction to the judge.
#
# Concepts:
#   1. Message roles
#   2. JSON serialization
#   3. Structured prompts
#   4. Separation of candidate and judge inputs
# ============================================================

def build_judge_messages(
    snippet_text: str,
    extracted: dict | None,
    golden: dict,
) -> list[dict]:
    """Construct the messages required by the judge."""

    # Only the expected extraction fields are supplied
    # from the official reference.
    reference = {
        field: golden[field]
        for field in EXTRACTION_FIELDS
    }

    # Include official clarification notes when present.
    if golden.get("notes"):
        reference["notes"] = golden["notes"]

    # We do not reveal the strategy name or deterministic
    # accuracy score to the judge.
    #
    # This reduces the risk of preference or anchoring bias.
    user_prompt = (
        f"ORIGINAL JOB POSTING:\n{snippet_text}\n\n"

        "OFFICIAL GOLDEN REFERENCE:\n"
        f"{json.dumps(reference, ensure_ascii=False)}\n\n"

        "CANDIDATE EXTRACTION:\n"
        f"{json.dumps(extracted, ensure_ascii=False)}\n\n"

        "Evaluate the extraction using the supplied rubric."
    )

    return [
        {
            "role": "system",
            "content": JUDGE_SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]


# ============================================================
# SECTION 3: VALIDATE THE JUDGE RESPONSE
#
# Purpose:
# Ensure the judge returns a valid integer score and
# an evidence-based justification.
#
# Concepts:
#   1. JSON parsing
#   2. Type checking
#   3. Range validation
#   4. Exception handling
#
# Course reference:
#   Week 2 and Week 4
# ============================================================

def validate_judge_response(
    raw_response: str | None,
) -> dict:
    """Parse and validate the judge output."""

    parsed = parse_response(raw_response)

    if parsed is None:
        raise ValueError(
            "Judge did not return a valid JSON object."
        )

    score = parsed.get("score")

    justification = parsed.get("justification")

    # Reject Boolean values, floats and out-of-range scores.
    if type(score) is not int or not 1 <= score <= 25:

        raise ValueError(
            "Judge score must be an integer from 1 to 25."
        )

    if (
        not isinstance(justification, str)
        or not justification.strip()
    ):

        raise ValueError(
            "Judge justification is missing."
        )

    return {
        "score": score,
        "justification": justification.strip(),
    }


# ============================================================
# SECTION 4: FOUR-LEVEL RUBRIC BAND
#
# Purpose:
# Produce the corresponding four-level score specified in
# the starter notebook.
#
# Concepts:
#   1. Conditional statements
#   2. Score ranges
#   3. Deterministic score mapping
# ============================================================

def judge_score_band(score: int) -> int:
    """Map a 1-25 judge score to its 1-4 rubric band."""

    if type(score) is not int or not 1 <= score <= 25:
        raise ValueError("Invalid judge score.")

    if score >= 19:
        return 4

    if score >= 13:
        return 3

    if score >= 7:
        return 2

    return 1


# ============================================================
# SECTION 5: EXECUTE ONE JUDGE REQUEST
#
# Purpose:
# Evaluate one candidate response using gpt-4o.
#
# Concepts:
#   1. AsyncOpenAI
#   2. async and await
#   3. Token usage
#   4. Latency measurement
#   5. Retry with exponential backoff
#
# Course reference:
#   Week 2, Week 4 and Week 5
# ============================================================

async def score_llm_judge(
    client: AsyncOpenAI,
    result: dict,
    snippet: dict,
    golden: dict,
) -> dict:
    """Evaluate one candidate extraction."""

    messages = build_judge_messages(
        snippet["snippet"],
        result["parsed_extraction"],
        golden,
    )

    # Preserve the original candidate and deterministic scores.
    judged = dict(result)

    judged.update({
        "judge_model": JUDGE_MODEL,
        "judge_temperature": TEMPERATURE,
        "judge_rubric_version": JUDGE_RUBRIC_VERSION,
        "judge_messages": messages,
        "llm_judge_score": None,
        "llm_judge_score_4": None,
        "judge_justification": None,
        "judge_raw_response": None,
        "judge_input_tokens": None,
        "judge_output_tokens": None,
        "judge_cost_usd": None,
        "judge_latency_s": None,
        "judge_attempts": 0,
        "judge_error": None,
    })

    start_time = time.perf_counter()

    for attempt in range(MAX_ATTEMPTS):

        judged["judge_attempts"] = attempt + 1

        try:

            response = await client.chat.completions.create(
                model=JUDGE_MODEL,
                temperature=TEMPERATURE,
                messages=messages,
            )

            judged["judge_latency_s"] = (
                time.perf_counter() - start_time
            )

            raw_response = (
                response.choices[0].message.content
            )

            judged["judge_raw_response"] = raw_response

            # Record judge token usage separately from
            # the candidate model's token usage.
            if response.usage is not None:

                input_tokens = (
                    response.usage.prompt_tokens
                )

                output_tokens = (
                    response.usage.completion_tokens
                )

                judged["judge_input_tokens"] = input_tokens

                judged["judge_output_tokens"] = output_tokens

                judged["judge_cost_usd"] = calculate_cost(
                    input_tokens,
                    output_tokens,
                    JUDGE_MODEL,
                )

            # Validate the returned score and justification.
            verdict = validate_judge_response(
                raw_response
            )

            judged["llm_judge_score"] = verdict["score"]

            judged["llm_judge_score_4"] = judge_score_band(
                verdict["score"]
            )

            judged["judge_justification"] = (
                verdict["justification"]
            )

            return judged

        except RETRYABLE_ERRORS as exc:

            print(
                f"Temporary judge failure: "
                f"{result['strategy']}/"
                f"{result['snippet_id']} "
                f"({type(exc).__name__})"
            )

            if attempt == MAX_ATTEMPTS - 1:

                judged["judge_error"] = type(exc).__name__

                break

            await asyncio.sleep(2 ** attempt)

        except (OpenAIError, ValueError) as exc:

            # Permanent API failures and invalid judge
            # responses are recorded rather than hidden.
            judged["judge_error"] = type(exc).__name__

            break

    judged["judge_latency_s"] = (
        time.perf_counter() - start_time
    )

    return judged


# ============================================================
# SECTION 6: SAVE AND LOAD JUDGE RESULTS
#
# Purpose:
# Preserve successful judge responses to avoid repeating
# unnecessary paid requests.
#
# Concepts:
#   1. JSON serialization
#   2. File persistence
#   3. Checkpointing
# ============================================================

def save_judged_results(results: list[dict]) -> None:
    """Save judge results safely."""

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_file = (
        JUDGED_RESULTS_FILE.with_suffix(".tmp")
    )

    temporary_file.write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    temporary_file.replace(JUDGED_RESULTS_FILE)


def load_judged_results() -> list[dict]:
    """Load previously saved judge results."""

    if not JUDGED_RESULTS_FILE.exists():
        return []

    return json.loads(
        JUDGED_RESULTS_FILE.read_text(
            encoding="utf-8"
        )
    )


# ============================================================
# SECTION 7: ASYNCHRONOUS JUDGE PIPELINE
#
# Purpose:
# Evaluate every candidate result using the same judge,
# rubric and execution conditions.
#
# Concepts:
#   1. asyncio.gather()
#   2. Batch processing
#   3. Result caching
#   4. Consistent evaluation
# ============================================================

async def judge_all(
    client: AsyncOpenAI,
    scored_results: list[dict],
    snippets: dict[str, dict],
    golden: dict[str, dict],
) -> list[dict]:
    """Execute the judge against all candidate results."""

    planned = {
        (row["strategy"], row["snippet_id"]): row
        for row in scored_results
    }

    if len(planned) != len(scored_results):

        raise ValueError(
            "Duplicate experiment records detected."
        )

    expected_pairs = {
        (strategy, snippet_id)
        for strategy in STRATEGIES
        for snippet_id in golden
    }

    if set(planned) != expected_pairs:
        raise ValueError("Incomplete experiment results.")

    results_by_key = {}

    # Restore previously saved judge results.
    for row in load_judged_results():

        key = (
            row["strategy"],
            row["snippet_id"],
        )

        if key not in planned or key in results_by_key:

            raise ValueError(
                f"Unexpected or duplicate cached result: {key}"
            )

        original = planned[key]

        # Confirm the saved judge response belongs to
        # the same original candidate result.
        if any(
            row.get(field) != value
            for field, value in original.items()
        ):

            raise ValueError(
                f"Cached candidate differs: {key}"
            )

        snippet_id = row["snippet_id"]

        expected_messages = build_judge_messages(
            snippets[snippet_id]["snippet"],
            original["parsed_extraction"],
            golden[snippet_id],
        )

        if (
            row["judge_model"] != JUDGE_MODEL
            or row["judge_temperature"] != TEMPERATURE
            or row["judge_rubric_version"] != JUDGE_RUBRIC_VERSION
            or row["judge_messages"] != expected_messages
        ):

            raise ValueError(
                f"Cached judge configuration differs: {key}"
            )

        results_by_key[key] = row

    # Only missing or failed judge results require new calls.
    pending = [
        row
        for key, row in planned.items()
        if (
            key not in results_by_key
            or results_by_key[key]["judge_error"] is not None
        )
    ]

    print("Planned judge requests :", len(planned))
    print("Pending judge requests :", len(pending))

    def checkpoint():

        save_judged_results([
            results_by_key[key]
            for key in planned
            if key in results_by_key
        ])

    # Verify judge access using the first planned request.
    # This is part of the experiment, not an extra call.
    if pending and not any(
        row["judge_error"] is None
        for row in results_by_key.values()
    ):

        first = pending.pop(0)

        snippet_id = first["snippet_id"]

        print("\nChecking judge model access...")

        judged = await score_llm_judge(
            client,
            first,
            snippets[snippet_id],
            golden[snippet_id],
        )

        results_by_key[
            (first["strategy"], snippet_id)
        ] = judged

        checkpoint()

        if judged["judge_error"] is not None:

            raise RuntimeError(
                "Judge model access check failed: "
                f"{judged['judge_error']}"
            )

        print("Judge model access: PASSED")

    for offset in range(
        0,
        len(pending),
        BATCH_SIZE,
    ):

        batch = pending[
            offset:offset + BATCH_SIZE
        ]

        print(
            f"\nJudge batch "
            f"{offset // BATCH_SIZE + 1}: "
            f"{len(batch)} requests"
        )

        batch_results = await asyncio.gather(
            *(
                score_llm_judge(
                    client,
                    row,
                    snippets[row["snippet_id"]],
                    golden[row["snippet_id"]],
                )
                for row in batch
            )
        )

        for judged in batch_results:

            key = (
                judged["strategy"],
                judged["snippet_id"],
            )

            results_by_key[key] = judged

            if judged["judge_error"]:

                print(
                    f"{key[0]:<12} {key[1]} | "
                    f"ERROR: {judged['judge_error']}"
                )

                continue

            print(
                f"{key[0]:<12} {key[1]} | "
                f"Accuracy: {judged['accuracy']}/3 | "
                f"Judge: {judged['llm_judge_score']}/25 | "
                f"Band: {judged['llm_judge_score_4']}/4"
            )

        checkpoint()

    return [
        results_by_key[key]
        for key in planned
        if key in results_by_key
    ]


# ============================================================
# SECTION 8: JUDGE EVALUATION SUMMARY
#
# Purpose:
# Display strategy-level judge results and total judge
# expenditure.
#
# Concepts:
#   1. Aggregation
#   2. Mean scores
#   3. Cost separation
#   4. Evaluation completeness
# ============================================================

def show_judge_summary(results: list[dict]) -> None:
    """Display judge evaluation results."""

    successful = [
        row for row in results
        if row["judge_error"] is None
    ]

    known_costs = [
        row["judge_cost_usd"]
        for row in results
        if row["judge_cost_usd"] is not None
    ]

    print("\n" + "=" * 70)
    print("M6 - LLM-AS-JUDGE EVALUATION SUMMARY")
    print("=" * 70)

    print("Total records        :", len(results))
    print("Successful judgments :", len(successful))

    print(
        "Judge failures       :",
        len(results) - len(successful),
    )

    print(
        "Recorded judge cost  :",
        f"${sum(known_costs):.6f}",
    )

    print(
        "Unknown judge costs  :",
        len(results) - len(known_costs),
    )

    print("\nStrategy-level judge results:\n")

    for strategy in STRATEGIES:

        rows = [
            row
            for row in successful
            if row["strategy"] == strategy
        ]

        if not rows:
            continue

        score_25 = mean(
            row["llm_judge_score"]
            for row in rows
        )

        score_4 = mean(
            row["llm_judge_score_4"]
            for row in rows
        )

        print(
            f"{strategy:<12} | "
            f"Judge: {score_25:.2f}/25 | "
            f"Band: {score_4:.2f}/4 | "
            f"Evaluated: {len(rows)}/10"
        )

    print("\nResults saved:", JUDGED_RESULTS_FILE)


# ============================================================
# SECTION 9: PROGRAM ENTRY POINT
#
# Purpose:
# Load saved results, initialise the judge client and
# run the model-based evaluation.
#
# Concepts:
#   1. Function composition
#   2. Environment variables
#   3. Async client lifecycle
#   4. asyncio.run()
# ============================================================

async def main() -> None:

    if not os.environ.get("OPENAI_API_KEY"):

        raise RuntimeError(
            "OPENAI_API_KEY is unavailable."
        )

    snippet_records, golden = load_datasets()

    snippets = {
        row["id"]: row
        for row in snippet_records
    }

    scored_results = json.loads(
        SCORED_RESULTS_FILE.read_text(
            encoding="utf-8"
        )
    )

    print("Judge model :", JUDGE_MODEL)
    print("Temperature :", TEMPERATURE)
    print("Batch size  :", BATCH_SIZE)

    async with AsyncOpenAI(
        timeout=REQUEST_TIMEOUT,
        max_retries=0,
    ) as client:

        results = await judge_all(
            client,
            scored_results,
            snippets,
            golden,
        )

    show_judge_summary(results)


if __name__ == "__main__":
    asyncio.run(main())
