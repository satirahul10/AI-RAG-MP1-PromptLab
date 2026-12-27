"""
Graded Mini Project 1 - Candidate Execution Pipeline.

Purpose:
    Execute the four prompting strategies against the
    official ten job posting snippets.

Responsibilities:
    1. Parse model responses.
    2. Execute asynchronous API requests.
    3. Handle transient failures.
    4. Measure token usage, cost and latency.
    5. Save candidate results for evaluation.
"""

import asyncio
import json
import os
import time

from openai import (
    AsyncOpenAI,
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
    OpenAIError,
)

from mp1.prompts import STRATEGIES

from mp1.mp1_prompt_lab import (
    MODEL,
    TEMPERATURE,
    RESULTS_DIR,
    load_datasets,
)


# ============================================================
# SECTION 0: PIPELINE CONFIGURATION
#
# Purpose:
# Define execution limits, retry configuration, course
# token prices and result storage locations.
#
# Concepts:
#   1. Constants
#   2. Batch configuration
#   3. Timeouts
#   4. Retry configuration
#   5. Token pricing
#
# Course reference:
#   Week 1, Week 2 and Week 4
# ============================================================

BATCH_SIZE = 5

MAX_ATTEMPTS = 3

REQUEST_TIMEOUT = 30.0

# Token prices supplied in the official course starter.
# Values are expressed in USD per one million tokens.
PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}

# Only temporary API failures should be retried.
RETRYABLE_ERRORS = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
)

CANDIDATE_RESULTS_FILE = (
    RESULTS_DIR / "candidate_results.json"
)


# ============================================================
# SECTION 1: COST CALCULATION
#
# Purpose:
# Calculate the estimated API cost using actual token
# usage reported by the model.
#
# Concepts:
#   1. Token pricing
#   2. Input tokens
#   3. Output tokens
#   4. Deterministic calculations
#
# Course reference:
#   Week 1 Day 2 and Week 4 Day 1
# ============================================================

def calculate_cost(
    input_tokens: int,
    output_tokens: int,
    model: str = MODEL,
) -> float:
    """Calculate request cost using the course token rates."""

    input_price, output_price = PRICES[model]

    input_cost = input_tokens * input_price

    output_cost = output_tokens * output_price

    total_cost = (
        input_cost + output_cost
    ) / 1_000_000

    return total_cost


# ============================================================
# SECTION 2: JSON RESPONSE PARSING
#
# Purpose:
# Convert raw model responses into Python dictionaries.
#
# The same parser must be used for all four strategies
# to maintain a fair comparison.
#
# Concepts:
#   1. json.loads()
#   2. JSONDecoder
#   3. JSONDecodeError
#   4. Markdown code fences
#   5. Exception handling
#
# Course reference:
#   Week 2 Day 1 and Week 4 Day 1
# ============================================================

def parse_response(raw_text: str | None) -> dict | None:
    """
    Extract a JSON object from a model response.

    Supports:
        1. Plain JSON.
        2. JSON inside Markdown code fences.
        3. JSON surrounded by explanatory text.

    Returns None when no JSON object can be parsed.
    """

    if not raw_text:
        return None

    text = raw_text.strip()

    # --------------------------------------------------------
    # APPROACH 1: Parse the entire response as JSON.
    # --------------------------------------------------------

    try:
        parsed = json.loads(text)

        # The assignment expects a JSON object.
        # Arrays, strings and other JSON values are rejected.
        return parsed if isinstance(parsed, dict) else None

    except json.JSONDecodeError:
        pass

    # --------------------------------------------------------
    # APPROACH 2: Extract JSON from surrounding text.
    #
    # JSONDecoder.raw_decode() reads one complete JSON value
    # even when additional text follows it.
    #
    # This supports responses containing Markdown fences
    # or explanations before the final JSON object.
    # --------------------------------------------------------

    decoder = json.JSONDecoder()

    objects = []

    position = 0

    while position < len(text):

        start = text.find("{", position)

        if start == -1:
            break

        try:

            parsed, end = decoder.raw_decode(text[start:])

            if isinstance(parsed, dict):
                objects.append(parsed)

            # Continue after the parsed JSON object.
            position = start + end

        except json.JSONDecodeError:

            # Continue searching after the opening brace.
            position = start + 1

    # If multiple complete JSON objects exist, use the final
    # one consistently for every prompting strategy.
    return objects[-1] if objects else None


# ============================================================
# SECTION 3: EXECUTE ONE CANDIDATE REQUEST
#
# Purpose:
# Send one job snippet to one prompting strategy and capture
# its response, token usage, estimated cost and latency.
#
# Concepts:
#   1. AsyncOpenAI
#   2. async and await
#   3. Chat Completions
#   4. time.perf_counter()
#   5. API response usage
#   6. Exponential backoff
#
# Course reference:
#   Week 1, Week 2 and Week 4
# ============================================================

async def run_one(
    client: AsyncOpenAI,
    strategy_name: str,
    snippet: dict,
) -> dict:
    """Execute one strategy against one job posting."""

    # Select the corresponding prompt-generation function.
    prompt_function = STRATEGIES[strategy_name]

    messages = prompt_function(snippet["snippet"])

    # Start wall-clock measurement before the first attempt.
    start_time = time.perf_counter()

    # Create a standard result record.
    result = {
        "strategy": strategy_name,
        "snippet_id": snippet["id"],
        "model": MODEL,
        "temperature": TEMPERATURE,
        "messages": messages,
        "raw_response": None,
        "parsed_extraction": None,
        "input_tokens": None,
        "output_tokens": None,
        "cost_usd": None,
        "latency_s": None,
        "attempts": 0,
        "retries": 0,
        "finish_reason": None,
        "error": None,
    }

    for attempt in range(MAX_ATTEMPTS):

        result["attempts"] = attempt + 1
        result["retries"] = attempt

        try:

            # Every strategy uses exactly the same model
            # and temperature. Only the messages differ.
            response = await client.chat.completions.create(
                model=MODEL,
                temperature=TEMPERATURE,
                messages=messages,
            )

            # Stop latency measurement when the API responds.
            result["latency_s"] = (
                time.perf_counter() - start_time
            )

            # Preserve the original model response.
            raw_text = response.choices[0].message.content

            result["raw_response"] = raw_text

            result["finish_reason"] = (
                response.choices[0].finish_reason
            )

            # Parse the response using our shared parser.
            result["parsed_extraction"] = parse_response(
                raw_text
            )

            # Read actual token usage from the API response.
            if response.usage is not None:

                input_tokens = response.usage.prompt_tokens

                output_tokens = (
                    response.usage.completion_tokens
                )

                result["input_tokens"] = input_tokens

                result["output_tokens"] = output_tokens

                result["cost_usd"] = calculate_cost(
                    input_tokens,
                    output_tokens,
                    MODEL,
                )

            # Successful API call.
            return result

        except RETRYABLE_ERRORS as exc:

            print(
                f"Temporary failure: "
                f"{strategy_name}/{snippet['id']} "
                f"({type(exc).__name__})"
            )

            if attempt == MAX_ATTEMPTS - 1:

                # The final attempt failed.
                result["error"] = type(exc).__name__
                break

            # Week 2 exponential backoff:
            # Attempt 1 failure -> wait 1 second.
            # Attempt 2 failure -> wait 2 seconds.
            delay = 2 ** attempt

            await asyncio.sleep(delay)

        except OpenAIError as exc:

            # Permanent failures such as authentication
            # or invalid requests should not be retried.
            result["error"] = type(exc).__name__

            break

    # Preserve failed requests as experiment records.
    result["latency_s"] = time.perf_counter() - start_time

    return result


# ============================================================
# SECTION 4: SAVE AND LOAD CANDIDATE RESULTS
#
# Purpose:
# Preserve actual experiment results so that subsequent
# evaluation does not repeat successful paid API calls.
#
# Concepts:
#   1. JSON serialization
#   2. File persistence
#   3. pathlib
#   4. Checkpointing
#   5. Reproducible experiments
#
# Course reference:
#   Week 1, Week 2 and MP1 FAQ
# ============================================================

def save_results(results: list[dict]) -> None:
    """Save candidate results to a JSON file."""

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Write to a temporary file first to avoid leaving
    # an incomplete results file if writing is interrupted.
    temporary_file = (
        CANDIDATE_RESULTS_FILE.with_suffix(".tmp")
    )

    temporary_file.write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    temporary_file.replace(
        CANDIDATE_RESULTS_FILE
    )


def load_saved_results() -> list[dict]:
    """Load previously saved candidate results."""

    if not CANDIDATE_RESULTS_FILE.exists():
        return []

    results = json.loads(
        CANDIDATE_RESULTS_FILE.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(results, list):
        raise ValueError(
            "Invalid candidate results file."
        )

    return results


# ============================================================
# SECTION 5: ASYNCHRONOUS BATCH EXECUTION
#
# Purpose:
# Execute all strategy and snippet combinations using
# asyncio.gather() with bounded concurrency.
#
# Concepts:
#   1. Nested loops
#   2. Coroutines
#   3. asyncio.gather()
#   4. Batch processing
#   5. Result caching
#
# Course reference:
#   Week 2 Day 2 and official MP1 starter
# ============================================================

async def run_all(
    client: AsyncOpenAI,
    snippets: list[dict],
) -> list[dict]:
    """Execute all strategy and snippet combinations."""

    # Build the complete experiment:
    # 4 strategies x 10 job snippets = 40 requests.
    tasks = [
        (strategy_name, snippet)
        for strategy_name in STRATEGIES
        for snippet in snippets
    ]

    # Index the planned inputs for cache verification.
    planned = {
        (strategy_name, snippet["id"]): snippet
        for strategy_name, snippet in tasks
    }

    # Load any results from an earlier execution.
    saved_results = load_saved_results()

    results_by_key = {}

    for result in saved_results:

        key = (
            result["strategy"],
            result["snippet_id"],
        )

        if key not in planned:
            raise ValueError(
                f"Unexpected cached result: {key}"
            )

        strategy_name = key[0]

        expected_messages = STRATEGIES[strategy_name](
            planned[key]["snippet"]
        )

        # Prevent us from mixing results generated using
        # different prompts or experiment settings.
        if (
            result["model"] != MODEL
            or result["temperature"] != TEMPERATURE
            or result["messages"] != expected_messages
        ):
            raise ValueError(
                f"Cached experiment differs: {key}. "
                "Preserve the old results before rerunning."
            )

        if key in results_by_key:
            raise ValueError(
                f"Duplicate cached result: {key}"
            )

        results_by_key[key] = result

    # Only missing records or failed API calls need execution.
    # Successful calls with invalid JSON are intentionally
    # preserved because parse failures are evaluation results.
    pending = [
        (strategy_name, snippet)
        for strategy_name, snippet in tasks
        if (
            (strategy_name, snippet["id"])
            not in results_by_key
            or results_by_key[
                (strategy_name, snippet["id"])
            ]["error"] is not None
        )
    ]

    print("\nPlanned requests :", len(tasks))

    print(
        "Cached successes :",
        sum(
            row["error"] is None
            for row in saved_results
        ),
    )

    print("Pending requests :", len(pending))

    def checkpoint():
        """Save completed records in planned task order."""

        ordered = [
            results_by_key[key]
            for key in planned
            if key in results_by_key
        ]

        save_results(ordered)

    # --------------------------------------------------------
    # INITIAL MODEL ACCESS CHECK
    #
    # Execute one planned request first when we have no
    # successful cached results. It is part of the experiment,
    # not an additional paid demonstration.
    # --------------------------------------------------------

    if pending and not any(
        row["error"] is None
        for row in results_by_key.values()
    ):

        strategy_name, snippet = pending.pop(0)

        print("\nChecking candidate model access...")

        first_result = await run_one(
            client,
            strategy_name,
            snippet,
        )

        key = (strategy_name, snippet["id"])

        results_by_key[key] = first_result

        checkpoint()

        if first_result["error"] is not None:

            raise RuntimeError(
                "Candidate model access check failed: "
                f"{first_result['error']}"
            )

        print("Candidate model access: PASSED")

    # --------------------------------------------------------
    # PROCESS REMAINING REQUESTS IN BATCHES
    # --------------------------------------------------------

    for offset in range(
        0,
        len(pending),
        BATCH_SIZE,
    ):

        batch = pending[
            offset:offset + BATCH_SIZE
        ]

        batch_number = offset // BATCH_SIZE + 1

        print(
            f"\nBatch {batch_number}: "
            f"{len(batch)} requests"
        )

        # Execute requests in the batch concurrently.
        batch_results = await asyncio.gather(
            *(
                run_one(client, strategy_name, snippet)
                for strategy_name, snippet in batch
            )
        )

        # Store every completed result.
        for result in batch_results:

            key = (
                result["strategy"],
                result["snippet_id"],
            )

            results_by_key[key] = result

            status = (
                "API ERROR"
                if result["error"]
                else (
                    "PARSED"
                    if result["parsed_extraction"] is not None
                    else "PARSE FAILED"
                )
            )

            cost = result["cost_usd"]

            cost_text = (
                f"${cost:.6f}"
                if cost is not None
                else "unknown"
            )

            print(
                f"{result['strategy']:<12} "
                f"{result['snippet_id']} | "
                f"{status:<12} | "
                f"{cost_text} | "
                f"{result['latency_s']:.2f}s"
            )

        # Save after each batch to protect completed work.
        checkpoint()

    return [
        results_by_key[key]
        for key in planned
        if key in results_by_key
    ]


# ============================================================
# SECTION 6: EXPERIMENT SUMMARY
#
# Purpose:
# Report candidate execution status and resource usage.
#
# Concepts:
#   1. Aggregation
#   2. List comprehensions
#   3. Success and failure counts
#   4. Cost tracking
# ============================================================

def show_candidate_summary(results: list[dict]) -> None:
    """Display the candidate experiment summary."""

    successful = [
        row for row in results
        if row["error"] is None
    ]

    parsed = [
        row for row in successful
        if row["parsed_extraction"] is not None
    ]

    failed = [
        row for row in results
        if row["error"] is not None
    ]

    known_costs = [
        row["cost_usd"]
        for row in results
        if row["cost_usd"] is not None
    ]

    print("\n" + "=" * 60)
    print("M4 - CANDIDATE EXPERIMENT SUMMARY")
    print("=" * 60)

    print("Total results       :", len(results))

    print("Successful API calls:", len(successful))

    print("Parsed JSON objects :", len(parsed))

    print(
        "JSON parse failures :",
        len(successful) - len(parsed),
    )

    print("API failures        :", len(failed))

    print(
        "Recorded token cost :",
        f"${sum(known_costs):.6f}",
    )

    print(
        "Unknown cost records:",
        len(results) - len(known_costs),
    )

    print("Results file        :", CANDIDATE_RESULTS_FILE)


# ============================================================
# SECTION 7: PROGRAM ENTRY POINT
#
# Purpose:
# Validate the input datasets, create the asynchronous
# OpenAI client and execute the candidate experiment.
#
# Concepts:
#   1. Environment variables
#   2. Async client lifecycle
#   3. asyncio.run()
#   4. __main__ guard
# ============================================================

async def main() -> None:
    """Run the candidate experiment."""

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not available."
        )

    # Only the job snippets are passed to the candidate
    # execution pipeline. Golden answers remain separate.
    snippets, _ = load_datasets()

    print("Candidate model :", MODEL)

    print("Temperature     :", TEMPERATURE)

    print("Batch size      :", BATCH_SIZE)

    print("Input records   :", len(snippets))

    print("Strategies      :", len(STRATEGIES))

    # Disable SDK retries to avoid combining hidden retries
    # with our own explicit Week 2 retry mechanism.
    async with AsyncOpenAI(
        timeout=REQUEST_TIMEOUT,
        max_retries=0,
    ) as client:

        results = await run_all(
            client,
            snippets,
        )

    show_candidate_summary(results)


if __name__ == "__main__":
    asyncio.run(main())
