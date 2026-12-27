# AI-RAG-MP1-PromptLab

## Graded Mini Project 1 - Prompt Lab

**Author:** Rahul Sati

**Course:** Python AI Engineering

**Curriculum:** Weeks 1-5 - Foundations

## 1. Project objective

This project compares four LLM prompting strategies on
the same structured information extraction task.

The objective is to make an evidence-based comparison
using accuracy, JSON parse rate, semantic judge score,
token cost and response latency.

## 2. Extraction task

Extract the following fields from ten instructor-provided
job posting snippets:

- `company`
- `role`
- `years_experience_required`

The extracted results are evaluated against the provided
golden reference dataset.

## 3. Prompting strategies

1. Zero-shot prompting
2. Few-shot prompting
3. Structured / role-based prompting
4. Chain-of-thought prompting

All four strategies use the same candidate model and
temperature to isolate the effect of prompt design.

## 4. Experiment configuration

| Setting | Value |
|---|---|
| Python version | 3.10.14 |
| Candidate model | gpt-4o-mini |
| Judge model | gpt-4o |
| Temperature | 0.0 |
| Job snippets | 10 |
| Prompting strategies | 4 |
| Candidate evaluations | 40 |
| Judge evaluations | 40 |
| Async batch size | 5 |

## 5. Project structure

    AI-RAG-MP1-PromptLab/
    |
    |-- mp1/
    |   |-- __init__.py
    |   |-- mp1_prompt_lab.py
    |   |-- prompts.py
    |   |-- candidate.py
    |   |-- evaluation.py
    |   |-- judge.py
    |   |-- comparison.py
    |   |-- mp1_comparison.md
    |   |-- mp1_writeup.md
    |   |
    |   |-- data/
    |   |   |-- job_snippets.jsonl
    |   |   |-- golden_set.jsonl
    |   |
    |   |-- results/
    |       |-- candidate_results.json
    |       |-- scored_results.json
    |       |-- judged_results.json
    |       |-- comparison.csv
    |
    |-- tests/
    |   |-- __init__.py
    |   |-- test_prompt_lab.py
    |   |-- test_experiment_results.py
    |
    |-- pytest.ini
    |-- requirements.txt
    |-- requirements-dev.txt
    |-- .gitignore
    |-- README.md

## 6. Installation

Install the application dependencies:

    python -m pip install -r requirements.txt

Install development and testing dependencies:

    python -m pip install -r requirements-dev.txt

The candidate and judge stages require the OPENAI_API_KEY
environment variable.

API credentials must never be committed to Git.

## 7. Running the application

Run the complete experiment:

    python -m mp1.mp1_prompt_lab --stage all

Validate the datasets:

    python -m mp1.mp1_prompt_lab --stage validate

Run candidate extraction:

    python -m mp1.mp1_prompt_lab --stage candidate

Run deterministic evaluation:

    python -m mp1.mp1_prompt_lab --stage evaluate

Run LLM-as-a-Judge evaluation:

    python -m mp1.mp1_prompt_lab --stage judge

Generate the comparison from existing results:

    python -m mp1.mp1_prompt_lab --stage report

Valid cached candidate and judge results are reused.
This avoids unnecessary model calls during development.

The report stage does not require an OpenAI API key.

## 8. Evaluation methodology

Deterministic accuracy is measured on a scale of 0-3,
awarding one point for each correctly extracted field.

Company names and job titles are compared using case
and whitespace normalisation.

Experience values are normalised to their minimum
required integer value where applicable.

Zero experience and unspecified experience are treated
as different values.

The JSON parse rate measures successful extraction of
a JSON object from each candidate response.

GPT-4o evaluates the semantic correctness of the
candidate extractions on a scale of 1-25.

A derived 1-4 rubric band is also recorded because the
starter materials refer to a four-point judge scale.
This mapping is project-defined and is not an official
conversion between the two scales.

## 9. Experiment findings

| Strategy | Accuracy | Parse rate | Judge score | Candidate cost | Median latency |
|---|---:|---:|---:|---:|---:|
| Zero-shot | 2.80/3 | 100% | 25/25 | $0.000333 | 1.47 s |
| Few-shot | 3.00/3 | 100% | 25/25 | $0.0005175 | 1.29 s |
| Structured | 2.80/3 | 100% | 25/25 | $0.000618 | 1.37 s |
| CoT | 2.80/3 | 100% | 25/25 | $0.0004296 | 1.58 s |

Few-shot achieved the highest deterministic accuracy
and the lowest median latency in this experiment.

Zero-shot achieved the lowest candidate cost.

All four strategies achieved complete JSON parse
success and identical maximum LLM judge scores.

The six deterministic mismatches were caused by trailing
periods in two company names.

## 10. Recorded experiment expenditure

| Component | Estimated cost |
|---|---:|
| Candidate extraction | $0.001898 |
| LLM judge | $0.068560 |
| Total | $0.070458 |

These costs are calculated using recorded token
consumption and configured token prices. They are
not independently verified billing amounts.

## 11. Automated testing

Run the complete regression test suite:

    python -m pytest -q

Verified test results:

- Unit tests: 57 passed
- Integration tests: 11 passed
- Total: 68 passed

The tests cover dataset integrity, prompting,
JSON parsing, token cost calculations, normalisation,
accuracy scoring, judge response validation,
mocked asynchronous API execution and result aggregation.

The automated tests make no real LLM API calls.
Integration tests require the saved experiment results.

## 12. Curriculum alignment

| Week | Application |
|---|---|
| Week 1 | Prompt design, measurement and token cost |
| Week 2 | Async execution, batching and retries |
| Week 3 | Modular code, automated tests and AsyncMock |
| Week 4 | Structured outputs, model usage and latency |
| Week 5 | Golden-set evaluation and LLM-as-a-Judge |

## 13. Limitations

- The experiment contains only ten job snippets.
- Each strategy was evaluated once per snippet.
- Model outputs can vary even at temperature zero.
- The LLM judge showed a ceiling effect, awarding
  maximum scores to every response.
- Exact-match scoring treats trailing punctuation
  differences as mismatches.
- The findings should not be generalised to other
  datasets without additional evaluation.

## 14. Deliverables

- [Runnable experiment](mp1/mp1_prompt_lab.py)
- [Strategy comparison](mp1/mp1_comparison.md)
- [Project reflection](mp1/mp1_writeup.md)
- [Comparison CSV](mp1/results/comparison.csv)
- [Automated tests](tests/)

