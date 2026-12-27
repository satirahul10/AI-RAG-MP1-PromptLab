# MP1 - Prompt Strategy Comparison

## Experiment configuration

- Candidate model: gpt-4o-mini
- Judge model: gpt-4o
- Candidate temperature: 0.0
- Prompting strategies: 4
- Total candidate responses: 40
- Total successful judgments: 40

## Strategy comparison

| Strategy   | Queries   | Accuracy   | Parse rate   | Judge score   | Candidate cost (USD)   | Median latency (s)   |
|:-----------|:----------|:-----------|:-------------|:--------------|:-----------------------|:---------------------|
| zero_shot  | 10        | 2.80/3     | 100.0%       | 25.00/25      | $0.000333              | 1.47                 |
| few_shot   | 10        | 3.00/3     | 100.0%       | 25.00/25      | $0.000517              | 1.29                 |
| structured | 10        | 2.80/3     | 100.0%       | 25.00/25      | $0.000618              | 1.37                 |
| cot        | 10        | 2.80/3     | 100.0%       | 25.00/25      | $0.000430              | 1.58                 |

## Overall experiment results

- Correct fields: 114/120
- Perfect extractions: 34/40
- Overall accuracy: 95.00%
- JSON parse rate: 100.00%
- Mean judge score: 25.00/25

## Recorded model costs

- Candidate extraction: $0.001898
- LLM-as-a-Judge: $0.068560
- Combined recorded cost: $0.070458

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
