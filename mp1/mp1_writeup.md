# Graded Mini Project 1 - Reflection

**Author:** Rahul Sati

## 1. Which strategy won, and on what dimension?

The few-shot strategy achieved the strongest overall result
in my experiment. It obtained a deterministic accuracy of
3.00/3, correctly extracting all three fields from every
job snippet. It also recorded the lowest median latency
of 1.29 seconds.

The other three strategies achieved 2.80/3 accuracy.
However, zero-shot was the cheapest strategy, with a total
candidate cost of $0.000333, compared with $0.0005175 for
few-shot.

All four strategies achieved a 100% JSON parse rate and
an identical judge score of 25/25. These results demonstrate
that selecting a prompting strategy involves balancing
accuracy, cost and latency rather than considering a
single metric.

## 2. What surprised me?

The six deterministic mismatches occurred because the
extracted company names contained trailing periods that
were absent from the golden set. The company identities
were otherwise equivalent. GPT-4o awarded full marks to
all these responses, illustrating the difference between
deterministic exact-match evaluation and semantic evaluation.

Another notable observation was that the judge accounted
for approximately 97.3% of the recorded experiment cost.

The judge also awarded maximum scores to every strategy,
limiting its usefulness for distinguishing performance in
this experiment. This demonstrates why deterministic
evaluation and LLM-based evaluation should complement
rather than replace one another.

## 3. Which strategy would I use for my capstone?

For my RAG capstone project, I would initially consider
few-shot prompting for structured information extraction
tasks where consistent output fields and formatting are
important.

Providing a small number of representative examples can
help communicate the expected response format and treatment
of ambiguous values.

However, I would validate this choice against actual
capstone documents before adopting it as the default
strategy.

## 4. What would I try next?

With another day, I would expand the dataset to include
more ambiguous job descriptions, missing fields, unusual
company names and different experience formats.

I would repeat the experiments to measure consistency,
since temperature zero does not guarantee identical
responses.

I would also compare the original exact-match scores
against an additional punctuation-normalised evaluation
without replacing the original results.

Finally, I would improve judge calibration using
deliberately incorrect examples and human-reviewed
reference judgments.

These additional experiments would help establish whether
the observed few-shot advantage remains consistent on a
broader and more challenging dataset.
