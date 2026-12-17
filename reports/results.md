# Results

Written by `evals/run_eval.py`; do not edit by hand. Intervals are 95% bootstrap intervals over cases.
Criteria coverage is N/A because no coverage criteria are loaded (CMS is not used).

## Suite: smoke

| System | Model | Cases | Citation validity | Unsupported claims | Criteria coverage | First draft pass | Pass after retry | Point recall | Judge (mean of 4) | p50 latency (s) | Tokens/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base_rag | qwen2.5-1.5b-instruct-q4_k_m | 10 | 0.58 [0.36, 0.76] | 0.42 [0.24, 0.64] | N/A | 0.00 [0.00, 0.00] | 0.10 [0.00, 0.30] | not run | not run | 164 | 12.8 |

**Estimated** electricity cost per 1,000 appeals on this laptop (estimate, not a measurement):

* base_rag: about $0.31, assuming 45 W and $0.15/kWh

Judge metrics show "not run" until a judge server (Phi-4) is configured. BERTScore is not computed yet.
