# Results

Written by `evals/run_eval.py`; do not edit by hand. Intervals are 95% bootstrap intervals over cases.
Criteria coverage is N/A because no coverage criteria are loaded (CMS is not used).

## Suite: smoke

| System | Model | Cases | Citation validity | Unsupported claims | Criteria coverage | First draft pass | Pass after retry | Point recall | BERTScore F1 | Judge (mean of 4) | p50 latency (s) | Tokens/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_rag | qwen2.5-1.5b-instruct-q4_k_m | 10 | 0.58 [0.36, 0.76] | 0.42 [0.24, 0.64] | N/A | 0.00 [0.00, 0.00] | 0.10 [0.00, 0.30] | not run | not run | not run | 164 | 12.8 |

**Estimated** electricity cost per 1,000 appeals on this laptop (estimate, not a measurement):

* base_rag: about $0.31, assuming 45 W and $0.15/kWh

## Suite: full

| System | Model | Cases | Citation validity | Unsupported claims | Criteria coverage | First draft pass | Pass after retry | Point recall | BERTScore F1 | Judge (mean of 4) | p50 latency (s) | Tokens/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_rag | qwen2.5-1.5b-instruct-q4_k_m | 50 | 0.47 [0.32, 0.60] | 0.45 [0.30, 0.59] | N/A | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | not run | -0.08 [-0.11, -0.04] | not run | 150 | 14.3 |
| sft_rag | appealai-sft-1.5b-q4_k_m | 50 | 0.70 [0.59, 0.80] | 0.29 [0.20, 0.39] | N/A | 0.26 [0.16, 0.38] | 0.32 [0.20, 0.46] | not run | -0.04 [-0.07, -0.00] | not run | 89 | 13.0 |

**Estimated** electricity cost per 1,000 appeals on this laptop (estimate, not a measurement):

* base_rag: about $0.28, assuming 45 W and $0.15/kWh
* sft_rag: about $0.17, assuming 45 W and $0.15/kWh

Judge metrics show "not run" until a judge server (Phi-4) is configured. BERTScore (roberta-large, rescaled, 0 is about unrelated text) shows "not run" unless run with --bertscore.
