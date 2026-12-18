# Writer training data

Counts from the teacher run (`training/teacher_kaggle.py`, kernel output `summary.json` and `rewrites.jsonl`). The letters themselves contain IMR text and are not published.

## Source

* 500 writer examples built by `appealai/synth/pairs.py` from overturned **train split** cases (2020 and earlier). No validation, test or audit case is among them (checked by key).
* Teacher: gpt-oss-20b (Apache 2.0, MXFP4 GGUF), served by llama.cpp on two free Kaggle T4 GPUs, reasoning effort "medium".
* The teacher saw the student's exact prompt plus the real reviewer's reasoning as a guide. The reasoning is never in the student's prompt.
* Scope was cut to the first 200 examples to keep GPU time small.

## Filter

A letter is kept only if:

1. it is valid JSON in the letter schema,
2. it passes the serving verifier (`appealai/agent/verify.py`): every quote word for word in the evidence it cites, every number in that evidence, no duplicate claims, at least one cited source beyond the case facts,
3. it has at least 3 claims, and
4. it cites at least one policy (P) or medical evidence (E) passage when the prompt offered one.

A failing letter gets one redraft with the problems listed, as at serving time. Before checking, quotes that differ from the source only in case, spacing or quote marks are snapped to the source text, and failing claims are dropped if at least 3 claims remain.

## Result

| | Count |
|---|---|
| Examples attempted | 200 |
| Letters kept | 81 (40.5%) |
| Kept after a redraft | 52 |
| Kept after dropping failing claims | 35 |
| Kept with snapped quotes | 21 |
| Kept with no repair | 4 |

Problems in the 119 dropped letters (a letter can have several):

| Problem | Letters |
|---|---|
| quote_mismatch | 98 |
| no_citation | 86 |
| no_policy_or_medical_evidence | 15 |
| unsupported_number | 10 |
| no_outside_evidence | 7 |
| invalid_output | 1 |
| duplicate_claim | 1 |

16 of the kept letters come from the 50 example pilot and were checked again under the final rules.

## SFT

Qwen2.5-1.5B-Instruct, LoRA r 16 on all linear layers, fp16, 2 epochs, learning rate 2e-4, effective batch 8, loss on the letter only. 77 letters trained, 4 held out, none dropped for length (limit 8,192 tokens). Held out loss 0.410 after epoch 1 and 0.385 after epoch 2. 28.8 minutes on one Kaggle T4, including export to a Q4_K_M GGUF.
