<p align="center"><img src="docs/images/banner.svg" alt="AppealAI: cited, verified appeal letters for denied health insurance claims" width="100%"></p>

**Drafts appeals for denied health insurance claims, where every claim quotes its source and plain code checks every quote before the letter is shown.**

[![CI](https://github.com/krishi-shah/appealai/actions/workflows/ci.yml/badge.svg)](https://github.com/krishi-shah/appealai/actions/workflows/ci.yml)
[![End to end](https://github.com/krishi-shah/appealai/actions/workflows/e2e.yml/badge.svg)](https://github.com/krishi-shah/appealai/actions/workflows/e2e.yml)
[![Images](https://github.com/krishi-shah/appealai/actions/workflows/images.yml/badge.svg)](https://github.com/krishi-shah/appealai/actions/workflows/images.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Runs on kind](https://img.shields.io/badge/deploy-kind%20%2B%20Helm-326ce5)
![Cost](https://img.shields.io/badge/cost-%240-brightgreen)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow)](LICENSE)

> **Research demo. This is not medical, legal or insurance advice.** Do not send a letter from this project to an insurer without review by someone qualified to give that advice.

When a health plan denies a claim, the patient can appeal, but writing a strong appeal means citing the plan's own coverage rules and the medical evidence, which most people cannot do quickly. AppealAI drafts an appeal from a denial letter and a case summary. Every claim in a draft must quote a retrieved source word for word, and plain code, not a model, checks every quote, number and policy criterion before the letter is shown. A letter that fails is shown as "Not verified" with its problems listed. The project trains on real, public, deidentified decisions from California's Independent Medical Review program and runs on a laptop at no cost, on a local Kubernetes cluster.

![AppealAI drafting an appeal from a synthetic demo denial, then verifying every citation](docs/images/demo.gif)

*A real run on the laptop CPU with the fine tuned 1.5B model: pick a synthetic demo denial, draft, and every quote is checked against its source. This letter passed; about two in three do not.*

<table>
  <tr>
    <td width="50%"><img src="docs/images/results.png" alt="Base versus fine tuned results on 50 frozen test cases"></td>
    <td width="50%"><img src="docs/images/ui-verified.jpg" alt="A verified draft letter with its numbered citations"></td>
  </tr>
  <tr>
    <td><sub>Fine tuning on 77 verified letters, measured on 50 frozen 2023+ cases.</sub></td>
    <td><sub>A verified draft: each sentence cites case facts (R) or past won appeals (W).</sub></td>
  </tr>
</table>

## What it can do now

* **Draft an appeal.** Paste a denial letter and a case summary at http://appealai.localhost, or pick a synthetic demo letter. It names the denial type, searches the evidence and drafts a letter on the laptop CPU in about 1.5 to 2 minutes with the fine tuned model, showing each step as it runs.
* **Cite every claim.** Each claim points to a numbered source: a coverage policy or regulation (P), a guideline, PubMed abstract or FDA label (E), a fact from the case (R), or a past California appeal that was won (W). The search covers 60,000 passages and 13,624 won appeals.
* **Check every letter with plain code.** A letter is marked "Verified" only if every quote is word for word in its source and every number, date and code appears in the evidence the claim cites. Otherwise it is shown as "Not verified" with the problems listed, after one redraft.
* **Refuse bad input.** Empty text, text over the length limit, or text that is not a denial gets a plain message. If the database or the model server is down, the message names which one.
* **Measure itself.** A Grafana dashboard shows requests, drafting time, verifier problems, rejected inputs and generation speed. `evals/run_eval.py` scores letters, and a quality gate runs both in the cluster (`make smoke`) and on GitHub.
* **Run anywhere Docker runs.** One Helm chart deploys it on a local kind cluster, with profiles for the 1.5B model, the 7B model, CI and an NVIDIA GPU.
* **Learn from won appeals.** A 1.5B writer fine tuned on 77 teacher letters that passed the verifier raises citation validity on 50 held out 2023+ cases from 0.47 to 0.70 and verified letters from 0 to 32%, at about 60% of the base model's drafting time.

Most letters still fail its own checks: about two in three come back "Not verified".

## Status

| Part | State |
|---|---|
| Data: IMR download, findings splitter, frozen splits, leakage probes | Done ([data card](docs/data_card.md)) |
| Retrieval: 60,000 chunk hybrid index (pgvector + full text, RRF) | Done. Relevance benchmark built; scores wait for hand labels |
| Classifier baselines (TF IDF + logistic regression) | Done ([report](reports/classifier.md)) |
| Appeal graph, verifier, API, UI, tracing, monitoring, network policies on kind | Done, verified end to end in the cluster |
| Evaluation harness, frozen 300 case writer test set, smoke quality gate, end to end CI | Done |
| Writer training data: 500 examples, teacher rewrites of 200 on Kaggle, 81 kept after verifier and quality filters | Done ([report](reports/training_data.md)) |
| SFT of Qwen2.5-1.5B (LoRA, Kaggle T4), served as Q4_K_M GGUF in the cluster | Done |
| Evaluation of base and SFT on the first 50 frozen test cases | Done |
| DPO, 7B training, ModernBERT classifier, Phi-4 judge, full 300 case run | Not done: dropped to keep the project small |

## Results so far

Copied from [reports/results.md](reports/results.md), which `evals/run_eval.py` writes. Intervals are 95% bootstrap intervals over cases. Temperature 0, laptop CPU.

**Writer test set (first 50 of the 300 frozen cases, all 2023 or later, never used for training or tuning):**

| System | Model | Cases | Citation validity | Unsupported claims | Criteria coverage | First draft pass | Pass after retry | Point recall | BERTScore F1 | Judge (mean of 4) | p50 latency (s) | Tokens/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_rag | qwen2.5-1.5b-instruct-q4_k_m | 50 | 0.47 [0.32, 0.60] | 0.45 [0.30, 0.59] | N/A | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | not run | -0.08 [-0.11, -0.04] | not run | 150 | 14.3 |
| sft_rag | appealai-sft-1.5b-q4_k_m | 50 | 0.70 [0.59, 0.80] | 0.29 [0.20, 0.39] | N/A | 0.26 [0.16, 0.38] | 0.32 [0.20, 0.46] | not run | -0.04 [-0.07, -0.00] | not run | 89 | 13.0 |

`base_rag` is Qwen2.5-1.5B-Instruct as released; `sft_rag` is the same model fine tuned on 77 verified teacher letters ([training data](reports/training_data.md)). Both get the same retrieval and the same one redraft. "Pass after retry" is the share of letters the verifier accepts. BERTScore compares each draft with the real reviewer's reasoning (rescaled, so 0 is about the similarity of unrelated text): neither model's letters read much like the reviewer's, and fine tuning changes that only a little. Point recall and the judge rubric need the Phi-4 judge, which was not run. With 50 cases the intervals are wide; the citation validity and pass rate intervals of the two systems do not overlap.

**Smoke suite (10 validation cases, base model), the CI quality gate:**

| System | Model | Cases | Citation validity | Unsupported claims | Criteria coverage | First draft pass | Pass after retry | Point recall | BERTScore F1 | Judge (mean of 4) | p50 latency (s) | Tokens/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_rag | qwen2.5-1.5b-instruct-q4_k_m | 10 | 0.58 [0.36, 0.76] | 0.42 [0.24, 0.64] | N/A | 0.00 [0.00, 0.00] | 0.10 [0.00, 0.30] | not run | not run | not run | 164 | 12.8 |

The quality gate (`evals/thresholds.yaml`) is the smoke run minus 0.05.

The chart above is drawn from `reports/results.json` by `scripts/results_chart.py` (`uv run --with matplotlib python scripts/results_chart.py`).


## Screenshots

| Input | Drafting | Monitoring |
|---|---|---|
| ![Demo denial and case summary loaded](docs/images/ui-input.jpg) | ![Graph steps shown as they run](docs/images/ui-progress.jpg) | ![Grafana dashboard](docs/images/grafana.jpg) |
| A synthetic denial from a fictional plan, and the case summary | Each graph step appears as it runs | Requests by outcome, drafting time, verifier problems, tokens/s |

## Architecture

```mermaid
flowchart LR
    user([Browser]) --> traefik[Traefik ingress]
    traefik --> ui[Streamlit UI]
    traefik --> api[FastAPI]
    ui --> api
    api --> graph{{LangGraph}}
    graph --> pg[(Postgres + pgvector)]
    graph --> llm[llama.cpp<br/>Qwen2.5 GGUF]
    api -. traces .-> phoenix[Phoenix]
    prom[Prometheus] -. metrics .-> api
    grafana[Grafana] --> prom
```

```mermaid
flowchart TD
    classify --> plan --> retrieve --> draft --> verify
    verify -->|passed| finalize
    verify -->|failed, first draft| draft
    verify -->|failed twice| finalize
```

Details, including the prompt budget and the per request JSON schema, are in [docs/architecture.md](docs/architecture.md).

## Quick start

Needs Docker Desktop (about 8 GB of memory for its VM), [uv](https://docs.astral.sh/uv/), kind, helm and kubectl.

```bash
cp .env.example .env        # then replace both change-me values with one new password
make install                # Python dependencies
make cluster                # kind cluster with Traefik and metrics-server
make images                 # build the API and UI images and load them into kind
make deploy                 # install the chart; the first run downloads the 1.1 GB model
```

Then open http://appealai.localhost (UI), http://grafana.appealai.localhost (dashboard), http://phoenix.appealai.localhost (traces) and http://mlflow.appealai.localhost (experiments).

The retrieval index is built from your machine:

```bash
make db-forward                                  # in another terminal: Postgres on localhost:5433
uv run python -m appealai.ingest.corpus          # download HICRIC, openFDA and PubMed sources
uv run python -m appealai.retrieval.index chunks # embed and load 60,000 chunks (about an hour on CPU)
uv run python -m appealai.retrieval.index won-cases
```

The in cluster `ingest` CronJob is suspended and has not been run yet.

For the 7B model, deploy with `make deploy VALUES=deploy/helm/appealai/values-7b.yaml`; that profile turns monitoring off to fit in 16 GB.
With an NVIDIA GPU, `values-gpu.yaml` runs the 1.5B model on the card; the kind node needs GPU access first (see the file). It is untested on real hardware.
Images built from `main` are published as `ghcr.io/krishi-shah/appealai-api` and `ghcr.io/krishi-shah/appealai-ui` (tags `main` and the commit SHA); to use them instead of building, set `images.api` and `images.ui` in your values.

`make teardown` deletes the cluster.

## Evaluation

```bash
make smoke    # in the cluster: 10 validation cases with the base model, then the quality gate
uv run python -m evals.run_eval --system base_rag --suite smoke --model qwen2.5-1.5b-instruct-q4_k_m
uv run python -m evals.check_thresholds          # fails if a gated metric is below its threshold
```

`--suite full` runs the 300 frozen test cases in `evals/datasets/writer_test.txt`. Add `--bertscore` (after `uv sync --group bertscore`, which installs CPU PyTorch) to score drafts against the real reviewer's reasoning, and set `APPEALAI_EVAL_JUDGE_BASE_URL` to an OpenAI compatible server running Phi-4 for point recall and the rubric. The GitHub `e2e` workflow builds everything on kind with a small index and runs the smoke gate weekly and on demand.

## Reproducing training

Training runs on free Kaggle GPUs through `training/kaggle.py`, which pushes a script as a private GPU kernel and downloads its output. It needs `KAGGLE_USERNAME` and `KAGGLE_API_TOKEN` in `.env`.

```bash
uv run python -m appealai.synth.pairs --limit 500 --out data/synth/pairs.jsonl   # writer examples from train cases
uv run python training/kaggle.py dataset data/synth/pairs.jsonl                    # private Kaggle dataset
uv run python training/kaggle.py push training/teacher_kaggle.py --set LIMIT=200   # gpt-oss-20b rewrites, verifier filter
uv run python training/kaggle.py wait appealai-teacher
uv run python training/kaggle.py output appealai-teacher data/synth/teacher
uv run python training/kaggle.py dataset data/synth/pairs.jsonl data/synth/teacher/rewrites.jsonl
uv run python training/kaggle.py push training/sft_kaggle.py                       # LoRA SFT, merge, Q4_K_M GGUF
uv run python training/kaggle.py wait appealai-sft
uv run python training/kaggle.py output appealai-sft data/models/sft
bash scripts/serve_gguf.sh data/models/sft/appealai-sft-1.5b-q4_k_m.gguf           # copy into the cluster volume
make deploy EXTRA=data/models/sft/serve.yaml
```

Both kernels install this repository at the pushed commit and pin every model by revision and SHA256. The teacher run took 3.5 hours and SFT 29 minutes. The private dataset holds IMR derived text and is deleted after training.

## Data and licenses

The code is under the [MIT license](LICENSE). The data and models it uses keep their own licenses, listed below; in particular, anything derived from HICRIC inherits CC BY SA 4.0.

| Source | Use | License |
|---|---|---|
| California DMHC Independent Medical Review decisions | Case facts, labels, won appeals, synthetic demo letters | CC BY (per the data.gov catalog record). Source: California Department of Managed Health Care, IMR Determinations, Trend |
| HICRIC (`Persius/hicric`) | Coverage policies, regulations, guidelines | CC BY SA 4.0 |
| PubMed | Review and guideline abstracts | NCBI terms; used locally, not redistributed |
| openFDA | Drug label indications | CC0 1.0 |
| CMS Medicare Coverage Database | Not used | Skipped: downloading requires accepting AMA and ADA license agreements |

Every model and service license is in [docs/licenses.md](docs/licenses.md). The models used for training data must allow training on their outputs; no Claude, GPT or Gemini output is used.

## Limits

* IMR covers only California managed care plans, and its findings are short summaries written by the reviewer, not full case files.
* The reviewer wrote the case facts knowing the outcome, so outcome prediction from those facts overstates what a real summary would give ([data card](docs/data_card.md)).
* The overturn rate rose from 47% (to 2020) to 68% (2023 on), so probabilities drift; the classifier report shows calibration before and after correction.
* Demo denial letters are synthetic: generated from IMR case facts with fictional insurers.
* **No policy criteria (known gap).** Numbered coverage criteria would come from Medicare NCDs and LCDs in the CMS Medicare Coverage Database, which this project does not use because downloading it requires accepting the AMA and ADA license agreements. The writer still cites HICRIC coverage policy text (up to 3 passages per letter), but those passages have no criterion ids, so no letter is checked against specific criteria and criteria coverage is always reported as not applicable. Policy search also often returns passages about other treatments; the retrieval benchmark will measure how often.
* No model judge was run, so argument quality is not scored beyond the verifier and BERTScore.
* On a laptop CPU the 1.5B model takes about 1.5 minutes per draft after fine tuning (median 89 seconds) and 2.5 minutes before (median 150 seconds).
* The writer was fine tuned on only 77 letters, from one teacher, and the evaluation covers 50 cases, so the gains have wide intervals. Training letters were filtered only by the verifier, not by a judge, so a letter can pass every quote check and still argue weakly.
* IMR cases may be in the base model's pretraining data; this cannot be ruled out.
* "Verified" means every quote and number matches its cited source, not that the source is relevant or the argument is strong. A verified letter can cite a past won appeal about a different treatment.
* On Windows, Python cannot resolve `*.localhost` names (browsers and curl can), so scripts reach cluster services through `kubectl port-forward`.
