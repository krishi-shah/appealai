# AppealAI

> **Research demo. This is not medical, legal or insurance advice.** Do not send a letter from this project to an insurer without review by someone qualified to give that advice.

When a health plan denies a claim, the patient can appeal, but writing a strong appeal means citing the plan's own coverage rules and the medical evidence, which most people cannot do quickly. AppealAI drafts an appeal from a denial letter and a case summary. Every claim in a draft must quote a retrieved source word for word, and plain code, not a model, checks every quote, number and policy criterion before the letter is shown. A letter that fails is shown as "Not verified" with its problems listed. The project trains on real, public, deidentified decisions from California's Independent Medical Review program and runs on a laptop at no cost, on a local Kubernetes cluster.

## What it can do now

* **Draft an appeal.** Paste a denial letter and a case summary at http://appealai.localhost, or pick a synthetic demo letter. It names the denial type, searches the evidence and drafts a letter on the laptop CPU in about 2 to 3 minutes, showing each step as it runs.
* **Cite every claim.** Each claim points to a numbered source: a coverage policy or regulation (P), a guideline, PubMed abstract or FDA label (E), a fact from the case (R), or a past California appeal that was won (W). The search covers 60,000 passages and 13,624 won appeals.
* **Check every letter with plain code.** A letter is marked "Verified" only if every quote is word for word in its source and every number, date and code appears in the evidence the claim cites. Otherwise it is shown as "Not verified" with the problems listed, after one redraft.
* **Refuse bad input.** Empty text, text over the length limit, or text that is not a denial gets a plain message. If the database or the model server is down, the message names which one.
* **Measure itself.** A Grafana dashboard shows requests, drafting time, verifier problems, rejected inputs and generation speed. `evals/run_eval.py` scores letters, and a quality gate runs both in the cluster (`make smoke`) and on GitHub.
* **Run anywhere Docker runs.** One Helm chart deploys it on a local kind cluster, with profiles for the 1.5B model, the 7B model, CI and an NVIDIA GPU.

It cannot yet write letters that reliably pass its own checks: the writer is the untrained base model, and fine tuning it is the next milestone.

## Status

| Part | State |
|---|---|
| Data: IMR download, findings splitter, frozen splits, leakage probes | Done ([data card](docs/data_card.md)) |
| Retrieval: 60,000 chunk hybrid index (pgvector + full text, RRF) | Done. Relevance benchmark built; scores wait for hand labels |
| Classifier baselines (TF IDF + logistic regression) | Done ([report](reports/classifier.md)) |
| Appeal graph, verifier, API, UI, tracing, monitoring, network policies on kind | Done, verified end to end in the cluster |
| Evaluation harness, frozen 300 case writer test set, smoke quality gate, end to end CI | Done |
| Writer training examples | Builder done; examples not generated yet |
| ModernBERT classifier, teacher rewrites, SFT, DPO, full evaluation | Not started: need free Kaggle GPUs |

## Results so far

Only the smoke suite has been run, on the untrained base model. This table is copied from [reports/results.md](reports/results.md), which `evals/run_eval.py` writes; intervals are 95% bootstrap intervals over cases.

| System | Model | Cases | Citation validity | Unsupported claims | Criteria coverage | First draft pass | Pass after retry | p50 latency (s) | Tokens/s |
|---|---|---|---|---|---|---|---|---|---|
| base_rag | qwen2.5-1.5b-instruct-q4_k_m | 10 | 0.58 [0.36, 0.76] | 0.42 [0.24, 0.64] | N/A | 0.00 [0.00, 0.00] | 0.10 [0.00, 0.30] | 164 | 12.8 |

Ten validation cases at temperature 0. The quality gate (`evals/thresholds.yaml`) is this run minus 0.05. Point recall, the judge rubric and BERTScore are not in the table yet: they need the Phi-4 judge and the full 300 case run on the frozen test set, which come after fine tuning.

A GIF of the UI will be added once the trained model produces letters worth showing.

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

Training runs on free Kaggle GPUs. The notebooks and scripts in `training/` are not written yet; this section will give the exact steps once they are.

## Data and licenses

| Source | Use | License |
|---|---|---|
| California DMHC Independent Medical Review decisions | Case facts, labels, won appeals | Portal "Terms of Use"; under review, so no derived data or weights are published yet |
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
* Evaluation will use a model judge (Phi-4), which has its own biases; agreement with a human will be reported beside it.
* On a laptop CPU the 1.5B model takes about 2 to 3 minutes per draft (median 164 seconds in the smoke run).
* On Windows, Python cannot resolve `*.localhost` names (browsers and curl can), so scripts reach cluster services through `kubectl port-forward`.
