# Architecture

AppealAI has an offline side (ingest, split, index, train, evaluate) that produces files, database rows and models, and an online side that drafts one appeal per request. Everything online runs in a local kind cluster through the Helm chart in `deploy/helm/appealai/`.

## Online request

```mermaid
flowchart LR
    user([Browser]) --> traefik[Traefik ingress]
    traefik --> ui[Streamlit UI]
    traefik --> api[FastAPI]
    ui --> api
    api --> graph{{LangGraph}}
    graph --> pg[(Postgres + pgvector<br/>chunks, won_cases)]
    graph --> llm[llama.cpp server<br/>Qwen2.5 GGUF]
    api -. traces .-> phoenix[Phoenix]
    prom[Prometheus] -. scrapes /metrics .-> api
    grafana[Grafana] --> prom
```

## Appeal graph

```mermaid
flowchart TD
    start([denial letter + case summary]) --> classify
    classify[classify<br/>review type, overturn probability] --> plan
    plan[plan<br/>policy query, matching criteria] --> retrieve
    retrieve[retrieve<br/>R facts, P criteria, E evidence, W won cases<br/>fitted to the prompt budget] --> draft
    draft[draft<br/>JSON letter under a per request schema] --> verify
    verify{verify<br/>deterministic checks} -->|passed| finalize
    verify -->|failed, first draft| draft
    verify -->|failed twice| finalize
    finalize([letter, citations, problems, unresolved])
```

* **classify** uses the trained classifier when one is configured; otherwise it reads the review type from the denial letter's wording.
* **plan** searches coverage policies with the requested service (`policy_query`) and keeps up to 5 criteria, plus up to 3 policy passages without criterion ids (HICRIC), which are cited as P evidence but not checked as criteria. Criterion ids would come only from CMS policies, which the project does not use (a known gap, see Limits in the README), so no criteria are found and coverage is reported as not applicable.
* **retrieve** builds the evidence list. Case facts (R) always go in. The denial's reason sentences, policy criteria and policy passages (P), and then medical evidence (E) and won appeals (W) alternate in rank order until the prompt budget runs out. Each item is cut to at most 1,500 characters at a sentence end, so it stays an exact prefix of its source and quotes still match.
* **draft** asks the model for JSON. The schema is built for each request: evidence ids must be ones in that request's list, and every list and string has a maximum size (`appealai/agent/schemas.py::letter_schema`). Without these bounds the base 1.5B model once listed `E1` to `E351` in one claim until it ran out of tokens.
* **verify** is plain code (`appealai/agent/verify.py`). It fails a letter for: unknown evidence ids; claims without an exact quote of at least 15 characters from evidence they cite; numbers, dates or codes not in the cited evidence; required criteria no claim covers; repeated claims; and letters that cite only the case facts.
* A letter that fails twice is returned with its problems listed and labelled "Not verified". It is never shown as verified.

## Context budget

The model server runs an 8,192 token context. The answer gets up to 3,072 tokens, enough for the largest letter the schema allows. The prompt gets the rest: 17,920 characters at a conservative 3.5 characters per token (measured: 4.0 to 4.5 on the demo prompts). Inputs are limited to 8,000 characters per field so the case facts alone always fit.

## Retrieval

One SQL query fuses an HNSW cosine search over BGE small embeddings with Postgres full text search by reciprocal rank fusion (k = 60), with filters inside both branches. The index holds 60,000 chunks: coverage policy and regulatory text from HICRIC, clinical guidelines, PubMed reviews and openFDA labels. Won appeals come only from the training years (2020 and earlier) and never include the case being drafted.

## Cluster

| Workload | Kind | Reachable from |
|---|---|---|
| postgres | StatefulSet + PVC | api, ingest job, eval job |
| model-server | Deployment + PVC (GGUF checked by SHA256) | api, eval job |
| api | Deployment + HPA (1 to 3 on CPU) | ui, ingress, Prometheus |
| ui | Deployment | ingress |
| phoenix | Deployment | api, ingress |
| mlflow | Deployment + PVC | ingress |
| prometheus, grafana | Deployments (off in the 7B profile) | grafana; ingress |
| ingest | CronJob, suspended | |

Every namespace pod is denied incoming traffic unless a NetworkPolicy above allows it; these paths were checked from temporary pods in the cluster. Secrets come only from a local `.env` through `scripts/create_secrets.sh`.

Deviations from the original design, and why:

* Traefik instead of ingress-nginx, which was archived in March 2026.
* A single Prometheus and Grafana instead of kube-prometheus-stack, which does not fit beside the model on a 16 GB laptop. Grafana is 11.6 because 13.x never became ready under the CPU limit.
* No `values-gpu.yaml` with vLLM yet: the development laptop has a 4 GB GPU, so it could not be tested.
