# Licenses

Checked before first use. "Pending" means the source is not used, or nothing derived from it is published, until the question is settled.

## Data

| Source | License | Status |
|---|---|---|
| California DMHC, IMR Determinations Trend | CC BY, as listed in the [data.gov catalog record](https://catalog.data.gov/harvest_record/3925f78f-680d-4f6a-b2e6-8b085b5639a8/raw) for this exact file | Attribution: "Source: California Department of Managed Health Care, Independent Medical Review (IMR) Determinations, Trend." Synthetic demo letters and UI images that quote IMR text are published with this attribution. Training letters, per case evaluation rows and trained weights are kept private |
| HICRIC corpus and appeals benchmark (`Persius/hicric`, `Persius/imr-appeals`) | CC BY SA 4.0 | Attribution and share alike apply to anything derived from it |
| CMS Medicare Coverage Database | Download page requires accepting AMA (CPT) and ADA (CDT) agreements | **Not used.** The project owner chose not to accept these agreements; nothing from CMS is downloaded |
| PubMed abstracts | NCBI terms; some abstracts are under publisher copyright | Local retrieval only, never redistributed |
| openFDA drug labels | CC0 1.0, with exceptions noted by openFDA | Local retrieval |

## Models

| Model | License | Use |
|---|---|---|
| Qwen2.5 7B and 1.5B Instruct | Apache 2.0 | Writer, fine tuned |
| ModernBERT base | Apache 2.0 | Classifier, fine tuned |
| BGE small en v1.5 | MIT | Embeddings |
| gpt-oss-20b | Apache 2.0 (open weights) | Teacher. The license does not restrict training on outputs |
| Mistral Small 3.2 24B Instruct | Apache 2.0 | Filter judge (planned, not used) |
| RoBERTa large | MIT | BERTScore in evaluation, used as released |
| Phi-4 | MIT | Final evaluation judge (planned) |

## Software run in the cluster

All are used unmodified, each as its own service.

| Software | License | Note |
|---|---|---|
| PostgreSQL, pgvector | PostgreSQL License | |
| llama.cpp server | MIT | |
| Traefik | MIT | Ingress |
| Arize Phoenix 23.0.0 | Elastic License 2.0 | Free to self host; the license forbids offering it to others as a managed service, which this project does not do |
| MLflow | Apache 2.0 | |
| Prometheus | Apache 2.0 | |
| Grafana 11.6 | AGPL 3.0 | Unmodified and not distributed by this project, so no source offer is required |
| Streamlit, FastAPI, LangGraph, fastembed | Apache 2.0 / MIT | Python dependencies, see `uv.lock` |
