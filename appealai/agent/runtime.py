"""Real dependencies: Postgres retrieval and the model server."""

from functools import cached_property

import psycopg

from appealai.agent.graph import Deps
from appealai.agent.llm import OpenAICompatibleClient
from appealai.config import Settings
from appealai.retrieval.embed import Embedder
from appealai.retrieval.search import Hit, search_chunks, search_won_cases

# A won case this similar to the input is the same case filed twice; showing it would leak the answer.
NEAR_COPY_SIMILARITY = 0.97


class PgRetriever:
    def __init__(self, settings: Settings):
        self.settings = settings

    @cached_property
    def embedder(self) -> Embedder:
        return Embedder(self.settings.embedding_model)

    def search(self, query: str, *, source_types: list[str] | None = None, k: int = 8) -> list[Hit]:
        qvec = self.embedder.encode_queries([query])[0]
        with psycopg.connect(self.settings.database_url) as conn:
            return search_chunks(conn, query, qvec, k=k, source_types=source_types, rrf_k=self.settings.rrf_k)

    def won_cases(
        self, case_facts: str, *, k: int = 3, exclude_keys: frozenset[str] = frozenset()
    ) -> list[Hit]:
        qvec = self.embedder.encode_queries([case_facts])[0]
        copy_vec = self.embedder.encode_passages([case_facts])[0]
        with psycopg.connect(self.settings.database_url) as conn:
            return search_won_cases(
                conn,
                case_facts,
                qvec,
                exclude_keys=set(exclude_keys),
                max_similarity=NEAR_COPY_SIMILARITY,
                copy_vec=copy_vec,
                k=k,
                rrf_k=self.settings.rrf_k,
            )


def build_deps(settings: Settings) -> Deps:
    return Deps(
        llm=OpenAICompatibleClient(settings.llm_base_url, settings.llm_model),
        retriever=PgRetriever(settings),
    )
