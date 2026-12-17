CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id           text PRIMARY KEY,
    source_type  text NOT NULL,
    doc_id       text NOT NULL,
    criterion_id text,
    section      text NOT NULL DEFAULT '',
    header       text NOT NULL,
    text         text NOT NULL,
    url          text NOT NULL DEFAULT '',
    embedding    vector(384) NOT NULL,
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', header || ' ' || text)) STORED,
    meta         jsonb NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_source_doc_idx ON chunks (source_type, doc_id);

-- Overturned cases from the training split only, searched by case facts.
CREATE TABLE IF NOT EXISTS won_cases (
    key                text PRIMARY KEY,
    report_year        int NOT NULL CHECK (report_year <= 2020),
    review_type        text NOT NULL,
    treatment_category text NOT NULL,
    case_facts         text NOT NULL,
    reasoning          text NOT NULL,
    embedding          vector(384) NOT NULL,
    tsv                tsvector GENERATED ALWAYS AS (to_tsvector('english', case_facts)) STORED
);
CREATE INDEX IF NOT EXISTS won_cases_embedding_idx ON won_cases USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS won_cases_tsv_idx ON won_cases USING gin (tsv);
