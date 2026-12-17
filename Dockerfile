# API, ingest and eval jobs. CPU only; no PyTorch.
FROM ghcr.io/astral-sh/uv:0.9@sha256:538e0b39736e7feae937a65983e49d2ab75e1559d35041f9878b7b7e51de91e4 AS uv
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv PATH=/opt/venv/bin:$PATH \
    FASTEMBED_CACHE_PATH=/opt/fastembed PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --group ingest --group evals --no-install-project
COPY appealai ./appealai
COPY evals ./evals
RUN uv sync --locked --no-dev --group ingest --group evals \
 && python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"
RUN useradd --uid 10001 --no-create-home app && chown -R app /opt/fastembed
USER 10001
EXPOSE 8000
CMD ["uvicorn", "--factory", "appealai.api.main:make_app", "--host", "0.0.0.0", "--port", "8000"]
