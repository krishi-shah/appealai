import os
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
INIT_SQL = ROOT / "deploy" / "helm" / "appealai" / "files" / "init.sql"


def _test_db_url() -> str | None:
    if url := os.environ.get("APPEALAI_TEST_DATABASE_URL"):
        return url
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("APPEALAI_TEST_DATABASE_URL="):
                return line.split("=", 1)[1].strip() or None
    return None


@pytest.fixture
def db():
    """A clean schema in the test database. Skips when no test database is configured."""
    url = _test_db_url()
    if not url:
        pytest.skip("set APPEALAI_TEST_DATABASE_URL to run database tests")
    import psycopg
    from pgvector.psycopg import register_vector

    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks, won_cases")
        conn.execute(INIT_SQL.read_text())
        register_vector(conn)
        yield conn
