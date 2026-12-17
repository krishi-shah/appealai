import pytest

from appealai.config import Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(f"APPEALAI_{name.upper()}", raising=False)


def test_defaults_load_without_env_file():
    s = Settings()
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"
    assert s.rrf_k == 60
    assert s.max_input_chars == 12000
    assert s.reranker_enabled is False


def test_environment_overrides_default(monkeypatch):
    monkeypatch.setenv("APPEALAI_RRF_K", "10")
    assert Settings().rrf_k == 10


def test_unrelated_keys_in_env_file_are_ignored(tmp_path):
    (tmp_path / ".env").write_text("POSTGRES_PASSWORD=x\nAPPEALAI_RRF_K=7\n")
    assert Settings().rrf_k == 7


def test_secrets_do_not_appear_in_repr(monkeypatch):
    monkeypatch.setenv("APPEALAI_TEACHER_API_KEY", "sekret-1")
    monkeypatch.setenv("APPEALAI_DATABASE_URL", "postgresql+psycopg://u:sekret-2@h/db")
    s = Settings()
    assert "sekret" not in repr(s)
    assert s.teacher_api_key.get_secret_value() == "sekret-1"
