from appealai.ingest import corpus


def test_no_source_arguments_means_every_source(monkeypatch):
    ran = []
    monkeypatch.setattr(corpus, "run_source", lambda name, *a: ran.append(name))
    monkeypatch.setattr("sys.argv", ["corpus"])
    corpus.main()
    assert ran == list(corpus.SOURCES)
