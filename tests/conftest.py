from pathlib import Path

import pytest

from contract_checker.config import Settings
from contract_checker.ingest import sources as sources_mod
from contract_checker.ingest.corpus import build_corpus
from contract_checker.ingest.sources import LawSource

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def corpus_env(tmp_path, monkeypatch):
    """Processed mini corpus (fixture XML) + settings in tmp dirs, hashing embedder, no network."""
    bgb = LawSource("bgb", "BGB", "Bürgerliches Gesetzbuch", ("mini",), include=None)
    monkeypatch.setitem(sources_mod.SOURCES_BY_CONTRACT_TYPE, "mini", (bgb,))
    monkeypatch.setitem(sources_mod.EXPECTED_PROVISIONS, "mini", ())
    cfg = Settings(data_dir=tmp_path / "data", embedding_model="hashing", top_k=3, _env_file=None)
    cfg.ensure_dirs()
    report = build_corpus(
        "mini",
        cfg.laws_raw_dir,
        cfg.laws_processed_dir,
        fetcher=lambda s: (FIXTURES / "mini_bgb.xml").read_bytes(),
    )
    assert report.ok
    return cfg
