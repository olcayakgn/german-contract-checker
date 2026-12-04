import json
from pathlib import Path

import pytest

from contract_checker.ingest import sources as sources_mod
from contract_checker.ingest.corpus import build_corpus, load_corpus, load_manifest
from contract_checker.ingest.download import DownloadError, fetch_law_xml
from contract_checker.ingest.sources import LawSource

FIXTURE = Path(__file__).parent / "fixtures" / "mini_bgb.xml"


@pytest.fixture
def mini_registry(monkeypatch):
    """A one-statute contract type that resolves to the fixture, no network."""
    bgb = LawSource("bgb", "BGB", "Bürgerliches Gesetzbuch", ("mini",), include=((535, 580),))
    monkeypatch.setitem(sources_mod.SOURCES_BY_CONTRACT_TYPE, "mini", (bgb,))
    monkeypatch.setitem(sources_mod.EXPECTED_PROVISIONS, "mini", ("BGB-551", "BGB-556a"))
    return bgb


def test_build_writes_jsonl_and_manifest(tmp_path, mini_registry):
    report = build_corpus(
        "mini", tmp_path / "raw", tmp_path / "out", fetcher=lambda s: FIXTURE.read_bytes()
    )
    assert report.ok, report.render()
    assert report.total == 2

    out = tmp_path / "out" / "bgb.jsonl"
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["BGB-551", "BGB-556a"]

    manifest = load_manifest(tmp_path / "out", "mini")
    assert manifest["total"] == 2 and manifest["sanity_ok"] is True
    assert manifest["laws"][0]["version_note"].startswith("Zuletzt geändert")

    loaded = load_corpus(tmp_path / "out", "mini")
    assert [p.id for p in loaded] == ["BGB-551", "BGB-556a"]
    assert loaded[0].paragraphs[0].num == "1"


def test_missing_expected_provision_fails_sanity(tmp_path, mini_registry, monkeypatch):
    monkeypatch.setitem(sources_mod.EXPECTED_PROVISIONS, "mini", ("BGB-551", "BGB-999"))
    report = build_corpus(
        "mini", tmp_path / "raw", tmp_path / "out", fetcher=lambda s: FIXTURE.read_bytes()
    )
    assert not report.ok
    assert report.missing_expected == ["BGB-999"]
    assert "sanity check FAILED" in report.render()


def test_fetch_error_is_reported_not_raised(tmp_path, mini_registry):
    def boom(_src):
        raise DownloadError("offline")

    report = build_corpus("mini", tmp_path / "raw", tmp_path / "out", fetcher=boom)
    assert report.errors == ["BGB: offline"]
    assert not report.ok


def test_skip_download_without_cache_is_explicit(tmp_path, mini_registry):
    with pytest.raises(DownloadError, match="downloads are disabled"):
        fetch_law_xml(mini_registry, tmp_path / "raw", skip_download=True)


def test_sidebar_law_list_shows_what_is_installed(corpus_env):
    from contract_checker.ui.laws import available_laws

    laws = available_laws(corpus_env, types=("mini", "employment"))
    assert list(laws) == ["mini"]  # employment statutes are not installed in this folder
    (bgb,) = laws["mini"]["statutes"]
    assert bgb["abbrev"] == "BGB" and bgb["title"] == "Bürgerliches Gesetzbuch"
    assert bgb["sections"] > 0 and bgb["url"].endswith("/bgb/")
    assert laws["mini"]["decisions"] == 0
