from pathlib import Path

import pytest

from contract_checker.ingest.models import Paragraph, Provision
from contract_checker.rag.chunking import provision_chunks
from contract_checker.rag.embeddings import HashingEmbedder, make_embedder
from contract_checker.rag.retriever import IndexNotBuilt, Retriever
from contract_checker.rag.store import LawIndex, collection_name

FIXTURE = Path(__file__).parent / "fixtures" / "mini_bgb.xml"


def _prov(pid="BGB-551", paras=None, text=None, title="Mietsicherheiten"):
    paras = paras or [
        Paragraph(num="1", text="(1) Erster Absatz."),
        Paragraph(num="2", text="(2) Zweiter Absatz."),
    ]
    return Provision(
        id=pid,
        law=pid.split("-")[0],
        law_title="Bürgerliches Gesetzbuch",
        section=pid.split("-")[1],
        label=f"§ {pid.split('-')[1]}",
        title=title,
        text=text or "\n".join(p.text for p in paras),
        paragraphs=paras,
    )


# ----------------------------------------------------------------------------- chunking
def test_one_chunk_per_absatz_with_heading_prefix():
    chunks = provision_chunks(_prov())
    assert [c.id for c in chunks] == ["BGB-551#1", "BGB-551#2"]
    assert chunks[0].text.startswith("§ 551 BGB – Mietsicherheiten (Abs. 1)\n(1) Erster Absatz.")
    assert chunks[1].body == "(2) Zweiter Absatz."
    assert chunks[1].provision_id == "BGB-551"


def test_long_list_absatz_is_split_at_items_and_keeps_lead_in():
    items = "\n".join(f"{i}. Posten Nummer {i} " + "x" * 150 for i in range(1, 13))
    long_para = Paragraph(num="", text="Betriebskosten sind:\n" + items)
    chunks = provision_chunks(_prov(pid="BetrKV-2", paras=[long_para]), max_chars=600)
    assert len(chunks) > 1
    assert all(c.body.startswith("Betriebskosten sind:\n") for c in chunks)
    assert chunks[0].id == "BetrKV-2#1.1" and chunks[1].id == "BetrKV-2#1.2"
    assert "1. Posten" in chunks[0].body and "12. Posten" in chunks[-1].body


def test_short_absatz_not_split():
    chunks = provision_chunks(_prov(), max_chars=50)
    assert len(chunks) == 2


# ----------------------------------------------------------------------------- embedder
def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder(dim=64)
    a, b = e.encode_documents(["Kaution Miete", "Kaution Miete"])
    assert a == b
    assert abs(sum(x * x for x in a) - 1.0) < 1e-6
    assert make_embedder("hashing").name == "hashing-bow"


# ----------------------------------------------------------------------------- store + retriever
def test_search_before_build_raises(corpus_env):
    r = Retriever("mini", cfg=corpus_env)
    with pytest.raises(IndexNotBuilt):
        r.search("Kaution")


def test_build_search_get_and_laws(corpus_env):
    r = Retriever("mini", cfg=corpus_env)
    n = r.index.build(r.provisions)
    assert n >= 4 and r.index.count() == n
    assert r.index.embedder_name() == "hashing-bow"

    hits = r.search("Sicherheit höchstens das Dreifache der Miete", top_k=2)
    assert hits[0].provision.id == "BGB-551"
    assert hits[0].matched_paragraph == "1"
    assert "Dreifache" in hits[0].matched_text
    assert len({h.provision.id for h in hits}) == len(hits)  # aggregated per provision

    assert r.get("BGB", "§ 556a").id == "BGB-556a"
    assert r.get("bgb", "551").label == "§ 551"
    assert r.get("BGB", "999") is None
    assert r.get("KSchG", "1") is None

    laws = r.laws()
    assert laws[0]["abbrev"] == "BGB" and laws[0]["sections"] == "all"
    assert r.status()["chunks"] == n

    d = hits[0].as_dict(max_chars=40)
    assert d["id"] == "BGB-551" and d["text"].endswith("…")


def test_law_filter_and_rebuild(corpus_env):
    r = Retriever("mini", cfg=corpus_env)
    r.index.build(r.provisions)
    assert r.search("Widerrufsbelehrung", law="BGB")[0].provision.id == "BGB-Anlage-1"
    assert r.search("Widerrufsbelehrung", law="KSchG") == []
    before = r.index.count()
    assert r.index.build(r.provisions, rebuild=True) == before  # idempotent

    idx = LawIndex(
        corpus_env.chroma_dir,
        collection_name(corpus_env.chroma_collection, "mini"),
        HashingEmbedder(),
    )
    assert idx.exists() and idx.count() == before
    idx.drop()
    assert not idx.exists() and idx.count() == 0


# ----------------------------------------------------------------------------- lexical / hybrid
def test_tokenize_and_expand():
    from contract_checker.rag.lexical import expand_query, tokenize

    assert "mietsicherheit" in expand_query("Kaution von vier Monatsmieten").lower()
    assert expand_query("ohne Treffer") == "ohne Treffer"
    # vocabulary of the provisions a sublet typically turns on (§§ 549 Abs. 2, 572, 575)
    assert "bewohnten" in expand_query("Untermietvertrag über ein Zimmer")
    assert "bedingt" in expand_query(
        "Wird der Hauptmietvertrag aufgelöst, endet auch der Untermietvertrag"
    )
    assert "zeitmietvertrag" in expand_query("Mietdauer befristet")
    toks = tokenize("Der Mieter zahlt die Betriebskosten gemäß § 556 BGB.")
    assert "betriebskost" in toks and "556" in toks and "mieter" not in toks  # stopword


def test_hybrid_hit_reports_sources_and_lexical_only_match(corpus_env):
    r = Retriever("mini", cfg=corpus_env)
    r.index.build(r.provisions)
    hits = r.search("Kaution", top_k=3)  # 'Kaution' is not in § 551; expansion -> Sicherheit
    assert hits[0].provision.id == "BGB-551"
    assert "lexical" in hits[0].sources
    assert all(h.score > 0 for h in hits)
    assert hits == sorted(hits, key=lambda h: h.score, reverse=True)


def test_chunk_ids_stay_unique_when_a_statute_repeats_an_absatz_number():
    from contract_checker.ingest.models import Paragraph, Provision
    from contract_checker.rag.chunking import provision_chunks

    p = Provision(
        id="GewO-11b",
        law="GewO",
        law_title="Gewerbeordnung",
        section="11b",
        label="§ 11b",
        text="a\nb",
        paragraphs=[Paragraph(num="7", text="erster"), Paragraph(num="7", text="zweiter")],
    )
    ids = [c.id for c in provision_chunks(p)]
    assert len(set(ids)) == 2 and ids[0] == "GewO-11b#7"
