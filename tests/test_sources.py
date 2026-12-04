import pytest

from contract_checker.ingest.sources import TENANCY_SOURCES, parse_section, sources_for


@pytest.mark.parametrize(
    "text,expected",
    [
        ("§ 556a", (556, "a")),
        ("307", (307, "")),
        ("§580a", (580, "a")),
        ("Art. 3", (3, "")),
        ("Anlage 1", None),
        ("", None),
    ],
)
def test_parse_section(text, expected):
    assert parse_section(text) == expected


def test_bgb_is_indexed_whole_and_search_focuses_on_tenancy_and_agb_sections():
    bgb = next(s for s in TENANCY_SOURCES if s.abbrev == "BGB")
    assert bgb.in_focus("§ 535")
    assert bgb.in_focus("556d")  # Mietpreisbremse, letter suffix inside range
    assert bgb.in_focus("580a")  # last tenancy section
    assert bgb.in_focus("307")  # AGB control
    assert not bgb.in_focus("433")  # Kaufrecht: indexed, but outside the search focus
    assert not bgb.in_focus("611a")  # employment, not in the tenancy focus
    assert not bgb.in_focus("Anlage")
    assert bgb.in_scope("433") and bgb.in_scope("1922")  # the whole statute is indexed


def test_full_statutes_keep_everything():
    betrkv = next(s for s in TENANCY_SOURCES if s.abbrev == "BetrKV")
    assert betrkv.in_scope("§ 2")
    assert betrkv.in_scope("Anlage")  # include=None keeps even non-§ units


def test_unknown_contract_type():
    with pytest.raises(ValueError):
        sources_for("marriage")
