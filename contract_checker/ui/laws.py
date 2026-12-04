"""Sidebar list of the laws the app can check a contract against.

Read from the corpus manifests on disk, so it shows what is really installed and needs
neither the embedding model nor the index.
"""

from __future__ import annotations

import json

import streamlit as st

from ..config import Settings, settings
from ..ingest.corpus import load_manifest
from ..ingest.sources import sources_for

TYPE_LABELS = {"tenancy": "Tenancy contracts", "employment": "Employment contracts"}
COURTS = {"tenancy": "Federal Court of Justice", "employment": "Federal Labour Court"}


def available_laws(cfg: Settings = settings, types: tuple[str, ...] = tuple(TYPE_LABELS)) -> dict:
    """Per contract type: the installed statutes and the number of court decisions."""
    out = {}
    for contract_type in types:
        manifest = load_manifest(cfg.laws_processed_dir, contract_type)
        if not manifest or manifest.get("contract_type", contract_type) != contract_type:
            continue  # not downloaded yet (the old single manifest belongs to tenancy)
        titles = {s.abbrev: (s.title, s.slug) for s in sources_for(contract_type)}
        statutes = [
            {
                "abbrev": law["abbrev"],
                "title": titles.get(law["abbrev"], (law["title"], law["slug"]))[0],
                "sections": law["provisions"],
                "url": f"https://www.gesetze-im-internet.de/{law['slug']}/",
            }
            for law in manifest["laws"]
        ]
        decisions = cfg.caselaw_processed_dir / f"manifest_{contract_type}.json"
        kept = json.loads(decisions.read_text())["kept"] if decisions.exists() else 0
        out[contract_type] = {"statutes": statutes, "decisions": kept}
    return out


def law_list() -> None:
    """The list, drawn into the sidebar."""
    laws = available_laws()
    st.subheader("Laws the app checks against")
    if not laws:
        st.caption("No statutes are installed yet.")
        return
    for contract_type, entry in laws.items():
        total = sum(s["sections"] for s in entry["statutes"])
        with st.expander(f"{TYPE_LABELS[contract_type]} · {len(entry['statutes'])} statutes"):
            for s in entry["statutes"]:
                st.markdown(
                    f"**[{s['abbrev']}]({s['url']})** · {s['title']}  \n"
                    f"<small>{s['sections']:,} sections</small>",
                    unsafe_allow_html=True,
                )
            if entry["decisions"]:
                st.markdown(
                    f"**Court decisions** · {COURTS[contract_type]}  \n"
                    f"<small>{entry['decisions']:,} headnotes, 2010 onward</small>",
                    unsafe_allow_html=True,
                )
            st.caption(f"{total:,} sections in total. Nothing outside this list is used.")
