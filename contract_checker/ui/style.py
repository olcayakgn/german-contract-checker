"""Look of the app beyond what the theme in `.streamlit/config.toml` can set.

The theme gives colours, radii and heading sizes. This module adds the page header, the
footer and a small stylesheet: a calmer reading width, cards for results and figures, and
no Streamlit chrome (menu, "Deploy", footer). Colours here are neutral overlays or the
theme's own variables, so the page reads in the light and the dark theme.
"""

from __future__ import annotations

import streamlit as st

CSS = """
<style>
/* reading width and breathing room */
.block-container { max-width: 1180px; padding-top: 2.4rem; padding-bottom: 3rem; }
/* Streamlit chrome */
/* not stToolbar itself: it holds the button that reopens a collapsed sidebar */
#MainMenu, footer, [data-testid="stToolbarActions"], [data-testid="stMainMenu"],
[data-testid="stAppDeployButton"], [data-testid="stDecoration"] { display: none; }
header[data-testid="stHeader"] { background: transparent; }

/* page header */
.cc-brand { display: flex; align-items: flex-start; gap: .7rem; font-weight: 650;
  font-size: 1.5rem; line-height: 1.25; margin-bottom: 1.3rem; }
.cc-brand .cc-tag { font-weight: 500; opacity: .8; }
.cc-mark { flex: none; width: 2.1rem; height: 2.1rem; border-radius: .5rem; display: grid;
  place-items: center; background: var(--st-primary-color, #1f5f4a); color: #fff;
  font-weight: 700; font-size: 1.2rem; }
.cc-footer { margin-top: 3rem; padding-top: 1rem; border-top: 1px solid rgba(128,128,128,.25);
  font-size: .85rem; opacity: .75; max-width: 46rem; }

/* results and figures as cards */
[data-testid="stExpander"] details { border-radius: .7rem; border: 1px solid rgba(128,128,128,.25);
  box-shadow: 0 1px 2px rgba(0,0,0,.04); }
[data-testid="stExpander"] summary { font-weight: 600; padding-top: .7rem; padding-bottom: .7rem; }
[data-testid="stMetric"] { border: 1px solid rgba(128,128,128,.25); border-radius: .7rem;
  padding: .8rem 1rem; background: rgba(128,128,128,.05); }
[data-testid="stForm"] { border-radius: .7rem; }

/* controls */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
  font-weight: 600; padding: .45rem 1.1rem; }
[data-testid="stFileUploaderDropzone"] { border-radius: .7rem; border-style: dashed; }
[data-testid="stSidebar"] h1 { font-size: 1.25rem; letter-spacing: .01em; }
:focus-visible { outline: 2px solid var(--st-primary-color, #1f5f4a); outline-offset: 2px; }
</style>
"""

HEADER = """
<div class="cc-brand"><span class="cc-mark">§</span><span>ContractCheck:
<span class="cc-tag">Intelligent Way to Check Your German Tenancy and Employment
Contracts!</span></span></div>
"""

FOOTER = """
<p class="cc-footer">Your personal data stays on this computer: only redacted text is sent
to the model. Every finding quotes its source word for word, so you can check it yourself.
This tool does not give legal advice.</p>
"""


def inject_style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header() -> None:
    st.markdown(HEADER, unsafe_allow_html=True)


def page_footer() -> None:
    st.markdown(FOOTER, unsafe_allow_html=True)
