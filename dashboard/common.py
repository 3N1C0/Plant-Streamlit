"""Shared helpers: theme, data snapshot, cached model loading."""
import json
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
GREEN_DARK = "#1b5e20"
GREEN = "#2e7d32"
GREEN_MID = "#66bb6a"
GREEN_LIGHT = "#c8e6c9"
GREEN_BG = "#f1f8e9"
RED = "#c62828"

CSS = f"""
<style>
    .stApp {{ background: linear-gradient(180deg, {GREEN_BG} 0%, #ffffff 35%); }}
    h1, h2, h3 {{ color: {GREEN_DARK}; }}
    section[data-testid="stSidebar"] {{ background-color: {GREEN_DARK}; }}
    section[data-testid="stSidebar"] * {{ color: #ffffff !important; }}
    .hero {{
        background: linear-gradient(120deg, {GREEN_DARK}, {GREEN_MID});
        padding: 1.6rem 1.8rem; border-radius: 16px; color: white; margin-bottom: 1rem;
    }}
    .hero h1 {{ color: white; margin: 0; font-size: 2.1rem; }}
    .hero p {{ color: #e8f5e9; margin: .4rem 0 0 0; font-size: 1.02rem; }}
    .card {{
        background: white; border-left: 6px solid {GREEN}; border-radius: 12px;
        padding: 1rem 1.2rem; box-shadow: 0 2px 8px rgba(27,94,32,.08); margin-bottom: 1rem;
    }}
    .card.wrong {{ border-left-color: {RED}; }}
    .pred-label {{ font-size: .8rem; text-transform: uppercase; color: #558b2f; letter-spacing: .05em; }}
    .pred-name {{ font-size: 1.05rem; font-weight: 600; color: #212121; margin: .2rem 0; }}
    .pill {{
        display: inline-block; padding: .2rem .7rem; border-radius: 999px;
        background: {GREEN_LIGHT}; color: {GREEN_DARK}; font-weight: 600; font-size: .85rem;
    }}
    .pill.bad {{ background: #ffcdd2; color: #b71c1c; }}
    div[data-testid="stMetricValue"] {{ color: {GREEN_DARK}; }}
</style>
"""


def inject_theme():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, subtitle):
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


RESULTS_PATH = HERE / "data" / "notebook_results.json"


@st.cache_data
def load_results():
    with open(RESULTS_PATH) as f:
        return json.load(f)


def require_results():
    """Return the notebook results, or explain what is missing on the page and stop it.

    The file holds the numbers the notebook saved (charts, test scores, class names). It must be
    committed to dashboard/data/, because the deployed app cannot see anything that is not in git.
    """
    if not RESULTS_PATH.exists():
        st.error(
            "The dashboard is missing `dashboard/data/notebook_results.json`. It holds the numbers "
            "saved by the notebook (charts, test scores, class names). Add that file to the repository "
            "and reload the page."
        )
        st.stop()
    return load_results()


def pretty_name(raw):
    """'Tomato___Early_blight' -> 'Tomato: Early blight'."""
    plant, _, disease = raw.partition("___")
    plant = plant.replace("_", " ").strip(" ,")
    disease = disease.replace("_", " ").strip()
    return f"{plant}: {disease}" if disease else plant


@st.cache_resource(show_spinner="Loading the three trained models...")
def get_models():
    from model_defs import load_models

    return load_models()
