"""PlantAI dashboard. Run from the repo root with:

    streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import inject_theme  # noqa: E402

st.set_page_config(page_title="PlantAI", page_icon="🌿", layout="wide")
inject_theme()

pages = [
    st.Page(str(HERE / "views" / "upload.py"), title="Upload & Predict", icon="📷", default=True),
    st.Page(str(HERE / "views" / "cnn.py"), title="CNN Models", icon="🧠"),
    st.Page(str(HERE / "views" / "mlp.py"), title="MLP Model", icon="🔢"),
    st.Page(str(HERE / "views" / "overview.py"), title="Project Overview", icon="🌱"),
]

with st.sidebar:
    st.markdown("### 🌿 PlantAI")
    st.caption("Plant disease classification with PlantVillage images")

st.navigation(pages).run()
