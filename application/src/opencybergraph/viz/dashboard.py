"""Optional Streamlit dashboard (Phase 4 alternative).

Why this exists: the primary dashboard is the dark, custom-built UI served by
the FastAPI app (open http://127.0.0.1:8000/). This Streamlit view is a lighter
alternative for users who prefer it; it reuses the exact same ``AppState`` so
the numbers are identical. Run with:

    streamlit run src/opencybergraph/viz/dashboard.py
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

try:
    import streamlit as st
except Exception as exc:  # pragma: no cover - optional dependency
    raise SystemExit(
        "Streamlit is not installed. Use the FastAPI dashboard instead:\n"
        "  uvicorn opencybergraph.api.main:app --reload\n"
        f"(import error: {exc})"
    )

from opencybergraph.api.state import get_state  # noqa: E402
from opencybergraph.graph import queries as Q  # noqa: E402

st.set_page_config(page_title="Service Risk Analytics", layout="wide")
# Honor the single hacker-green-on-black design lock here too.
st.markdown(
    """
    <style>
      .stApp { background: #0a0b0d; color: #f4f4f5; }
      [data-testid="stMetricValue"] { color: #22e26b; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Service Risk Analytics - risk console")
st.caption("All data is synthetic. Primary dashboard is the FastAPI app at /.")

state = get_state()
summary = state.summary()

cols = st.columns(5)
cols[0].metric("Services", summary["services"])
cols[1].metric("Teams", summary["teams"])
cols[2].metric("Releases", summary["releases"])
cols[3].metric("Incidents", summary["incidents"])
cols[4].metric("High-risk services", summary["high_risk_services"])
st.caption(f"Model: {summary['primary_model']} (AUC {summary['model_auc']})")

st.subheader("Services by risk")
services = pd.DataFrame(state.list_services())
st.dataframe(services, use_container_width=True, hide_index=True)

st.subheader("Graph query")
query = st.selectbox("Query", list(Q.NAMED_QUERIES.keys()))
res = state.run_query(query)
if res:
    st.dataframe(
        pd.DataFrame(res["rows"]), use_container_width=True, hide_index=True
    )
