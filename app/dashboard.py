"""Interactive Streamlit Fraud, Collusion Graph & Adaptive Friction Lab.

Run locally with:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
TABLES_DIR = OUT_DIR / "tables"
CHARTS_DIR = OUT_DIR / "charts"

st.set_page_config(
    page_title="Fraud, Collusion Graph & Trust/Safety Lab",
    page_icon="🛡️",
    layout="wide",
)

st.title("Fraud Risk, Collusion Graph & Adaptive Friction Engine")
st.caption(
    "Real ~51M-Row CMS Medicare Part D + HHS OIG LEIE Federal Exclusions | "
    "Heterogeneous Collusion Ring Graph | Positive-Unlabeled Learning | Online LinUCB Bandit"
)

summary_path = OUT_DIR / "summary_metrics.json"
if not summary_path.exists():
    st.error("Run `python scripts/run_pipeline.py` first to generate outputs.")
    st.stop()

summary = json.loads(summary_path.read_text(encoding="utf-8"))
cms = summary.get("cms_real_track")
sim = summary.get("adversarial_ring_and_bandit_track", {})

cols = st.columns(4)
if cms:
    cols[0].metric("Real CMS Part D Rows", f"{cms['total_cms_rows_queried']:,}")
    cols[1].metric("OOT Graph + Peer AUC", f"{cms['graph_ranking']['roc_auc']:.4f}", f"vs {cms['tabular_ranking']['roc_auc']:.4f} Tabular")
if sim.get("graph_vs_tabular"):
    gdf = pd.DataFrame(sim["graph_vs_tabular"]).set_index("model")
    cols[2].metric(
        "Stealth Ring Recall @ 1% FPR",
        f"{gdf.loc['Heterogeneous_Graph_GBDT', 'stealth_ring_recall_pct']:.1f}%",
        f"vs {gdf.loc['Tabular_Only_GBDT', 'stealth_ring_recall_pct']:.1f}% Tabular",
    )
if sim.get("bandit_policies"):
    bdf = pd.DataFrame(sim["bandit_policies"]).set_index("policy")
    b_val = bdf.loc["3_Online_LinUCB_Contextual_Bandit", "total_net_value_usd"]
    s_val = bdf.loc["1_Static_Single_Threshold_Block", "total_net_value_usd"]
    cols[3].metric("LinUCB Bandit Net Value", f"${b_val:,.0f}", f"${b_val - s_val:+,.0f} vs Single Rule")

t1, t2, t3 = st.tabs(["1. 51M-Row CMS Healthcare FWA", "2. Stealth Collusion Ring Graph", "3. Adaptive Friction Bandit"])
with t1:
    for img in ["01_cms_51m_scale_and_detection_lag.png", "02_cms_graph_siu_capture_and_pu.png"]:
        p = CHARTS_DIR / img
        if p.exists():
            st.image(str(p), use_container_width=True)
    if (TABLES_DIR / "cms_siu_capacity_curves.csv").exists():
        st.dataframe(pd.read_csv(TABLES_DIR / "cms_siu_capacity_curves.csv"), use_container_width=True)

with t2:
    p = CHARTS_DIR / "03_adversarial_ring_graph_vs_tabular.png"
    if p.exists():
        st.image(str(p), use_container_width=True)
    if (TABLES_DIR / "ring_graph_vs_tabular.csv").exists():
        st.dataframe(pd.read_csv(TABLES_DIR / "ring_graph_vs_tabular.csv"), use_container_width=True)

with t3:
    p = CHARTS_DIR / "04_contextual_bandit_adaptive_friction.png"
    if p.exists():
        st.image(str(p), use_container_width=True)
    if (TABLES_DIR / "contextual_bandit_policies.csv").exists():
        st.dataframe(pd.read_csv(TABLES_DIR / "contextual_bandit_policies.csv"), use_container_width=True)
