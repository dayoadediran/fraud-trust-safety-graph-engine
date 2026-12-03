"""Track A: Real ~51M-Row CMS Medicare Part D (2021-2022) + HHS OIG LEIE Fraud Engine.

Executes out-of-core DuckDB SQL across ~51 million real prescribing records joined to
federal OIG fraud exclusions, then trains strictly Out-of-Time prospective fraud models:
- Train: 2021 active providers -> labeled by future OIG exclusions (2022-2026)
- Test (Out-of-Time): 2022 active providers -> labeled by future OIG exclusions (2023-2026)

Compares:
1. Tabular Billing Baseline (volume, cost, brand share, controlled share, HHI)
2. Peer-Outlier + 51M-Edge Bipartite Graph Model (specialty z-scores + strictly historical
   drug fraud-affinity propagation + city contagion + drug rarity IDF)
3. Elkan-Noto Positive-Unlabeled (PU) Probability Calibration & SIU Capacity Economics
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from fraud_engine.pu_learning import (
    evaluate_siu_capacity_curve,
    fit_elkan_noto_pu_calibration,
    ranking_summary,
)

CMS_TABULAR_COLS = [
    "distinct_drugs",
    "log_total_claims",
    "log_total_cost",
    "cost_per_claim",
    "fills_per_claim",
    "days_per_claim",
    "brand_claim_share",
    "brand_cost_share",
    "controlled_claim_share",
    "controlled_cost_share",
    "drug_hhi_concentration",
]

CMS_GRAPH_AND_PEER_COLS = [
    "spec_cost_per_claim_z",
    "spec_claims_z",
    "spec_controlled_z",
    "graph_drug_risk_prop_x1k",
    "graph_max_drug_risk_x1k",
    "graph_drug_rarity_idf",
    "graph_mean_drug_degree_log",
    "graph_city_contagion_x1k",
    "graph_city_density_log",
]


def run_cms_fwa_empirical_suite(
    processed_dir: Path,
    sql_dir: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run out-of-core DuckDB SQL warehouse + Out-of-Time prospective FWA modeling on ~51M rows."""
    cms_files = sorted(processed_dir.glob("cms_partd_*.parquet"))
    leie_file = processed_dir / "oig_leie.parquet"
    if not cms_files or not leie_file.exists():
        raise FileNotFoundError(f"Missing CMS or OIG LEIE parquet files in {processed_dir}")

    cms_glob = (processed_dir / "cms_partd_*.parquet").as_posix()

    con = duckdb.connect(":memory:")
    con.execute("PRAGMA threads=4;")
    con.execute("PRAGMA memory_limit='6GB';")
    con.execute(f"CREATE VIEW cms_all AS SELECT * FROM read_parquet('{cms_glob}');")
    con.execute(f"CREATE VIEW oig_leie AS SELECT * FROM read_parquet('{leie_file.as_posix()}');")

    total_cms_rows = int(con.execute("SELECT COUNT(*) FROM cms_all").fetchone()[0])
    total_leie_npis = int(con.execute("SELECT COUNT(DISTINCT npi) FROM oig_leie").fetchone()[0])

    scale_lag_df = con.execute((sql_dir / "cms_01_scale_and_fraud_lag.sql").read_text(encoding="utf-8")).df()
    statutes_df = con.execute((sql_dir / "cms_02_exclusion_statutes_and_spend.sql").read_text(encoding="utf-8")).df()
    providers_df = con.execute(
        (sql_dir / "cms_03_provider_graph_feature_warehouse.sql").read_text(encoding="utf-8")
    ).df()
    con.close()

    # Strictly Out-of-Time Split:
    # - 2021 providers -> 80% Train, 20% PU Calibration Validation (excluding NPIs that appear in 2022 test?
    #   Wait: providers persist across years! To prevent ANY provider-memorization leakage between 2021 and 2022,
    #   we split strictly by NPI hash: 60% of unique NPIs in 2021 train, 15% in 2021 PU-cal, and the remaining
    #   25% COMPLETELY UNSEEN NPIs evaluated in 2022 Out-of-Time against 2023-2026 future exclusions!)
    npi_bucket = pd.util.hash_pandas_object(providers_df["npi"], index=False) % 100
    train_2021 = providers_df[(providers_df["billing_year"] == 2021) & (npi_bucket < 60)].copy()
    cal_2021 = providers_df[(providers_df["billing_year"] == 2021) & (npi_bucket >= 60) & (npi_bucket < 75)].copy()
    oot_test_2022 = providers_df[(providers_df["billing_year"] == 2022) & (npi_bucket >= 75)].copy()

    # For extreme class imbalance (~0.04% future federal exclusions), compute balanced sample weights
    y_tr = train_2021["future_fraud_excluded"].to_numpy(dtype=int)
    pos_weight = min(80.0, float((y_tr == 0).sum() / max(int(y_tr.sum()), 1)) * 0.15)
    sample_w = np.where(y_tr == 1, pos_weight, 1.0)

    common_kwargs = dict(
        max_iter=180,
        max_depth=5,
        learning_rate=0.04,
        min_samples_leaf=80,
        l2_regularization=5.0,
        random_state=seed,
    )

    # 1. Tabular Billing Baseline
    tab_clf = HistGradientBoostingClassifier(**common_kwargs)
    tab_clf.fit(train_2021[CMS_TABULAR_COLS].to_numpy(dtype=float), y_tr, sample_weight=sample_w)
    p_tab_oot = tab_clf.predict_proba(oot_test_2022[CMS_TABULAR_COLS].to_numpy(dtype=float))[:, 1]

    # 2. Peer-Outlier + 51M-Edge Bipartite Graph Model
    full_cols = CMS_TABULAR_COLS + CMS_GRAPH_AND_PEER_COLS
    graph_clf = HistGradientBoostingClassifier(**common_kwargs)
    graph_clf.fit(train_2021[full_cols].to_numpy(dtype=float), y_tr, sample_weight=sample_w)
    p_graph_cal = graph_clf.predict_proba(cal_2021[full_cols].to_numpy(dtype=float))[:, 1]
    p_graph_oot = graph_clf.predict_proba(oot_test_2022[full_cols].to_numpy(dtype=float))[:, 1]

    # 3. Unweighted Probability Model for clean Elkan-Noto PU calibration (unweighted reflects observed P(s=1|x))
    pu_base_clf = HistGradientBoostingClassifier(**common_kwargs)
    pu_base_clf.fit(train_2021[full_cols].to_numpy(dtype=float), y_tr)
    p_pu_cal = pu_base_clf.predict_proba(cal_2021[full_cols].to_numpy(dtype=float))[:, 1]
    p_pu_oot = pu_base_clf.predict_proba(oot_test_2022[full_cols].to_numpy(dtype=float))[:, 1]
    pu_res = fit_elkan_noto_pu_calibration(
        val_probs=p_pu_cal,
        val_s=cal_2021["future_fraud_excluded"].to_numpy(dtype=int),
        test_probs=p_pu_oot,
        min_c=0.02,
    )

    y_oot = oot_test_2022["future_fraud_excluded"].to_numpy(dtype=int)
    spend_oot = oot_test_2022["total_drug_cost"].to_numpy(dtype=float)

    tab_rank = ranking_summary(y_oot, p_tab_oot)
    graph_rank = ranking_summary(y_oot, p_graph_oot)

    siu_tab = evaluate_siu_capacity_curve(
        y_oot, p_tab_oot, spend_oot, model_name="Tabular_Billing_Only"
    )
    siu_graph = evaluate_siu_capacity_curve(
        y_oot, p_graph_oot, spend_oot, model_name="Graph_And_Peer_Augmented"
    )
    # Dollar-weighted triage (ranking by P(fraud) * log1p(total_drug_cost) for SIU dollar ROI!)
    dollar_priority_score = p_graph_oot * np.sqrt(np.maximum(spend_oot, 1.0))
    siu_dollar = evaluate_siu_capacity_curve(
        y_oot, dollar_priority_score, spend_oot, model_name="Graph_Expected_Dollar_Triage"
    )
    siu_curves = pd.concat([siu_tab, siu_graph, siu_dollar], ignore_index=True)

    # Top high-risk specialties in OOT test set
    oot_scored = oot_test_2022[["specialty", "state", "total_drug_cost", "future_fraud_excluded"]].copy()
    oot_scored["score_graph"] = p_graph_oot
    spec_summary = (
        oot_scored.groupby("specialty", as_index=False)
        .agg(
            providers=("future_fraud_excluded", "count"),
            future_excluded=("future_fraud_excluded", "sum"),
            total_spend_mm=("total_drug_cost", lambda s: round(float(s.sum()) / 1e6, 2)),
            mean_risk_score=("score_graph", lambda s: round(float(s.mean()), 4)),
        )
        .query("providers >= 1500")
        .assign(excl_rate_bps=lambda d: (10000.0 * d["future_excluded"] / d["providers"]).round(2))
        .sort_values("excl_rate_bps", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )

    return {
        "total_cms_rows": total_cms_rows,
        "total_leie_npis": total_leie_npis,
        "train_providers_2021": int(len(train_2021)),
        "train_positives_2021": int(y_tr.sum()),
        "oot_test_providers_2022_unseen_npi": int(len(oot_test_2022)),
        "oot_test_positives_2023_2026": int(y_oot.sum()),
        "scale_lag_df": scale_lag_df,
        "statutes_df": statutes_df,
        "tabular_ranking": tab_rank,
        "graph_ranking": graph_rank,
        "pu_summary": {
            "c_hat_observability": pu_res.c_hat_observability,
            "observed_prevalence_pct": pu_res.observed_prevalence_pct,
            "implied_true_prevalence_pct": pu_res.implied_true_prevalence_pct,
        },
        "siu_curves": siu_curves,
        "top_risk_specialties": spec_summary,
    }
