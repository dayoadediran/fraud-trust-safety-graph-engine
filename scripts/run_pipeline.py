"""End-to-end reproducible runner for the Fraud, Collusion Graph & Trust/Safety Engine.

Executes two clearly separated tracks:
- Track A (Real ~51M-Row CMS Medicare Part D 2021-2022 + HHS OIG LEIE Federal Fraud Exclusions):
  Out-of-core DuckDB SQL warehouse, 51M-edge bipartite drug/geo historical risk propagation,
  Out-of-Time unseen-NPI evaluation (2021 -> 2022 -> 2023-2026 exclusions), Elkan-Noto PU
  calibration, and SIU review-capacity dollar ROI curves.
- Track B (Synthetic Adversarial Payments / Trust & Safety Collusion Ring + LinUCB Bandit):
  Heterogeneous Account-Device-IP-Payout graph vs tabular GBDT under a fixed 1% false-positive
  customer-insult cap, plus online LinUCB contextual bandits under mid-stream attack drift.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraud_engine.adversarial_ring_graph import run_adversarial_ring_benchmark
from fraud_engine.cms_fwa_pipeline import run_cms_fwa_empirical_suite
from fraud_engine.contextual_bandit import run_adaptive_friction_bandit_benchmark
from fraud_engine.first_party_fraud import run_first_party_fraud_benchmark
from fraud_engine.reporting import (
    plot_adversarial_ring_comparison,
    plot_cms_scale_and_statutes,
    plot_cms_siu_capture_curves,
    plot_contextual_bandit_friction,
    plot_first_party_fraud_strategy,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Fraud, Collusion Graph & Bandit pipeline.")
    parser.add_argument("--n-accounts", type=int, default=18000)
    parser.add_argument("--skip-cms", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()

    out_dir = ROOT / "outputs"
    tables_dir = out_dir / "tables"
    charts_dir = out_dir / "charts"
    tables_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    summary: dict = {}

    # Track B: Adversarial Payments / Trust & Safety Collusion Ring + Adaptive Bandit
    print("\n[1/2] Running Track B: Adversarial Collusion Ring Graph + Contextual Bandit Friction...")
    ring_res = run_adversarial_ring_benchmark(n_accounts=args.n_accounts, seed=42)
    bandit_res = run_adaptive_friction_bandit_benchmark(ring_res.test_df_scored, seed=42)

    ring_res.comparison_table.to_csv(tables_dir / "ring_graph_vs_tabular.csv", index=False)
    bandit_res.policy_summary.to_csv(tables_dir / "contextual_bandit_policies.csv", index=False)

    print("  -> Heterogeneous Graph vs Tabular-Only at 1.0% False-Positive Cap:")
    print(ring_res.comparison_table.to_string(index=False))
    print("\n  -> Adaptive Contextual Bandit (LinUCB) vs Static Thresholds Under Attack Drift:")
    print(bandit_res.policy_summary.to_string(index=False))

    summary["adversarial_ring_and_bandit_track"] = {
        "n_accounts_simulated": args.n_accounts,
        "graph_vs_tabular": ring_res.comparison_table.to_dict(orient="records"),
        "bandit_policies": bandit_res.policy_summary.to_dict(orient="records"),
    }

    # Track C: Simulated First-Party Fraud, Bust-Out & Friendly-Fraud Bank Strategy
    print("\n[2/3] Running Track C: First-Party Fraud, Credit Bust-Out & Friendly-Fraud Strategy...")
    fp_res = run_first_party_fraud_benchmark(n_accounts=24000, seed=42)
    fp_res.model_summary.to_csv(tables_dir / "first_party_model_comparison.csv", index=False)
    fp_res.typology_recall.to_csv(tables_dir / "first_party_typology_recall.csv", index=False)
    fp_res.treatment_matrix_summary.to_csv(tables_dir / "first_party_treatment_matrix.csv", index=False)
    print("  -> Legacy ATO-Only vs Unified First-Party + Third-Party Strategy (1.0% FP Cap):")
    print(fp_res.model_summary.to_string(index=False))
    print("\n  -> Recall Breakdown by Fraud Typology:")
    print(fp_res.typology_recall.to_string(index=False))
    print("\n  -> Targeted Bank Treatment Matrix:")
    print(fp_res.treatment_matrix_summary.to_string(index=False))

    summary["first_party_fraud_track"] = {
        "n_accounts_simulated": 24000,
        "model_summary": fp_res.model_summary.to_dict(orient="records"),
        "typology_recall": fp_res.typology_recall.to_dict(orient="records"),
        "treatment_matrix": fp_res.treatment_matrix_summary.to_dict(orient="records"),
    }

    # Track A: Real ~51M-Row CMS Medicare Part D + HHS OIG LEIE Federal Exclusions
    proc_dir = ROOT / "data" / "processed"
    sql_dir = ROOT / "sql"
    has_cms = (not args.skip_cms) and any(proc_dir.glob("cms_partd_*.parquet")) and (proc_dir / "oig_leie.parquet").exists()
    cms_res = None
    if has_cms:
        print("\n[2/2] Running Track A: Real ~51M-Row CMS Medicare Part D + HHS OIG LEIE FWA Engine...")
        cms_res = run_cms_fwa_empirical_suite(processed_dir=proc_dir, sql_dir=sql_dir, seed=42)
        cms_res["scale_lag_df"].to_csv(tables_dir / "cms_01_scale_and_fraud_lag.csv", index=False)
        cms_res["statutes_df"].to_csv(tables_dir / "cms_02_exclusion_statutes.csv", index=False)
        cms_res["siu_curves"].to_csv(tables_dir / "cms_siu_capacity_curves.csv", index=False)
        cms_res["top_risk_specialties"].to_csv(tables_dir / "cms_top_risk_specialties.csv", index=False)

        print(f"  -> Queried {cms_res['total_cms_rows']:,} REAL CMS Medicare Part D rows + {cms_res['total_leie_npis']:,} OIG LEIE NPIs!")
        print("\n  -> Real CMS Scale & Fraud Detection Lag:")
        print(cms_res["scale_lag_df"].to_string(index=False))
        print("\n  -> Real OOT Ranking (Unseen NPIs, 2022 -> 2023-26 Exclusions):")
        print("     Tabular Only:", cms_res["tabular_ranking"])
        print("     Graph + Peer:", cms_res["graph_ranking"])
        print("     Elkan-Noto PU:", cms_res["pu_summary"])
        print("\n  -> SIU Review Capacity ROI Curves:")
        print(cms_res["siu_curves"].to_string(index=False))

        summary["cms_real_track"] = {
            "total_cms_rows_queried": cms_res["total_cms_rows"],
            "total_leie_npis": cms_res["total_leie_npis"],
            "train_providers_2021": cms_res["train_providers_2021"],
            "train_positives_2021": cms_res["train_positives_2021"],
            "oot_test_providers_2022_unseen_npi": cms_res["oot_test_providers_2022_unseen_npi"],
            "oot_test_positives_2023_2026": cms_res["oot_test_positives_2023_2026"],
            "scale_and_lag": cms_res["scale_lag_df"].to_dict(orient="records"),
            "statutes": cms_res["statutes_df"].to_dict(orient="records"),
            "tabular_ranking": cms_res["tabular_ranking"],
            "graph_ranking": cms_res["graph_ranking"],
            "pu_calibration": cms_res["pu_summary"],
            "siu_curves": cms_res["siu_curves"].to_dict(orient="records"),
        }
    else:
        print("\n[2/2] CMS Parquet files not present (or --skip-cms set); skipped Track A.")

    if not args.skip_plots:
        plot_adversarial_ring_comparison(
            ring_res.comparison_table,
            charts_dir / "03_adversarial_ring_graph_vs_tabular.png",
        )
        plot_contextual_bandit_friction(
            bandit_res.policy_summary,
            bandit_res.cumulative_value_curves,
            charts_dir / "04_contextual_bandit_adaptive_friction.png",
        )
        plot_first_party_fraud_strategy(
            fp_res.typology_recall,
            fp_res.treatment_matrix_summary,
            charts_dir / "05_first_party_bustout_and_friendly_fraud.png",
        )
        if cms_res is not None:
            plot_cms_scale_and_statutes(
                cms_res["scale_lag_df"],
                cms_res["statutes_df"],
                charts_dir / "01_cms_51m_scale_and_detection_lag.png",
            )
            plot_cms_siu_capture_curves(
                cms_res["siu_curves"],
                charts_dir / "02_cms_graph_siu_capture_and_pu.png",
            )

    (out_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[complete] Saved all outputs to {out_dir}")


if __name__ == "__main__":
    main()
