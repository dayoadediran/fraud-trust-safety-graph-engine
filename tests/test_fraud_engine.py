"""Unit and mathematical invariant tests for Fraud, Collusion Graph & Adaptive Friction Engine."""

from __future__ import annotations

import numpy as np

from fraud_engine.adversarial_ring_graph import run_adversarial_ring_benchmark
from fraud_engine.contextual_bandit import run_adaptive_friction_bandit_benchmark
from fraud_engine.first_party_fraud import run_first_party_fraud_benchmark
from fraud_engine.pu_learning import evaluate_siu_capacity_curve, fit_elkan_noto_pu_calibration


def test_heterogeneous_graph_crushes_tabular_on_stealth_rings():
    res = run_adversarial_ring_benchmark(n_accounts=6000, seed=7)
    comp = res.comparison_table.set_index("model")
    tab_ring = float(comp.loc["Tabular_Only_GBDT", "stealth_ring_recall_pct"])
    grp_ring = float(comp.loc["Heterogeneous_Graph_GBDT", "stealth_ring_recall_pct"])
    tab_val = float(comp.loc["Tabular_Only_GBDT", "net_value_usd"])
    grp_val = float(comp.loc["Heterogeneous_Graph_GBDT", "net_value_usd"])

    assert grp_ring > tab_ring + 25.0, f"Expected graph to crush tabular on rings: {grp_ring} vs {tab_ring}"
    assert grp_val > tab_val


def test_elkan_noto_pu_calibration_and_siu_monotonicity():
    rng = np.random.default_rng(42)
    n = 4000
    y_true = rng.binomial(1, 0.05, size=n)
    # Only 40% of true fraudsters are labeled (s=1)
    s_obs = np.where((y_true == 1) & (rng.random(n) < 0.40), 1, 0)
    raw_scores = np.clip(0.01 + 0.38 * y_true + rng.normal(0, 0.05, size=n), 0.001, 0.99)
    exposure = rng.lognormal(8.0, 0.8, size=n)

    pu = fit_elkan_noto_pu_calibration(raw_scores[:2000], s_obs[:2000], raw_scores[2000:])
    assert 0.25 <= pu.c_hat_observability <= 0.55
    assert pu.implied_true_prevalence_pct > pu.observed_prevalence_pct

    curve = evaluate_siu_capacity_curve(y_true[2000:], raw_scores[2000:], exposure[2000:])
    recalls = curve["recall_pct"].to_numpy()
    assert np.all(np.diff(recalls) >= 0), "SIU recall must be non-decreasing with capacity"
    assert recalls[-1] > 80.0


def test_contextual_bandit_adapts_under_attack_drift():
    ring_res = run_adversarial_ring_benchmark(n_accounts=6000, seed=9)
    bandit_res = run_adaptive_friction_bandit_benchmark(ring_res.test_df_scored, seed=9)
    pol = bandit_res.policy_summary.set_index("policy")

    bandit_val = float(pol.loc["3_Online_LinUCB_Contextual_Bandit", "total_net_value_usd"])
    single_val = float(pol.loc["1_Static_Single_Threshold_Block", "total_net_value_usd"])
    assert bandit_val > single_val



def test_first_party_strategy_beats_legacy_ato_on_bustout_and_disputes():
    res = run_first_party_fraud_benchmark(n_accounts=8000, seed=11)
    comp = res.model_summary.set_index("model")
    ato_1p = float(comp.loc["Legacy_Third_Party_ATO_Model", "first_party_recall_at_1pct_fpr_pct"])
    uni_1p = float(comp.loc["Unified_First_And_Third_Party_Model", "first_party_recall_at_1pct_fpr_pct"])
    ato_net = float(comp.loc["Legacy_Third_Party_ATO_Model", "net_value_usd"])
    uni_net = float(comp.loc["Unified_First_And_Third_Party_Model", "net_value_usd"])

    assert uni_1p > ato_1p + 30.0, f"Expected unified strategy to beat ATO-only on first-party fraud: {uni_1p} vs {ato_1p}"
    assert uni_net > ato_net
    assert len(res.treatment_matrix_summary) == 3
