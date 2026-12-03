"""First-Party Fraud, Credit Bust-Out and Friendly-Fraud Strategy Simulator.

Simulated retail banking / credit card portfolio benchmark designed to show why
legacy third-party account-takeover (ATO) rules miss first-party fraud:
in first-party fraud, the genuine account holder (or an aged synthetic identity)
uses their own device, home IP, and passes MFA.

Covers four distinct typologies with realistic overlap against financially
stressed honest customers:
  1. Third-Party ATO (stolen credentials / new device / geo jump)
  2. Credit Bust-Out (utilization ramp + NSF/returned ACH payment cycling + cash-equivalent spike)
  3. Friendly Fraud / Chargeback Abuse (high dispute-to-spend on matched home devices)
  4. Sleeper Synthetic Maturation (thin-file dormancy followed by sudden limit jump & cash-out)

Also compares an indiscriminate "block all" policy against a targeted Bank Treatment
Matrix (ATO block vs credit-line freeze / ACH float hold vs automated dispute
representment with compelling device evidence).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score


THIRD_PARTY_FEATURES = [
    "new_device_ratio_30d",
    "geo_velocity_km_hr",
    "mfa_failure_count_7d",
    "card_not_present_share_30d",
    "txn_velocity_24h",
    "account_age_months",
]

FIRST_PARTY_FEATURES = [
    "utilization_30d",
    "utilization_jump_30d",
    "nsf_returned_payments_60d",
    "cash_equivalent_share_30d",
    "dispute_to_spend_ratio_90d",
    "matched_device_dispute_rate",
    "credit_limit_jump_post_dormancy",
    "authorized_user_cluster_size",
]

UNIFIED_FEATURES = THIRD_PARTY_FEATURES + FIRST_PARTY_FEATURES


@dataclass
class FirstPartyBenchmarkResult:
    model_summary: pd.DataFrame
    typology_recall: pd.DataFrame
    treatment_matrix_summary: pd.DataFrame
    scored_test_df: pd.DataFrame


def generate_first_party_card_dataset(
    n_accounts: int = 24000,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic simulated card/banking cohort with honest stressed overlap."""
    rng = np.random.default_rng(seed)

    # Typology shares: 92.2% clean honest, 5.0% honest financially stressed,
    # 1.0% third-party ATO, 0.8% credit bust-out, 0.7% friendly fraud, 0.3% sleeper synthetic
    typologies = rng.choice(
        [
            "honest_normal",
            "honest_stressed",
            "third_party_ato",
            "credit_bust_out",
            "friendly_fraud",
            "sleeper_synthetic",
        ],
        size=n_accounts,
        p=[0.922, 0.050, 0.010, 0.008, 0.007, 0.003],
    )

    is_fraud = np.isin(
        typologies,
        ["third_party_ato", "credit_bust_out", "friendly_fraud", "sleeper_synthetic"],
    ).astype(int)
    is_first_party = np.isin(
        typologies,
        ["credit_bust_out", "friendly_fraud", "sleeper_synthetic"],
    ).astype(int)

    # Base distributions for honest normal customers
    account_age = rng.gamma(shape=3.2, scale=12.0, size=n_accounts).clip(1.0, 120.0)
    credit_limit = rng.lognormal(mean=8.8, sigma=0.55, size=n_accounts).clip(1500.0, 45000.0)
    new_device = rng.beta(1.2, 16.0, size=n_accounts)
    geo_vel = rng.exponential(scale=18.0, size=n_accounts).clip(0.0, 400.0)
    mfa_fail = rng.poisson(lam=0.12, size=n_accounts)
    cnp_share = rng.beta(3.0, 4.0, size=n_accounts)
    txn_vel = rng.poisson(lam=2.4, size=n_accounts)

    util_30d = rng.beta(2.2, 5.5, size=n_accounts)
    util_jump = rng.normal(0.01, 0.08, size=n_accounts).clip(-0.4, 0.95)
    nsf_60d = rng.poisson(lam=0.05, size=n_accounts)
    cash_equiv = rng.beta(1.0, 22.0, size=n_accounts)
    dispute_ratio = rng.beta(0.6, 45.0, size=n_accounts)
    matched_dev_disp = rng.beta(1.2, 9.0, size=n_accounts)
    limit_jump_dorm = rng.binomial(1, 0.04, size=n_accounts).astype(float)
    au_cluster = rng.poisson(lam=0.20, size=n_accounts)

    # Honest financially stressed customers: realistic hard-negative overlap!
    # They spike utilization, bounce ACH payments, tap cash advances, and occasionally dispute charges.
    m = typologies == "honest_stressed"
    n_m = int(m.sum())
    util_30d[m] = rng.beta(5.8, 2.0, size=n_m)
    util_jump[m] = rng.normal(0.35, 0.20, size=n_m).clip(-0.1, 0.95)
    nsf_60d[m] = rng.poisson(lam=1.25, size=n_m)
    cash_equiv[m] = rng.beta(2.8, 6.2, size=n_m)
    dispute_ratio[m] = rng.beta(2.0, 10.5, size=n_m)
    matched_dev_disp[m] = rng.beta(3.6, 2.8, size=n_m)
    limit_jump_dorm[m] = rng.binomial(1, 0.28, size=n_m).astype(float)
    au_cluster[m] = rng.poisson(lam=0.85, size=n_m)

    # Honest heavy online shoppers who legitimately file occasional merchant disputes (hard negatives for friendly fraud)
    shoppers = (typologies == "honest_normal") & (rng.random(n_accounts) < 0.035)
    n_s = int(shoppers.sum())
    cnp_share[shoppers] = rng.beta(5.2, 2.2, size=n_s)
    dispute_ratio[shoppers] = rng.beta(2.2, 11.5, size=n_s)
    matched_dev_disp[shoppers] = rng.beta(4.0, 2.8, size=n_s)

    # Also add ~3.5% honest frequent travelers / heavy mobile switchers (hard negatives for ATO!)
    travelers = (typologies == "honest_normal") & (rng.random(n_accounts) < 0.035)
    n_t = int(travelers.sum())
    new_device[travelers] = rng.beta(3.8, 3.5, size=n_t)
    geo_vel[travelers] = rng.lognormal(mean=4.8, sigma=0.75, size=n_t).clip(30.0, 1800.0)
    mfa_fail[travelers] = rng.poisson(lam=1.1, size=n_t)
    txn_vel[travelers] = rng.poisson(lam=5.2, size=n_t)

    # 1. Third-party ATO: elevated device, geo, MFA, velocity (with stealthy overlap)
    m = typologies == "third_party_ato"
    n_m = int(m.sum())
    new_device[m] = rng.beta(4.4, 3.0, size=n_m)
    geo_vel[m] = rng.lognormal(mean=5.0, sigma=0.90, size=n_m).clip(20.0, 2500.0)
    mfa_fail[m] = rng.poisson(lam=1.5, size=n_m)
    cnp_share[m] = rng.beta(4.8, 2.6, size=n_m)
    txn_vel[m] = rng.poisson(lam=5.8, size=n_m)

    # 2. Credit Bust-Out: genuine device & MFA, higher utilization jump + NSF kiting + cash/crypto outflow
    # Overlaps meaningfully with honest_stressed borrowers so separation is nontrivial.
    m = typologies == "credit_bust_out"
    n_m = int(m.sum())
    account_age[m] = rng.uniform(5.0, 32.0, size=n_m)
    new_device[m] = rng.beta(1.3, 15.0, size=n_m)
    mfa_fail[m] = rng.poisson(lam=0.14, size=n_m)
    util_30d[m] = rng.beta(6.0, 2.2, size=n_m)
    util_jump[m] = rng.normal(0.38, 0.24, size=n_m).clip(-0.05, 0.98)
    nsf_60d[m] = rng.poisson(lam=1.6, size=n_m)
    cash_equiv[m] = rng.beta(3.2, 5.8, size=n_m)
    limit_jump_dorm[m] = rng.binomial(1, 0.36, size=n_m).astype(float)

    # 3. Friendly Fraud / Chargeback Abuse: genuine device, elevated disputes on familiar device
    m = typologies == "friendly_fraud"
    n_m = int(m.sum())
    new_device[m] = rng.beta(1.1, 17.0, size=n_m)
    mfa_fail[m] = rng.poisson(lam=0.10, size=n_m)
    cnp_share[m] = rng.beta(4.6, 2.7, size=n_m)
    dispute_ratio[m] = rng.beta(3.2, 8.5, size=n_m)
    matched_dev_disp[m] = rng.beta(5.2, 2.2, size=n_m)

    # 4. Sleeper Synthetic Maturation: aged 8-26 months, shared authorized-user cluster, sudden jump
    m = typologies == "sleeper_synthetic"
    n_m = int(m.sum())
    account_age[m] = rng.uniform(8.0, 26.0, size=n_m)
    new_device[m] = rng.beta(1.6, 12.0, size=n_m)
    util_30d[m] = rng.beta(5.4, 2.3, size=n_m)
    util_jump[m] = rng.normal(0.42, 0.24, size=n_m).clip(0.0, 0.98)
    nsf_60d[m] = rng.poisson(lam=1.1, size=n_m)
    cash_equiv[m] = rng.beta(2.8, 5.8, size=n_m)
    limit_jump_dorm[m] = rng.binomial(1, 0.48, size=n_m).astype(float)
    au_cluster[m] = rng.poisson(lam=1.6, size=n_m)

    # Realistic exposure dollars at risk per typology (for net economic triage)
    exposure = np.zeros(n_accounts, dtype=float)
    exposure[typologies == "honest_normal"] = credit_limit[typologies == "honest_normal"] * 0.25
    exposure[typologies == "honest_stressed"] = credit_limit[typologies == "honest_stressed"] * 0.65
    exposure[typologies == "third_party_ato"] = np.minimum(credit_limit[typologies == "third_party_ato"] * 0.40, rng.lognormal(7.5, 0.6, size=int((typologies == "third_party_ato").sum())))
    exposure[typologies == "credit_bust_out"] = credit_limit[typologies == "credit_bust_out"] * rng.uniform(0.75, 1.15, size=int((typologies == "credit_bust_out").sum()))
    exposure[typologies == "friendly_fraud"] = rng.lognormal(6.8, 0.55, size=int((typologies == "friendly_fraud").sum())).clip(250.0, 8000.0)
    exposure[typologies == "sleeper_synthetic"] = credit_limit[typologies == "sleeper_synthetic"] * rng.uniform(0.80, 1.10, size=int((typologies == "sleeper_synthetic").sum()))

    # Simulated time period (first 60% train, last 40% out-of-time test)
    period = np.where(np.arange(n_accounts) < int(0.60 * n_accounts), "train", "oot_test")

    return pd.DataFrame(
        {
            "account_id": np.arange(1, n_accounts + 1),
            "period": period,
            "typology": typologies,
            "is_fraud": is_fraud,
            "is_first_party": is_first_party,
            "credit_limit_usd": np.round(credit_limit, 2),
            "exposure_at_risk_usd": np.round(exposure, 2),
            "account_age_months": np.round(account_age, 2),
            "new_device_ratio_30d": np.round(new_device, 4),
            "geo_velocity_km_hr": np.round(geo_vel, 2),
            "mfa_failure_count_7d": mfa_fail,
            "card_not_present_share_30d": np.round(cnp_share, 4),
            "txn_velocity_24h": txn_vel,
            "utilization_30d": np.round(util_30d, 4),
            "utilization_jump_30d": np.round(util_jump, 4),
            "nsf_returned_payments_60d": nsf_60d,
            "cash_equivalent_share_30d": np.round(cash_equiv, 4),
            "dispute_to_spend_ratio_90d": np.round(dispute_ratio, 4),
            "matched_device_dispute_rate": np.round(matched_dev_disp, 4),
            "credit_limit_jump_post_dormancy": limit_jump_dorm,
            "authorized_user_cluster_size": au_cluster,
        }
    )


def _threshold_at_fpr_cap(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.01) -> float:
    """Find the lowest threshold keeping false-positive rate on honest accounts <= max_fpr."""
    legit_scores = scores[y_true == 0]
    return float(np.quantile(legit_scores, 1.0 - max_fpr))


def run_first_party_fraud_benchmark(
    n_accounts: int = 24000,
    seed: int = 42,
    fpr_cap: float = 0.01,
    fp_insult_cost_usd: float = 85.0,
) -> FirstPartyBenchmarkResult:
    """Train and evaluate Legacy ATO-Only vs Unified First-Party + Third-Party models OOT."""
    df = generate_first_party_card_dataset(n_accounts=n_accounts, seed=seed)
    train_df = df[df["period"] == "train"].copy()
    test_df = df[df["period"] == "oot_test"].copy()

    y_tr = train_df["is_fraud"].to_numpy()
    y_te = test_df["is_fraud"].to_numpy()

    # Model 1: Legacy Third-Party ATO Model (device/IP/geo/MFA signals only)
    ato_clf = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.06, max_iter=150, random_state=seed
    )
    ato_clf.fit(train_df[THIRD_PARTY_FEATURES], y_tr)
    test_df["score_ato_only"] = ato_clf.predict_proba(test_df[THIRD_PARTY_FEATURES])[:, 1]

    # Model 2: Unified Third-Party + First-Party Strategy Model
    uni_clf = HistGradientBoostingClassifier(
        max_depth=5, learning_rate=0.06, max_iter=180, random_state=seed
    )
    uni_clf.fit(train_df[UNIFIED_FEATURES], y_tr)
    test_df["score_unified"] = uni_clf.predict_proba(test_df[UNIFIED_FEATURES])[:, 1]

    # Separate first-party probability model for routing treatment actions
    fp_clf = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.06, max_iter=150, random_state=seed
    )
    fp_clf.fit(train_df[FIRST_PARTY_FEATURES], train_df["is_first_party"].to_numpy())
    test_df["score_first_party_only"] = fp_clf.predict_proba(test_df[FIRST_PARTY_FEATURES])[:, 1]

    model_rows: List[Dict[str, object]] = []
    typology_rows: List[Dict[str, object]] = []
    fraud_types = ["third_party_ato", "credit_bust_out", "friendly_fraud", "sleeper_synthetic"]

    for label, col in [
        ("Legacy_Third_Party_ATO_Model", "score_ato_only"),
        ("Unified_First_And_Third_Party_Model", "score_unified"),
    ]:
        scores = test_df[col].to_numpy()
        thr = _threshold_at_fpr_cap(y_te, scores, max_fpr=fpr_cap)
        flagged = scores >= thr

        tp = (flagged) & (y_te == 1)
        fp = (flagged) & (y_te == 0)
        fp_stressed = (flagged) & (test_df["typology"].to_numpy() == "honest_stressed")

        # Assume catching a fraudster prevents 75% of exposure_at_risk (some spend happens pre-flag)
        saved_usd = float(test_df.loc[tp, "exposure_at_risk_usd"].sum() * 0.75)
        insult_usd = float(fp.sum() * fp_insult_cost_usd)
        net_val = saved_usd - insult_usd

        fp_mask_1p = test_df["is_first_party"].to_numpy() == 1
        recall_all = float(tp.sum() / max(y_te.sum(), 1) * 100.0)
        recall_1p = float((flagged & fp_mask_1p).sum() / max(fp_mask_1p.sum(), 1) * 100.0)
        stressed_fp_rate = float(
            fp_stressed.sum() / max((test_df["typology"] == "honest_stressed").sum(), 1) * 100.0
        )

        model_rows.append(
            {
                "model": label,
                "roc_auc": round(float(roc_auc_score(y_te, scores)), 4),
                "pr_auc": round(float(average_precision_score(y_te, scores)), 4),
                "overall_recall_at_1pct_fpr_pct": round(recall_all, 2),
                "first_party_recall_at_1pct_fpr_pct": round(recall_1p, 2),
                "honest_stressed_fp_rate_pct": round(stressed_fp_rate, 2),
                "fraud_dollars_saved_usd": round(saved_usd, 0),
                "fp_insult_cost_usd": round(insult_usd, 0),
                "net_value_usd": round(net_val, 0),
            }
        )

        for typ in fraud_types:
            t_mask = test_df["typology"].to_numpy() == typ
            rec = float((flagged & t_mask).sum() / max(t_mask.sum(), 1) * 100.0)
            saved_t = float(test_df.loc[flagged & t_mask, "exposure_at_risk_usd"].sum() * 0.75)
            typology_rows.append(
                {
                    "model": label,
                    "typology": typ,
                    "n_cases_oot": int(t_mask.sum()),
                    "recall_at_1pct_fpr_pct": round(rec, 2),
                    "dollars_saved_usd": round(saved_t, 0),
                }
            )

    # Bank Treatment Matrix Comparison on Flagged Accounts (Unified Model)
    uni_thr = _threshold_at_fpr_cap(y_te, test_df["score_unified"].to_numpy(), max_fpr=fpr_cap)
    flagged_df = test_df[test_df["score_unified"] >= uni_thr].copy()

    # Route each flagged account to the right bank control instead of blanket hard account closure
    actions = []
    for _, row in flagged_df.iterrows():
        if row["dispute_to_spend_ratio_90d"] >= 0.14 and row["matched_device_dispute_rate"] >= 0.55:
            actions.append("Automated_Dispute_Representment")
        elif (row["nsf_returned_payments_60d"] >= 1 or row["utilization_jump_30d"] >= 0.35) and row["new_device_ratio_30d"] < 0.35:
            actions.append("Credit_Line_Freeze_And_ACH_Hold")
        else:
            actions.append("Hard_Decline_And_StepUp_Reissue")
    flagged_df["recommended_treatment"] = actions

    # Compare blanket account closure ($135 FP churn cost) vs targeted treatment matrix
    # ($18 cost for automated dispute review, $45 cost for temporary ACH hold, $135 for hard closure)
    treatment_fp_costs = {
        "Automated_Dispute_Representment": 18.0,
        "Credit_Line_Freeze_And_ACH_Hold": 45.0,
        "Hard_Decline_And_StepUp_Reissue": 135.0,
    }
    treatment_recovery_rates = {
        "Automated_Dispute_Representment": 0.78,
        "Credit_Line_Freeze_And_ACH_Hold": 0.82,
        "Hard_Decline_And_StepUp_Reissue": 0.75,
    }

    treat_rows = []
    for act in [
        "Hard_Decline_And_StepUp_Reissue",
        "Credit_Line_Freeze_And_ACH_Hold",
        "Automated_Dispute_Representment",
    ]:
        sub = flagged_df[flagged_df["recommended_treatment"] == act]
        tp_sub = sub[sub["is_fraud"] == 1]
        fp_sub = sub[sub["is_fraud"] == 0]
        saved = float(tp_sub["exposure_at_risk_usd"].sum() * treatment_recovery_rates[act])
        cost = float(len(fp_sub) * treatment_fp_costs[act])
        treat_rows.append(
            {
                "treatment_action": act,
                "accounts_routed": int(len(sub)),
                "true_fraud_caught": int(len(tp_sub)),
                "false_positives": int(len(fp_sub)),
                "fp_unit_cost_usd": treatment_fp_costs[act],
                "dollars_saved_usd": round(saved, 0),
                "fp_cost_usd": round(cost, 0),
                "net_value_usd": round(saved - cost, 0),
            }
        )

    return FirstPartyBenchmarkResult(
        model_summary=pd.DataFrame(model_rows),
        typology_recall=pd.DataFrame(typology_rows),
        treatment_matrix_summary=pd.DataFrame(treat_rows),
        scored_test_df=test_df,
    )
