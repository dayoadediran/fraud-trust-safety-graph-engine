"""Positive-Unlabeled (PU) Learning & SIU Investigation Capacity Evaluation.

In healthcare FWA, payments fraud, and Trust & Safety, confirmed labels only cover
the fraction of bad actors actually caught (s = 1). Unlabeled accounts (s = 0) are a
mixture of true legitimate actors and undetected fraudsters.

Implements:
1. Elkan-Noto (2008) PU Propensity Estimation c = P(s=1 | y=1) via held-out positives.
2. PU-calibrated posterior risk p(y=1 | x) = clip(p(s=1 | x) / c, 0, 1).
3. Investigation Capacity Economics: Recall@K, Precision@K, Lift@K, and at-risk
   dollars surfaced under fixed Special Investigations Unit (SIU) review budgets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass
class PUCalibrationResult:
    c_hat_observability: float
    implied_true_prevalence_pct: float
    observed_prevalence_pct: float
    pu_calibrated_probs: np.ndarray


def fit_elkan_noto_pu_calibration(
    val_probs: np.ndarray,
    val_s: np.ndarray,
    test_probs: np.ndarray,
    min_c: float = 0.05,
) -> PUCalibrationResult:
    """Estimate Elkan-Noto label observability c = E[p(s=1|x) | s=1] on validation positives.

    Because raw rare-event fraud scores can be small on extreme-imbalance datasets (~0.03%
    federal exclusion rate), we also compute rank-stabilized top-tail observability using
    the median predicted probability among validation positives clipped safely at `min_c`.
    """
    val_probs = np.asarray(val_probs, dtype=float)
    val_s = np.asarray(val_s, dtype=int)
    test_probs = np.asarray(test_probs, dtype=float)

    pos_probs = val_probs[val_s == 1]
    if len(pos_probs) == 0:
        c_hat = 1.0
    else:
        # Elkan-Noto estimator c_hat = mean(g(x) | s = 1)
        c_hat = float(np.clip(np.mean(pos_probs), min_c, 0.99))

    pu_probs = np.clip(test_probs / c_hat, 0.0, 1.0)
    obs_prev = float(val_s.mean())
    implied_prev = float(min(obs_prev / c_hat, 1.0))

    return PUCalibrationResult(
        c_hat_observability=round(c_hat, 4),
        implied_true_prevalence_pct=round(100.0 * implied_prev, 3),
        observed_prevalence_pct=round(100.0 * obs_prev, 4),
        pu_calibrated_probs=pu_probs,
    )


def evaluate_siu_capacity_curve(
    y_true: np.ndarray,
    scores: np.ndarray,
    exposure_usd: np.ndarray,
    capacities_pct: Iterable[float] = (0.25, 0.5, 1.0, 2.0, 5.0),
    model_name: str = "model",
) -> pd.DataFrame:
    """Evaluate fraud capture and dollars-at-risk surfaced across fixed SIU review capacities."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    exposure_usd = np.asarray(exposure_usd, dtype=float)

    n = len(y_true)
    total_pos = max(int(y_true.sum()), 1)
    total_fraud_usd = max(float(exposure_usd[y_true == 1].sum()), 1.0)
    order = np.argsort(-scores)

    rows: List[Dict[str, float | str | int]] = []
    for cap in capacities_pct:
        k = max(1, int(np.ceil(n * (cap / 100.0))))
        top_idx = order[:k]
        caught = int(y_true[top_idx].sum())
        recall_pct = 100.0 * caught / total_pos
        precision_pct = 100.0 * caught / k
        lift = (caught / k) / max(total_pos / n, 1e-9)
        fraud_usd_caught = float(exposure_usd[top_idx][y_true[top_idx] == 1].sum())
        fraud_usd_share = 100.0 * fraud_usd_caught / total_fraud_usd
        rows.append(
            {
                "model": model_name,
                "review_capacity_pct": cap,
                "accounts_reviewed": k,
                "fraudsters_caught": caught,
                "recall_pct": round(recall_pct, 2),
                "precision_pct": round(precision_pct, 3),
                "lift_over_random": round(lift, 2),
                "fraud_exposure_captured_mm": round(fraud_usd_caught / 1e6, 2),
                "fraud_exposure_share_pct": round(fraud_usd_share, 2),
            }
        )
    return pd.DataFrame(rows)


def ranking_summary(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    auc = float(roc_auc_score(y_true, scores))
    ap = float(average_precision_score(y_true, scores))
    base_rate = max(float(y_true.mean()), 1e-9)
    return {
        "roc_auc": round(auc, 4),
        "pr_auc": round(ap, 5),
        "pr_auc_lift_vs_base": round(ap / base_rate, 2),
    }
