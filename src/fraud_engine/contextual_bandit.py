"""Adaptive Fraud Friction Decisioning via Contextual Bandits (LinUCB) Under Attack Drift.

Real Trust & Safety and Payments Risk teams do not make binary predictions—they pick
among three friction actions per transaction:
  - Action 0 (Allow):     No customer friction; earns 2.2% margin if legit, loses 1.15x amount if fraud
  - Action 1 (Step-Up):   MFA / ID check catches 78% of fraud; 12% legit drop-off + $0.35 check cost
  - Action 2 (Hard Block): Catches 100% of fraud; loses margin + $35 lifetime customer insult if legit

Simulates an online transaction stream where adversaries shift tactics mid-stream
(e.g., rotating from high-ticket solo ATO to mid-ticket collusion rings with higher
MFA bypass resistance), comparing:
1. Static Single-Threshold Block Policy
2. Static Two-Threshold (Allow / Step-Up / Block) Policy
3. Online Contextual Bandit (Disjoint LinUCB with delayed-batch updates)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd


@dataclass
class BanditBenchmarkResult:
    policy_summary: pd.DataFrame
    cumulative_value_curves: Dict[str, np.ndarray]


def _action_reward(
    action: int,
    is_fraud: int,
    amount: float,
    mfa_catch_prob: float,
    rng: np.random.Generator,
) -> Tuple[float, int]:
    """Return realized net dollar reward and false-positive insult flag."""
    margin = 0.022 * amount
    if action == 0:  # Allow
        if is_fraud:
            return -1.15 * amount, 0
        return margin, 0
    if action == 1:  # Step-Up MFA
        if is_fraud:
            caught = rng.random() < mfa_catch_prob
            return (-0.35 if caught else -1.15 * amount - 0.35), 0
        # 12% legitimate abandonment under friction
        abandoned = rng.random() < 0.12
        return ((-4.0 - 0.35) if abandoned else (margin - 0.35)), int(abandoned)
    # Action 2: Hard Block
    if is_fraud:
        return 0.0, 0
    return -35.0, 1


def run_adaptive_friction_bandit_benchmark(
    scored_test_df: pd.DataFrame,
    seed: int = 42,
) -> BanditBenchmarkResult:
    """Compare Static Thresholds vs Safe Discounted LinUCB Bandit under adversarial attack drift.

    Focuses adaptive exploration on the decisionable risk zone (`score >= 0.03`), keeping
    clearly clean customers frictionless. Mid-stream, adversaries introduce OTP-phishing kits
    (slashing MFA catch rate from 85% -> 35% on high-ticket/ring transactions) and shift
    ticket sizes upward; discounted LinUCB adapts online while static rules lag.
    """
    rng = np.random.default_rng(seed)
    df = scored_test_df.sort_values("event_day").reset_index(drop=True).copy()
    n = len(df)

    # Blend graph + tabular scores with mild real-time latency noise so realistic gray-zone mass exists
    raw_scores = 0.65 * df["score_graph"].to_numpy(dtype=float) + 0.35 * df["score_tabular"].to_numpy(dtype=float)
    scores = np.clip(raw_scores + rng.normal(0.0, 0.04, size=n), 0.001, 0.999)
    amounts = df["txn_amount"].to_numpy(dtype=float)
    y_fraud = df["is_fraud"].to_numpy(dtype=int)
    ring_density = df["ring_density_score"].to_numpy(dtype=float)

    # Mid-stream adversarial concept drift at t = n // 2:
    # Fraudsters deploy OTP-phishing kits (MFA catch drops 0.85 -> 0.35) & increase ticket sizes 1.6x!
    mid = n // 2
    amounts_stream = amounts.copy()
    amounts_stream[mid:] = np.where(y_fraud[mid:] == 1, amounts_stream[mid:] * 1.60, amounts_stream[mid:])
    mfa_catch_stream = np.where(np.arange(n) >= mid, 0.35, 0.85)

    # Context vector for LinUCB
    amt_norm = np.log1p(amounts_stream) / 8.0
    ring_norm = np.clip(ring_density / 4.0, 0.0, 2.0)
    X_ctx = np.column_stack(
        [
            np.ones(n),
            scores,
            amt_norm,
            ring_norm,
            scores * amt_norm,
            scores * ring_norm,
        ]
    )
    d = X_ctx.shape[1]
    n_actions = 3

    # Disjoint Discounted LinUCB initialized with sensible economic prior weights (weak ridge prior)
    A = [np.eye(d) * 3.0 for _ in range(n_actions)]
    # Weak domain prior: Action 0 prefers low score; Action 2 prefers high score*amount
    b = [
        np.array([0.05, -0.5, 0.02, -0.05, -0.8, -0.2]),
        np.array([-0.03, 0.15, 0.0, 0.0, -0.2, 0.0]),
        np.array([-0.35, 0.65, 0.05, 0.15, 0.9, 0.3]),
    ]
    alpha_ucb = 0.045
    forgetting = 0.995  # fast adaptation to mid-stream OTP-phishing drift

    rewards_single = np.zeros(n)
    rewards_two_thr = np.zeros(n)
    rewards_bandit = np.zeros(n)

    fp_single = 0
    fp_two_thr = 0
    fp_bandit = 0
    bandit_actions = np.zeros(n, dtype=int)

    # Delayed feedback buffer (simulates 35-step chargeback / verification lag)
    delay_buffer = []

    for t in range(n):
        s = scores[t]
        amt = amounts_stream[t]
        y = int(y_fraud[t])
        mfa_p = float(mfa_catch_stream[t])

        # Policy 1: Static Single Threshold (Allow vs Hard Block at score >= 0.45)
        a1 = 2 if s >= 0.45 else 0
        r1, f1 = _action_reward(a1, y, amt, mfa_p, rng)
        rewards_single[t] = r1
        fp_single += f1

        # Policy 2: Static Two-Threshold (Allow <0.15, Step-Up 0.15..0.65, Hard Block >=0.65)
        a2 = 2 if s >= 0.65 else (1 if s >= 0.15 else 0)
        r2, f2 = _action_reward(a2, y, amt, mfa_p, rng)
        rewards_two_thr[t] = r2
        fp_two_thr += f2

        # Policy 3: Safe Online Discounted LinUCB Contextual Bandit
        x = X_ctx[t]
        if s < 0.04:
            # Guardrail: never add friction to clearly clean low-risk accounts
            a3 = 0
        else:
            ucb_vals = np.empty(n_actions)
            for a_idx in range(n_actions):
                A_inv = np.linalg.inv(A[a_idx])
                theta = A_inv @ b[a_idx]
                bonus = alpha_ucb * np.sqrt(max(float(x @ A_inv @ x), 1e-9))
                ucb_vals[a_idx] = float(x @ theta) + bonus
            a3 = int(np.argmax(ucb_vals))

        r3, f3 = _action_reward(a3, y, amt, mfa_p, rng)
        rewards_bandit[t] = r3
        fp_bandit += f3
        bandit_actions[t] = a3

        # Only update bandit arms on decisionable risk contexts (prevents trivial clean-tx flooding)
        if s >= 0.04:
            delay_buffer.append((t + 35, a3, x, r3 / 100.0))

        while delay_buffer and delay_buffer[0][0] <= t:
            _, a_old, x_old, r_old = delay_buffer.pop(0)
            A[a_old] = forgetting * A[a_old] + np.outer(x_old, x_old)
            b[a_old] = forgetting * b[a_old] + r_old * x_old

    n_legit = max(int((y_fraud == 0).sum()), 1)
    summary = pd.DataFrame(
        [
            {
                "policy": "1_Static_Single_Threshold_Block",
                "total_net_value_usd": round(float(rewards_single.sum()), 0),
                "regime2_post_drift_value_usd": round(float(rewards_single[mid:].sum()), 0),
                "legit_insult_rate_pct": round(100.0 * fp_single / n_legit, 2),
                "step_up_share_pct": 0.0,
                "hard_block_share_pct": round(100.0 * float((scores >= 0.45).mean()), 2),
            },
            {
                "policy": "2_Static_Two_Threshold_MFA",
                "total_net_value_usd": round(float(rewards_two_thr.sum()), 0),
                "regime2_post_drift_value_usd": round(float(rewards_two_thr[mid:].sum()), 0),
                "legit_insult_rate_pct": round(100.0 * fp_two_thr / n_legit, 2),
                "step_up_share_pct": round(100.0 * float(((scores >= 0.15) & (scores < 0.65)).mean()), 2),
                "hard_block_share_pct": round(100.0 * float((scores >= 0.65).mean()), 2),
            },
            {
                "policy": "3_Online_LinUCB_Contextual_Bandit",
                "total_net_value_usd": round(float(rewards_bandit.sum()), 0),
                "regime2_post_drift_value_usd": round(float(rewards_bandit[mid:].sum()), 0),
                "legit_insult_rate_pct": round(100.0 * fp_bandit / n_legit, 2),
                "step_up_share_pct": round(100.0 * float((bandit_actions == 1).mean()), 2),
                "hard_block_share_pct": round(100.0 * float((bandit_actions == 2).mean()), 2),
            },
        ]
    )

    curves = {
        "Static Single-Threshold": np.cumsum(rewards_single),
        "Static Two-Threshold (MFA)": np.cumsum(rewards_two_thr),
        "Online LinUCB Bandit": np.cumsum(rewards_bandit),
    }
    return BanditBenchmarkResult(policy_summary=summary, cumulative_value_curves=curves)
