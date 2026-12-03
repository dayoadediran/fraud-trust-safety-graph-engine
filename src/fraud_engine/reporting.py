"""Publication-grade dark-theme executive charts for Fraud, Collusion & Trust/Safety Engine."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "figure.facecolor": "#0F172A",
        "axes.facecolor": "#1E293B",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#E2E8F0",
        "text.color": "#F8FAFC",
        "xtick.color": "#CBD5E1",
        "ytick.color": "#CBD5E1",
        "grid.color": "#334155",
        "grid.alpha": 0.45,
        "font.size": 10.5,
        "axes.titlesize": 12.2,
        "axes.titleweight": "bold",
    }
)


def plot_cms_scale_and_statutes(
    scale_df: pd.DataFrame,
    statutes_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Two-panel chart: Real ~51M-Row CMS Scale/Spend & Top Federal OIG Fraud Statutes."""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=180)

    # Panel A: Annual Medicare Spend & Future Fraud Exclusions
    ax = axes[0]
    years = scale_df["billing_year"].astype(str)
    x = np.arange(len(years))
    bars = ax.bar(x, scale_df["total_medicare_spend_billions"], width=0.48, color="#38BDF8", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(years)
    ax.set_ylim(0, float(scale_df["total_medicare_spend_billions"].max()) * 1.28)
    ax.set_ylabel("Total Medicare Part D Spend ($ Billions)", color="#38BDF8")
    ax.set_title("A. CMS Medicare Part D Scale & Delayed OIG Exclusions")
    ax.grid(axis="y", linestyle="--")
    for b, n_rows, n_ex, lag in zip(
        bars,
        scale_df["total_provider_drug_rows"],
        scale_df["future_oig_excluded_providers"],
        scale_df["avg_detection_lag_years"],
    ):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 5,
            f"${b.get_height():.0f}B\n({n_rows/1e6:.1f}M rows)\n{int(n_ex)} future excl. ({lag:.1f}y lag)",
            ha="center",
            va="bottom",
            fontsize=8.6,
            color="#F8FAFC",
        )

    # Panel B: Top Federal Exclusion Statutes by Pre-Exclusion Medicare Dollars
    ax2 = axes[1]
    top_s = statutes_df.head(6).copy()
    labels = [f"{t}\n({d[:24]}..)" if len(d) > 26 else f"{t}\n({d})" for t, d in zip(top_s["excl_type"], top_s["statute_description"])]
    y_pos = np.arange(len(labels))
    bars2 = ax2.barh(y_pos, top_s["pre_exclusion_medicare_spend_mm"], height=0.55, color="#FB7185", alpha=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlim(0, float(top_s["pre_exclusion_medicare_spend_mm"].max()) * 1.44)
    ax2.set_xlabel("Pre-Exclusion Medicare Drug Spend ($ Millions)")
    ax2.set_title("B. Pre-Exclusion Spend by OIG Federal Fraud Statute")
    ax2.grid(axis="x", linestyle="--")
    for b, cnt in zip(bars2, top_s["excluded_active_prescribers"]):
        ax2.text(
            b.get_width() + 2,
            b.get_y() + b.get_height() / 2,
            f"${b.get_width():.1f}M ({int(cnt)} NPIs)",
            va="center",
            fontsize=8.4,
            fontweight="bold",
        )

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_cms_siu_capture_curves(
    siu_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Two-panel chart: Real Out-of-Time CMS SIU Fraud Recall & Dollars-at-Risk Capture."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.1), dpi=180)
    styles = {
        "Tabular_Billing_Only": ("#94A3B8", "--", "o"),
        "Graph_And_Peer_Augmented": ("#38BDF8", "-", "s"),
        "Graph_Expected_Dollar_Triage": ("#34D399", "-", "^"),
    }

    # Panel A: Fraudster Recall @ SIU Capacity
    ax = axes[0]
    for name, (c, ls, mk) in styles.items():
        sub = siu_df[siu_df["model"] == name]
        ax.plot(sub["review_capacity_pct"], sub["recall_pct"], color=c, linestyle=ls, marker=mk, linewidth=2.4, markersize=7, label=name.replace("_", " "))
    ax.plot([0, 5], [0, 5], color="#475569", linestyle=":", label="Random Audit Baseline")
    ax.set_xlabel("SIU Provider Review Capacity (% of Active Prescribers)")
    ax.set_ylabel("Future OIG Fraudsters Caught (%)")
    ax.set_title("A. OOT Provider Recall (Unseen NPIs, 2022 → 2023–26)")
    ax.grid(True, linestyle="--")
    ax.legend(frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.5)

    # Panel B: At-Risk Medicare Dollars Captured @ SIU Capacity
    ax2 = axes[1]
    for name, (c, ls, mk) in styles.items():
        sub = siu_df[siu_df["model"] == name]
        ax2.plot(sub["review_capacity_pct"], sub["fraud_exposure_share_pct"], color=c, linestyle=ls, marker=mk, linewidth=2.4, markersize=7, label=name.replace("_", " "))
    ax2.set_xlabel("SIU Provider Review Capacity (% of Active Prescribers)")
    ax2.set_ylabel("Share of Future-Excluded Medicare Dollars Captured (%)")
    ax2.set_title("B. Dollar-Weighted SIU Triage Captures Disproportionate Exposure")
    ax2.grid(True, linestyle="--")
    ax2.legend(frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.5)

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_adversarial_ring_comparison(
    comp_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Two-panel chart: Tabular vs Heterogeneous Graph Recall on Stealth Rings & Net Value."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.1), dpi=180)

    # Panel A: Recall by Fraud Archetype at 1% False-Positive Cap
    ax = axes[0]
    metrics = ["solo_ato_recall_pct", "stealth_ring_recall_pct", "recall_at_1pct_fpr_pct"]
    m_labels = ["Solo ATO\n(Loud Velocity)", "Stealth Collusion\nRings (Graph)", "Overall Fraud\n@ 1% FPR"]
    x = np.arange(len(metrics))
    w = 0.34
    tab_vals = comp_df.loc[comp_df["model"] == "Tabular_Only_GBDT", metrics].iloc[0].to_numpy()
    grp_vals = comp_df.loc[comp_df["model"] == "Heterogeneous_Graph_GBDT", metrics].iloc[0].to_numpy()

    b1 = ax.bar(x - w / 2, tab_vals, width=w, color="#FB7185", label="Tabular-Only GBDT")
    b2 = ax.bar(x + w / 2, grp_vals, width=w, color="#34D399", label="Heterogeneous Graph GBDT")
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels)
    ax.set_ylim(0, 126)
    ax.set_ylabel("Fraud Recall at 1.0% False-Positive Cap (%)")
    ax.set_title("A. Why Tabular ML Misses Stealth Collusion Rings")
    ax.grid(axis="y", linestyle="--")
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=9)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.1f}%", ha="center", fontweight="bold", fontsize=9)

    # Panel B: Net Dollar Value Saved (Blocked Fraud - FP Customer Insult)
    ax2 = axes[1]
    names = ["Tabular-Only\nGBDT", "Heterogeneous\nGraph GBDT"]
    vals = comp_df["net_value_usd"].to_numpy() / 1e3
    bars = ax2.bar(names, vals, width=0.46, color=["#FB7185", "#34D399"])
    ax2.set_ylim(0, max(float(vals.max()) * 1.25, 10.0))
    ax2.set_ylabel("Net Fraud Value Saved ($ Thousands)")
    ax2.set_title("B. Net Economic Value at Fixed 1% Customer-Insult Cap")
    ax2.grid(axis="y", linestyle="--")
    for b in bars:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + max(vals.max() * 0.03, 1), f"${b.get_height():,.1f}k", ha="center", fontweight="bold", fontsize=10)

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_contextual_bandit_friction(
    policy_df: pd.DataFrame,
    curves: Dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Two-panel chart: Online LinUCB Bandit vs Static Thresholds Under Adversarial MFA Drift."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.1), dpi=180)

    # Panel A: Cumulative Net Value Trajectory Across Mid-Stream Attack Shift
    ax = axes[0]
    palette = {
        "Static Single-Threshold": ("#FB7185", "--"),
        "Static Two-Threshold (MFA)": ("#F59E0B", "-."),
        "Online LinUCB Bandit": ("#34D399", "-"),
    }
    n = len(next(iter(curves.values())))
    x = np.arange(n) / 1000.0
    for name, c_arr in curves.items():
        col, ls = palette[name]
        ax.plot(x, c_arr / 1e3, color=col, linestyle=ls, linewidth=2.5, label=name)
    ax.axvline(n / 2000.0, color="#FACC15", linestyle=":", linewidth=2.0, label="Mid-Stream Attack Shift (OTP Phishing)")
    ax.set_xlabel("Live Transactions Processed (Thousands)")
    ax.set_ylabel("Cumulative Net Dollar Value ($ Thousands)")
    ax.set_title("A. Adaptive Bandit vs Static Rules Under Attack Drift")
    ax.grid(True, linestyle="--")
    ax.legend(frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.5)

    # Panel B: Post-Drift Regime 2 Net Value & Customer Insult Rate
    ax2 = axes[1]
    short_names = ["Static Single\nThreshold", "Static Two\nThreshold (MFA)", "Online LinUCB\nBandit"]
    r2_vals = policy_df["regime2_post_drift_value_usd"].to_numpy() / 1e3
    insults = policy_df["legit_insult_rate_pct"].to_numpy()
    bars = ax2.bar(short_names, r2_vals, width=0.5, color=["#FB7185", "#F59E0B", "#34D399"])
    v_min = min(float(r2_vals.min()), 0.0)
    v_max = max(float(r2_vals.max()), 5.0)
    span = max(v_max - v_min, 10.0)
    ax2.set_ylim(v_min - 0.22 * span, v_max + 0.26 * span)
    ax2.axhline(0.0, color="#E2E8F0", linewidth=1.0)
    ax2.set_ylabel("Post-Drift Net Value ($ Thousands)")
    ax2.set_title("B. Post-Drift Net Value & Legitimate Customer Insult")
    ax2.grid(axis="y", linestyle="--")
    for b, ins in zip(bars, insults):
        off = 0.04 * span if b.get_height() >= 0 else -0.14 * span
        ax2.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + off,
            f"${b.get_height():+.1f}k\n({ins:.2f}% insult)",
            ha="center",
            fontweight="bold",
            fontsize=8.6,
        )

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)



def plot_first_party_fraud_strategy(
    typology_df: pd.DataFrame,
    treatment_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Two-panel chart: Legacy ATO vs Unified First-Party Recall by Typology & Treatment Matrix."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=180)

    # Panel A: Recall by Fraud Typology at 1.0% False-Positive Cap
    ax = axes[0]
    order = ["third_party_ato", "credit_bust_out", "friendly_fraud", "sleeper_synthetic"]
    labels = ["Third-Party\nATO", "Credit\nBust-Out", "Friendly Fraud\n(Disputes)", "Sleeper\nSynthetic"]
    ato_sub = typology_df[typology_df["model"] == "Legacy_Third_Party_ATO_Model"].set_index("typology")
    uni_sub = typology_df[typology_df["model"] == "Unified_First_And_Third_Party_Model"].set_index("typology")

    x = np.arange(len(order))
    w = 0.36
    b1 = ax.bar(x - w / 2, [ato_sub.loc[k, "recall_at_1pct_fpr_pct"] for k in order], width=w, color="#94A3B8", label="Legacy Third-Party ATO Only")
    b2 = ax.bar(x + w / 2, [uni_sub.loc[k, "recall_at_1pct_fpr_pct"] for k in order], width=w, color="#38BDF8", label="Unified First + Third Party")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Recall at 1.0% False-Positive Cap (%)")
    ax.set_title("A. First-Party vs Third-Party Recall (Simulated Card Cohort)")
    ax.grid(axis="y", linestyle="--")
    ax.legend(frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.5, loc="upper right")
    for bars in (b1, b2):
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 2.2,
                f"{b.get_height():.1f}%",
                ha="center",
                fontsize=8.3,
                fontweight="bold",
            )

    # Panel B: Targeted Bank Treatment Matrix Net Dollars Saved
    ax2 = axes[1]
    t_labels = [
        "Hard Decline /\nCard Reissue\n(ATO)",
        "Credit Freeze /\nACH Float Hold\n(Bust-Out)",
        "Automated Dispute\nRepresentment\n(Friendly Fraud)",
    ]
    vals_k = treatment_df["net_value_usd"].to_numpy() / 1e3
    fps = treatment_df["false_positives"].to_numpy()
    tps = treatment_df["true_fraud_caught"].to_numpy()
    bars2 = ax2.bar(t_labels, vals_k, width=0.52, color=["#FB7185", "#34D399", "#F59E0B"])
    ax2.set_ylim(0, float(vals_k.max()) * 1.32)
    ax2.set_ylabel("Net Dollar Value Saved ($ Thousands)")
    ax2.set_title("B. Targeted Bank Treatment Matrix (OOT Net Value)")
    ax2.grid(axis="y", linestyle="--")
    for b, tp_n, fp_n in zip(bars2, tps, fps):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + float(vals_k.max()) * 0.03,
            f"${b.get_height():.1f}k\n({int(tp_n)} TP / {int(fp_n)} FP)",
            ha="center",
            fontsize=8.4,
            fontweight="bold",
        )

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
