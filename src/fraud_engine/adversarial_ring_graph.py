"""Track B: Adversarial Payments / Trust & Safety Heterogeneous Collusion Ring Engine.

Simulates an adversarial fintech / platform abuse environment with:
- Legitimate everyday users (clean behavior + occasional shared household IP/device)
- Opportunistic solo ATO / card-testing fraud (high velocity — caught easily by tabular ML)
- Coordinated Synthetic Identity & Mule Collusion Rings (individually quiet transactions
  that mimic legitimate users on tabular features, exposed primarily through shared
  devices, IP subnets, and payout bank accounts in a Heterogeneous Entity Graph!)

Compares:
1. Tabular-Only Gradient Boosting (blind to shared entity topology)
2. Graph-Augmented Model (2-hop heterogeneous entity graph features + temporal neighbor
   risk propagation computed strictly from historical confirmed fraud — zero leakage!)
evaluated under a strict 1.0% False-Positive Customer-Insult budget.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score


TABULAR_COLS = [
    "txn_amount",
    "account_age_days",
    "txn_velocity_24h",
    "amount_vs_user_avg",
    "ip_geo_mismatch",
    "night_txn_flag",
    "new_payout_flag",
]

GRAPH_COLS = [
    "device_shared_accounts",
    "payout_shared_accounts",
    "ip_shared_accounts",
    "component_size",
    "two_hop_entity_degree",
    "hist_fraud_1hop_count",
    "hist_fraud_2hop_rate",
    "ring_density_score",
]


@dataclass
class RingBenchmarkResult:
    accounts_df: pd.DataFrame
    comparison_table: pd.DataFrame
    slice_recall_table: pd.DataFrame
    test_df_scored: pd.DataFrame


def generate_adversarial_ring_network(
    n_accounts: int = 18000,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate time-ordered accounts with solo ATO fraud and stealth collusion rings."""
    rng = np.random.default_rng(seed)

    # Archetypes: 95.8% Legit, 1.8% Solo ATO (noisy tabular), 2.4% Stealth Collusion Rings (quiet tabular!)
    n_solo = int(0.018 * n_accounts)
    n_ring_accounts = int(0.024 * n_accounts)
    n_legit = n_accounts - n_solo - n_ring_accounts

    archetype = np.array(
        ["legit"] * n_legit + ["solo_ato"] * n_solo + ["collusion_ring"] * n_ring_accounts
    )
    rng.shuffle(archetype)
    is_fraud = (archetype != "legit").astype(int)
    is_solo = archetype == "solo_ato"
    is_ring = archetype == "collusion_ring"

    # Time index 0..59 days (0..39 train, 40..59 out-of-time test)
    event_day = rng.integers(0, 60, size=n_accounts)

    # Tabular features: solo ATO looks loud; stealth collusion rings mimic normal users closely!
    txn_amount = np.where(
        is_solo,
        rng.lognormal(6.5, 0.7, size=n_accounts),
        np.where(
            is_ring,
            rng.lognormal(5.55, 0.55, size=n_accounts),  # deliberately moderate ticket size
            rng.lognormal(5.15, 0.75, size=n_accounts),
        ),
    )
    txn_amount = np.clip(txn_amount, 15.0, 9500.0).round(2)

    account_age_days = np.where(
        is_solo,
        rng.exponential(18.0, size=n_accounts),
        np.where(
            is_ring,
            rng.exponential(75.0, size=n_accounts) + 14.0,  # aged "sleeper" synthetic accounts
            rng.exponential(180.0, size=n_accounts) + 5.0,
        ),
    ).clip(1, 1200).round(0)

    txn_velocity_24h = np.where(
        is_solo,
        rng.poisson(5.2, size=n_accounts) + 1,
        np.where(
            is_ring,
            rng.poisson(1.6, size=n_accounts) + 1,  # low-and-slow to dodge velocity rules
            rng.poisson(1.2, size=n_accounts) + 1,
        ),
    )

    amount_vs_user_avg = np.where(
        is_solo,
        rng.lognormal(1.15, 0.45, size=n_accounts),
        np.where(
            is_ring,
            rng.lognormal(0.25, 0.35, size=n_accounts),
            rng.lognormal(0.05, 0.38, size=n_accounts),
        ),
    ).clip(0.2, 18.0).round(3)

    ip_geo_mismatch = rng.binomial(1, np.where(is_solo, 0.62, np.where(is_ring, 0.16, 0.08)))
    night_txn_flag = rng.binomial(1, np.where(is_solo, 0.48, np.where(is_ring, 0.24, 0.17)))
    new_payout_flag = rng.binomial(1, np.where(is_solo, 0.55, np.where(is_ring, 0.28, 0.10)))

    # Entity assignments (Devices, Payout Bank Accounts, IP Subnets)
    # Legit users mostly have unique devices/payouts with small household overlap (~6%)
    device_ids = np.array([f"dev_u_{i}" for i in range(n_accounts)], dtype=object)
    payout_ids = np.array([f"pay_u_{i}" for i in range(n_accounts)], dtype=object)
    ip_ids = np.array([f"ip_u_{i}" for i in range(n_accounts)], dtype=object)

    # Legit household & small-business shared IP/device noise (realistic false-positive challenge!)
    legit_idx = np.where(archetype == "legit")[0]
    n_clusters = max(1, int(0.08 * len(legit_idx)))
    hh_members = rng.choice(legit_idx, size=min(len(legit_idx), n_clusters * 3), replace=False)
    for h in range(0, len(hh_members) - 2, 3):
        ip_ids[hh_members[h + 1]] = ip_ids[hh_members[h]]
        ip_ids[hh_members[h + 2]] = ip_ids[hh_members[h]]
        if rng.random() < 0.45:
            device_ids[hh_members[h + 1]] = device_ids[hh_members[h]]
        if rng.random() < 0.20:
            payout_ids[hh_members[h + 1]] = payout_ids[hh_members[h]]

    # Coordinated Collusion Rings: mix of medium rings (5-12 accounts) and stealthy fresh sub-rings
    ring_idx = np.where(is_ring)[0]
    n_rings = max(10, len(ring_idx) // 7)
    ring_assignments = rng.integers(0, n_rings, size=len(ring_idx))
    for pos, acct_i in enumerate(ring_idx):
        r_id = int(ring_assignments[pos])
        # 85% reuse ring device, 80% reuse ring payout, 85% reuse ring IP (realistic partial linkage!)
        if rng.random() < 0.85:
            device_ids[acct_i] = f"dev_ring_{r_id}_{rng.integers(0, 3)}"
        if rng.random() < 0.80:
            payout_ids[acct_i] = f"pay_ring_{r_id}_{rng.integers(0, 2)}"
        if rng.random() < 0.85:
            ip_ids[acct_i] = f"ip_ring_{r_id}_{rng.integers(0, 2)}"

    # A subset of solo ATO accounts reuse compromised proxy IPs
    solo_idx = np.where(is_solo)[0]
    for acct_i in solo_idx:
        if rng.random() < 0.45:
            ip_ids[acct_i] = f"ip_proxy_{rng.integers(0, max(5, len(solo_idx) // 6))}"

    return pd.DataFrame(
        {
            "account_id": np.arange(n_accounts, dtype=int),
            "event_day": event_day,
            "archetype": archetype,
            "is_fraud": is_fraud,
            "txn_amount": txn_amount,
            "account_age_days": account_age_days,
            "txn_velocity_24h": txn_velocity_24h,
            "amount_vs_user_avg": amount_vs_user_avg,
            "ip_geo_mismatch": ip_geo_mismatch,
            "night_txn_flag": night_txn_flag,
            "new_payout_flag": new_payout_flag,
            "device_id": device_ids,
            "payout_id": payout_ids,
            "ip_id": ip_ids,
        }
    )


def extract_heterogeneous_graph_features(
    df: pd.DataFrame,
    label_cutoff_day: int,
) -> pd.DataFrame:
    """Compute topology + strictly historical 2-hop risk propagation on the Account-Entity graph.

    Only accounts with `event_day < label_cutoff_day` can contribute historical fraud labels
    into neighbor risk propagation — preventing any future label leakage into test scores.
    """
    adj: Dict[str, Set[str]] = defaultdict(set)
    acct_nodes = [f"A_{i}" for i in df["account_id"].to_numpy()]

    dev_arr = df["device_id"].to_numpy()
    pay_arr = df["payout_id"].to_numpy()
    ip_arr = df["ip_id"].to_numpy()

    for a_node, d, p, ip in zip(acct_nodes, dev_arr, pay_arr, ip_arr):
        for ent in (f"D_{d}", f"P_{p}", f"I_{ip}"):
            adj[a_node].add(ent)
            adj[ent].add(a_node)

    # Connected component sizes via fast BFS over the heterogeneous Account-Entity graph
    comp_size_map: Dict[str, int] = {}
    visited: Set[str] = set()
    for start in acct_nodes:
        if start in visited:
            continue
        q = deque([start])
        visited.add(start)
        comp_accts: List[str] = []
        while q:
            u = q.popleft()
            if u.startswith("A_"):
                comp_accts.append(u)
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        c_size = len(comp_accts)
        for a in comp_accts:
            comp_size_map[a] = c_size

    # Historical confirmed fraud lookup (strictly prior to label_cutoff_day!)
    # Simulates 70% confirmed-fraud observability in historical data (delayed/PU reality)
    rng = np.random.default_rng(101)
    known_hist_fraud = set(
        f"A_{aid}"
        for aid, day, y in zip(df["account_id"], df["event_day"], df["is_fraud"])
        if day < label_cutoff_day and y == 1 and rng.random() < 0.70
    )

    # Pre-compute historical fraud counts per entity
    entity_hist_fraud: Dict[str, int] = defaultdict(int)
    for a_node in known_hist_fraud:
        for ent in adj[a_node]:
            entity_hist_fraud[ent] += 1

    dev_shared = np.empty(len(df), dtype=float)
    pay_shared = np.empty(len(df), dtype=float)
    ip_shared = np.empty(len(df), dtype=float)
    comp_sizes = np.empty(len(df), dtype=float)
    two_hop_deg = np.empty(len(df), dtype=float)
    hist_1hop_cnt = np.empty(len(df), dtype=float)
    hist_2hop_rate = np.empty(len(df), dtype=float)
    ring_density = np.empty(len(df), dtype=float)

    for idx, (a_node, d, p, ip) in enumerate(zip(acct_nodes, dev_arr, pay_arr, ip_arr)):
        d_node, p_node, ip_node = f"D_{d}", f"P_{p}", f"I_{ip}"
        d_deg = len(adj[d_node])
        p_deg = len(adj[p_node])
        ip_deg = len(adj[ip_node])

        dev_shared[idx] = d_deg
        pay_shared[idx] = p_deg
        ip_shared[idx] = ip_deg
        comp_sizes[idx] = comp_size_map[a_node]

        # 2-hop peer accounts sharing at least one entity (excluding self)
        peer_accts: Set[str] = set()
        for ent in (d_node, p_node, ip_node):
            peer_accts.update(adj[ent])
        peer_accts.discard(a_node)
        two_hop_deg[idx] = len(peer_accts)

        # Exclude self if self is in known_hist_fraud (leave-one-out on train!)
        self_is_known = 1 if a_node in known_hist_fraud else 0
        f_cnt = (
            max(0, entity_hist_fraud[d_node] - self_is_known)
            + max(0, entity_hist_fraud[p_node] - self_is_known)
            + max(0, entity_hist_fraud[ip_node] - self_is_known)
        )
        hist_1hop_cnt[idx] = f_cnt

        # Smoothed 2-hop neighbor fraud rate
        peer_fraud_cnt = sum(1 for nb in peer_accts if nb in known_hist_fraud)
        hist_2hop_rate[idx] = (peer_fraud_cnt + 0.05) / (len(peer_accts) + 3.0)

        # Multi-entity ring density: strong signal when BOTH device and payout are shared!
        ring_density[idx] = np.log1p(d_deg * p_deg) + 0.5 * np.log1p(comp_size_map[a_node])

    out = df.copy()
    out["device_shared_accounts"] = dev_shared
    out["payout_shared_accounts"] = pay_shared
    out["ip_shared_accounts"] = ip_shared
    out["component_size"] = comp_sizes
    out["two_hop_entity_degree"] = two_hop_deg
    out["hist_fraud_1hop_count"] = hist_1hop_cnt
    out["hist_fraud_2hop_rate"] = np.round(hist_2hop_rate, 5)
    out["ring_density_score"] = np.round(ring_density, 4)
    return out


def run_adversarial_ring_benchmark(
    n_accounts: int = 18000,
    seed: int = 42,
    fp_budget_pct: float = 1.0,
) -> RingBenchmarkResult:
    """Compare Tabular-Only vs Heterogeneous Graph-Augmented detection at fixed 1% FP cap."""
    raw = generate_adversarial_ring_network(n_accounts=n_accounts, seed=seed)
    cutoff_day = 40
    enriched = extract_heterogeneous_graph_features(raw, label_cutoff_day=cutoff_day)

    train_df = enriched[enriched["event_day"] < cutoff_day].copy()
    test_df = enriched[enriched["event_day"] >= cutoff_day].copy()

    # Tabular-Only Model
    tab_clf = HistGradientBoostingClassifier(
        max_iter=160, max_depth=5, learning_rate=0.05, min_samples_leaf=30, random_state=seed
    )
    tab_clf.fit(train_df[TABULAR_COLS].to_numpy(dtype=float), train_df["is_fraud"].to_numpy(dtype=int))
    p_tab = tab_clf.predict_proba(test_df[TABULAR_COLS].to_numpy(dtype=float))[:, 1]

    # Graph-Augmented Model (Tabular + 2-Hop Heterogeneous Entity Graph)
    full_cols = TABULAR_COLS + GRAPH_COLS
    graph_clf = HistGradientBoostingClassifier(
        max_iter=160, max_depth=5, learning_rate=0.05, min_samples_leaf=30, random_state=seed
    )
    graph_clf.fit(train_df[full_cols].to_numpy(dtype=float), train_df["is_fraud"].to_numpy(dtype=int))
    p_graph = graph_clf.predict_proba(test_df[full_cols].to_numpy(dtype=float))[:, 1]

    y_te = test_df["is_fraud"].to_numpy(dtype=int)
    amt_te = test_df["txn_amount"].to_numpy(dtype=float)
    arch_te = test_df["archetype"].to_numpy()
    legit_mask = y_te == 0

    comp_rows = []
    slice_rows = []
    for name, probs in [("Tabular_Only_GBDT", p_tab), ("Heterogeneous_Graph_GBDT", p_graph)]:
        # Set threshold strictly at `fp_budget_pct` False-Positive Rate on legitimate users
        thr = float(np.quantile(probs[legit_mask], 1.0 - fp_budget_pct / 100.0))
        flagged = probs >= thr
        tp_mask = flagged & (y_te == 1)
        fp_mask = flagged & (y_te == 0)

        fraud_recall = 100.0 * float(tp_mask.sum()) / max(int(y_te.sum()), 1)
        ring_mask = arch_te == "collusion_ring"
        solo_mask = arch_te == "solo_ato"
        ring_recall = 100.0 * float((flagged & ring_mask).sum()) / max(int(ring_mask.sum()), 1)
        solo_recall = 100.0 * float((flagged & solo_mask).sum()) / max(int(solo_mask.sum()), 1)

        # Net dollar value: blocked fraud loss saved (1.15x txn with chargeback fee) - $45 FP customer insult
        fraud_usd_saved = float((amt_te[tp_mask] * 1.15).sum())
        fp_insult_usd = float(fp_mask.sum() * 45.0)
        net_val_usd = fraud_usd_saved - fp_insult_usd

        comp_rows.append(
            {
                "model": name,
                "roc_auc": round(float(roc_auc_score(y_te, probs)), 4),
                "pr_auc": round(float(average_precision_score(y_te, probs)), 4),
                "recall_at_1pct_fpr_pct": round(fraud_recall, 2),
                "stealth_ring_recall_pct": round(ring_recall, 2),
                "solo_ato_recall_pct": round(solo_recall, 2),
                "fraud_dollars_saved_usd": round(fraud_usd_saved, 0),
                "fp_insult_cost_usd": round(fp_insult_usd, 0),
                "net_value_usd": round(net_val_usd, 0),
            }
        )
        slice_rows.append(
            {
                "model": name,
                "solo_ato_recall_pct": round(solo_recall, 2),
                "stealth_ring_recall_pct": round(ring_recall, 2),
                "overall_recall_pct": round(fraud_recall, 2),
            }
        )

    scored = test_df.copy()
    scored["score_tabular"] = np.round(p_tab, 5)
    scored["score_graph"] = np.round(p_graph, 5)
    return RingBenchmarkResult(
        accounts_df=enriched,
        comparison_table=pd.DataFrame(comp_rows),
        slice_recall_table=pd.DataFrame(slice_rows),
        test_df_scored=scored,
    )
