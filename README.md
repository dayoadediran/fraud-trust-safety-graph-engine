# Fraud Risk, Collusion Graphs and First-Party Strategy Engine

This repository is split into three clearly separated tracks to cover both real government-scale fraud data and retail banking / payments decisioning:

1. **Track A (Real data, 51.1M rows):** Real **CMS Medicare Part D healthcare billing** (2021 to 2022, $347.4B in drug claims) joined to **HHS OIG LEIE federal fraud exclusions** (8,844 NPIs). This track proves data scale, graph propagation, Positive-Unlabeled (PU) learning, and dollar-weighted SIU investigator triage on real noisy records.
2. **Track B (Simulated payments sandbox, 18,000 accounts):** Models **digital payment collusion rings** (shared devices, IPs, and payout accounts) and an **online contextual bandit (LinUCB)** that chooses between frictionless approval, step-up MFA, and hard decline under mid-stream attack drift.
3. **Track C (Simulated card/banking cohort, 24,000 accounts):** Targets **first-party fraud** (credit bust-out, friendly-fraud chargeback abuse, and sleeper synthetic accounts) against realistic financially stressed honest customers, showing why legacy third-party account-takeover (ATO) rules miss first-party losses and how a **Targeted Bank Treatment Matrix** replaces blanket account closures.

---

## Track A: Real Medicare healthcare billing (51.1M rows + federal exclusions)

Real fraud labels arrive years late: across 51,101,383 Medicare billing rows, **85% to 88%** of active providers later banned by federal investigators were not caught until **2+ years later** (average lag 2.8 to 3.3 years, covering **$327.4M** in pre-exclusion spend).

Testing strictly out-of-time on **199,525 unseen 2022 providers** (predicting 2023 to 2026 exclusions):
- **Bipartite drug and peer graph features beat billing-only models (real):** ROC-AUC rose from **0.7403** to **0.7654**, and PR-AUC lift over random jumped from **5.47x** to **8.42x**.
- **Dollar-weighted SIU triage captures far more money at fixed headcount (real):** Reviewing only the top **1.0%** of providers (1,996 cases) captured **$22.98M (52.8% of at-risk dollars)** using expected-dollar triage vs **$4.66M (10.7%)** for billing-only probability ranking. At **5.0%** capacity, it captured **$34.91M (80.2%)**.
- **Hidden fraud estimate (real, Elkan-Noto PU learning):** Because federal exclusions only catch a small slice of active abuse (estimated observability `c_hat = 0.02`), observed 0.07% exclusion rates imply **~3.58%** underlying improper billing prevalence.

<p align="center"><img src="outputs/charts/01_cms_51m_scale_and_detection_lag.png" alt="51.1M real CMS Medicare Part D scale and OIG detection lag" width="740"></p>
<p align="center"><img src="outputs/charts/02_cms_graph_siu_capture_and_pu.png" alt="Real out-of-time SIU capture curves and dollar triage" width="740"></p>

---

## Track B: Simulated payments collusion rings & adaptive friction

Because public datasets cannot expose private device/IP graphs or live checkout MFA responses, Track B tests two payments controls in a labeled **18,000-account simulation** under a strict **1.0% false-positive customer-insult cap**:
- **Stealth collusion rings (simulated):** Individual ring accounts look clean on tabular velocity features alone, so tabular GBDT caught only **12.1%** of ring accounts (**0.8923** AUC, **$102.3k** net value). Adding heterogeneous Account-Device-IP-Payout graph features raised stealth ring recall to **97.0%** (**0.9969** AUC, **$153.4k** net value).
- **Adaptive checkout friction (simulated):** Comparing static single-threshold blocking, static MFA, and an online Discounted LinUCB contextual bandit under a mid-stream OTP-phishing shift showed an honest tradeoff: static hard blocking earned slightly more net value ($22.2k vs $20.7k for the bandit) when fraud was sharp, while LinUCB clearly beat static MFA ($20.7k vs $15.7k) by routing 6.8% of borderline transactions to step-up checks instead of losing revenue.

<p align="center"><img src="outputs/charts/03_adversarial_ring_graph_vs_tabular.png" alt="Simulated collusion ring graph vs tabular detection" width="740"></p>
<p align="center"><img src="outputs/charts/04_contextual_bandit_adaptive_friction.png" alt="Simulated online contextual bandit vs static friction thresholds" width="740"></p>

---

## Track C: First-party fraud, credit bust-out & friendly fraud (simulated bank cohort)

In **third-party fraud (ATO)**, a thief uses a new device or strange location. In **first-party fraud**, the genuine cardholder (or an aged synthetic identity) uses their **own phone, home IP, and passes MFA**. I built this **24,000-account simulated card cohort** (with deliberate overlap from financially stressed honest customers and frequent online shoppers) specifically to demonstrate **why device/IP ATO rules miss first-party fraud by design**, not as a performance claim on real bank records:

| Model (Simulated OOT, 1.0% FP Cap, Flat $85 FP Cost / 75% Recovery) | Third-Party ATO Recall | Credit Bust-Out Recall | Friendly Fraud Recall | Sleeper Synthetic Recall | Flat-Action Net Value |
|---|---:|---:|---:|---:|---:|
| Legacy Third-Party ATO Model | **83.3%** | 0.0% | 0.0% | 0.0% | $86.2k |
| **Unified First + Third Party Strategy** | 64.4% | **90.9%** | **46.2%** | **80.0%** | **$555.1k** |

- **Why the targeted queues below sum to $597.1k vs $555.1k above:** The table above applies one flat cost/recovery rule ($85 FP cost, 75% recovery) to compare the two scores apples-to-apples (**$555.1k**). Routing each flagged account to the right bank control lowers false-positive cost ($18 for dispute representment, $45 for a temporary ACH hold) and improves bust-out recovery (82%), adding **+$41.9k** to reach **$597.1k** combined:
  - **Credit Freeze & ACH Float Hold (Bust-Out):** 84 routed (81 TP / 3 FP, $45 FP cost), delivering **$478.5k net saved**.
  - **Hard Decline & Card Reissue (ATO):** 116 routed (63 TP / 53 FP, $135 FP cost), delivering **$91.8k net saved**.
  - **Automated Dispute Representment (Friendly Fraud):** 72 routed (34 TP / 38 FP, $18 FP cost using matched-device evidence), delivering **$26.8k net saved**.
- **Real-world strategy nuance:** Friendly-fraud recall stays modest (**46.2%**) because honest heavy shoppers also dispute orders from home devices, and crowding ATO and bust-out into one shared 1% queue slightly trims ATO recall (83.3% to 64.4%), showing why banks run separate queues by typology.

<p align="center"><img src="outputs/charts/05_first_party_bustout_and_friendly_fraud.png" alt="Simulated first-party bust-out and friendly fraud recall and bank treatment matrix" width="740"></p>

---

## Plain-English glossary
- **First-party vs third-party fraud:** Third-party means a thief stole your card/login; first-party means the account holder themselves busts out a credit line (maxing spend + bouncing ACH payments) or abuses chargebacks ("friendly fraud").
- **PU (Positive-Unlabeled) learning:** Modeling when confirmed fraudsters are labeled, but "unlabeled" accounts still contain uncaught fraud.
- **SIU triage:** Ranking alerts by expected dollar loss (`probability x dollars at risk`) instead of raw probability when investigator headcount is fixed.
- **Contextual bandit (LinUCB):** An algorithm that learns online which action (allow, MFA challenge, block) maximizes net dollars as attacker tactics change.

## Docs and quick start
- Executive memo: [docs/EXECUTIVE_RISK_MEMO.md](docs/EXECUTIVE_RISK_MEMO.md) | Deep dive: [docs/METHODOLOGY_DEEP_DIVE.md](docs/METHODOLOGY_DEEP_DIVE.md)
- Streamlit app: [app/dashboard.py](app/dashboard.py) | SQL: `sql/cms_01..03.sql`

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_cms_data.py    # 51.1M real CMS rows + OIG LEIE
python scripts/run_pipeline.py         # Tracks A, B, and C + charts
pytest -v
```

*Author: Adedayo Adediran ([github.com/dayoadediran](https://github.com/dayoadediran)) | MIT License*
