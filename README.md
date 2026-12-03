# Fraud Risk, Collusion Graphs and First-Party Strategy Engine

Fraud detection in production is rarely about squeezing one extra point of accuracy out of a clean textbook dataset. Real fraud teams deal with three messy realities: confirmed fraud labels often arrive years late, organized fraud rings hide behind clean individual accounts connected by shared devices or payout links, and **first-party fraud** (where the real account holder abuses their own credit line or files false chargebacks) walks straight past normal stolen-card rules.

To cover both real government-scale records and banking/payments decisioning honestly, this repository separates real public data from controlled simulations into three clear tracks:
- **Track A (Real data, 51.1M rows):** Real **CMS Medicare Part D healthcare billing** (2021 to 2022, $347.4B in drug claims) joined to **HHS OIG LEIE federal fraud exclusions** (8,844 banned providers). This track proves data engineering scale, bipartite graph scoring, Positive-Unlabeled (PU) learning, and dollar-weighted investigator triage on real noisy records.
- **Track B (Simulated payments sandbox, 18,000 accounts):** Models digital payment collusion rings (shared devices, IPs, and payout accounts) and an online adaptive friction policy under mid-stream attack drift.
- **Track C (Simulated card/banking cohort, 24,000 accounts):** Built to show why traditional third-party **Account Takeover (ATO, a thief stealing someone else's login or card)** rules miss first-party credit bust-out and friendly fraud, and how targeted bank actions outperform blanket account closures.

---

## Track A: 51.1M real Medicare billing rows + federal fraud exclusions

Federal healthcare billing is a strong public proxy for real-world fraud detection because it has tens of millions of transactions, extreme class imbalance (under 0.1% confirmed exclusions per year), and massive label delay. Across **51,101,383 Medicare Part D rows**, **85% to 88%** of active prescribers later banned by federal investigators were not caught until **2+ years later** (average lag **2.8 to 3.3 years**, spanning **$327.4M** in pre-exclusion drug spend).

To avoid any data leakage, I trained on 2021 providers and tested **strictly out-of-time on 199,525 completely unseen 2022 providers** predicting future 2023 to 2026 federal exclusions:
- **Connecting providers through shared drug and geographic networks helped rank riskier cases higher (real):** Instead of scoring each prescriber in isolation, I built a **bipartite graph** (a two-sided network linking providers to the drugs they prescribe and peer regions) to pass historical exclusion risk to providers with unusual shared prescribing patterns. Ranking **ROC-AUC** rose from **0.7403** (billing features only) to **0.7654**, and **Precision-Recall AUC lift** (how much better the model is than random guessing on rare events) jumped from **5.47x** to **8.42x**.
- **Ranking by expected dollar loss beats raw probability when investigator seats are fixed (real):** A **Special Investigations Unit (SIU, human fraud investigators)** can only audit a small fraction of accounts each month. Ranking alerts by `fraud probability x dollars billed` instead of probability alone captured **$22.98M (52.8% of at-risk dollars)** while reviewing just **1.0%** of providers (1,996 cases), compared to **$4.66M (10.7%)** for billing-only probability ranking. At **5.0%** review capacity, expected-dollar triage captured **$34.91M (80.2%)**.
- **Estimating hidden uncaught fraud with PU learning (real):** Because OIG exclusions only catch a small fraction of active abuse, every "unlabeled" provider is not necessarily clean. **Positive-Unlabeled (PU) learning** (Elkan-Noto calibration) estimates what share of true fraud actually gets caught (`c_hat = 0.02`), implying that an observed 0.07% exclusion rate reflects roughly **3.58%** underlying improper billing prevalence.

<p align="center"><img src="outputs/charts/01_cms_51m_scale_and_detection_lag.png" alt="51.1M real CMS Medicare Part D scale and OIG detection lag" width="740"></p>
<p align="center"><img src="outputs/charts/02_cms_graph_siu_capture_and_pu.png" alt="Real out-of-time SIU capture curves and dollar triage" width="740"></p>

---

## Track B: Simulated payments collusion rings & adaptive checkout friction

Public datasets never include private device fingerprints, IP addresses, or live checkout **Multi-Factor Authentication (MFA, like SMS or biometric challenges)** logs. Track B simulates an **18,000-account digital payments environment** under a strict **1.0% false-positive cap** (limiting how often legitimate customers get falsely declined):

- **Catching stealth collusion rings (simulated):** Organized rings deliberately keep each individual account's transaction speed and dollar amount looking normal, so a standard tabular gradient-boosted tree caught only **12.1%** of ring accounts (**0.8923** AUC, **$102.3k** net value saved after customer-insult costs). Adding **heterogeneous graph features** (counting shared devices, IPs, and payout accounts across 1-hop and 2-hop neighbors) raised ring recall to **97.0%** (**0.9969** AUC, **$153.4k** net value).
- **Balancing fraud loss against customer friction with a contextual bandit (simulated):** Instead of hard-coding static decline thresholds, a **contextual bandit (Discounted LinUCB)** learns online from live outcomes which action (`Allow`, `Step-Up MFA`, or `Hard Block`) earns the highest net dollars as attackers shift tactics mid-stream (for example, launching an OTP-phishing wave). The result highlights an honest operational tradeoff: when attacks were sharp, a simple static hard block earned slightly higher total net value ($22.2k vs $20.7k for the bandit), while LinUCB clearly outperformed a static two-threshold MFA rule ($20.7k vs $15.7k) by selectively challenging 6.8% of borderline payments rather than letting fraud pass or insulting good users.

<p align="center"><img src="outputs/charts/03_adversarial_ring_graph_vs_tabular.png" alt="Simulated collusion ring graph vs tabular detection" width="740"></p>
<p align="center"><img src="outputs/charts/04_contextual_bandit_adaptive_friction.png" alt="Simulated online contextual bandit vs static friction thresholds" width="740"></p>

---

## Track C: First-party fraud, credit bust-out & friendly fraud (simulated bank cohort)

In third-party ATO fraud, a thief shows up on an unfamiliar phone or distant IP address. In **first-party fraud**, the genuine customer (or an aged **synthetic identity**, a fabricated profile seasoned over months of small clean payments) logs in from their **own phone, home IP, and passes MFA**.

I built this **24,000-account simulated card cohort** specifically to demonstrate **why device/IP ATO rules miss first-party fraud by design**, not as a claim about real bank production scores. To keep the problem realistic, the cohort includes two hard-negative groups that look deceptively risky: financially stressed honest borrowers (who legitimately spike credit utilization and occasionally bounce payments) and heavy online shoppers (who legitimately file occasional merchant disputes):

| Model (Simulated OOT, 1.0% FP Cap, Flat $85 FP Cost / 75% Recovery) | Third-Party ATO Recall | Credit Bust-Out Recall | Friendly Fraud Recall | Sleeper Synthetic Recall | Flat-Action Net Value |
|---|---:|---:|---:|---:|---:|
| Legacy Third-Party ATO Model | **83.3%** | 0.0% | 0.0% | 0.0% | $86.2k |
| **Unified First + Third Party Strategy** | 64.4% | **90.9%** | **46.2%** | **80.0%** | **$555.1k** |

Two practical banking lessons stand out from the cohort:
- **Different fraud types need different controls, not blanket account closures.** The table above uses one flat assumption ($85 false-positive cost, 75% loss recovery) so both scores are compared apples-to-apples (**$555.1k**). Routing each flagged account into a **Targeted Bank Treatment Matrix** cuts customer-insult costs and improves recovery (adding **+$41.9k** to reach **$597.1k** combined):
  - **Credit Bust-Out** (sudden credit utilization jump + **NSF/returned ACH payment cycling**, where a fraudster bounces payments to artificially free up spending room + cash-equivalent spikes): routed to **Credit Freeze & ACH Float Hold** (84 accounts, 81 TP / 3 FP, $45 FP cost, 82% recovery = **$478.5k net**).
  - **Third-Party ATO:** routed to **Hard Decline & Card Reissue** (116 accounts, 63 TP / 53 FP, $135 FP cost = **$91.8k net**).
  - **Friendly Fraud** (genuine cardholder filing repeated chargebacks from their own home device): routed to **Automated Dispute Representment** using matched-device evidence (72 accounts, 34 TP / 38 FP, $18 FP cost = **$26.8k net**).
- **Why banks separate first-party and third-party alert queues.** Friendly-fraud recall sits at a modest **46.2%** because legitimate heavy online shoppers also dispute orders from home devices, and cramming ATO and bust-out into one shared 1% false-positive budget trimmed ATO recall from 83.3% down to 64.4%.

<p align="center"><img src="outputs/charts/05_first_party_bustout_and_friendly_fraud.png" alt="Simulated first-party bust-out and friendly fraud recall and bank treatment matrix" width="740"></p>

---

## Deeper docs and how to run

- Executive memo: [docs/EXECUTIVE_RISK_MEMO.md](docs/EXECUTIVE_RISK_MEMO.md) | Technical walkthrough: [docs/METHODOLOGY_DEEP_DIVE.md](docs/METHODOLOGY_DEEP_DIVE.md)
- Interactive dashboard: [app/dashboard.py](app/dashboard.py) | DuckDB SQL warehouse: `sql/cms_01..03.sql`

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_cms_data.py    # 51.1M real CMS rows + OIG LEIE
python scripts/run_pipeline.py         # Tracks A, B, and C + charts
pytest -v
```

*Personal portfolio project by Adedayo Adediran ([github.com/dayoadediran](https://github.com/dayoadediran)) | MIT License*
