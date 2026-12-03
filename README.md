# Fraud Risk, Collusion Graphs and First-Party Strategy Engine

## Background
Catching fraud in real life is much harder than scoring a clean textbook dataset. Fraud strategy teams at banks, insurers, and payment companies constantly face four practical realities:
- **Delayed labels:** Fraudsters are often not caught until years after the abuse occurs, so many "unlabeled" accounts in today's database are actually uncaught fraud.
- **Fixed investigator capacity:** Human review teams can only audit a small slice of alerts each week, so catching high-dollar abuse matters far more than chasing tiny cases.
- **Hidden fraud rings:** Organized groups spread activity across many accounts that look normal individually, hiding the link inside shared phones, IP addresses, or payout bank accounts.
- **First-party fraud:** Traditional fraud rules hunt for stolen cards or logins (**third-party Account Takeover / ATO**). In **first-party fraud**, the real account holder (or a carefully aged fake identity) uses their own phone, passes security checks, and either maxes out and abandons a credit line (**bust-out**) or files repeated false chargebacks (**friendly fraud**).

Throughout this project, model decisions are judged on **net value**: `fraud dollars prevented minus manual review or challenge costs minus customer-annoyance cost when legitimate users are wrongly blocked`.

## Objective
This project builds and tests fraud defenses across three clearly separated tracks:
1. Measure real fraud detection lag and test whether shared network features plus dollar-weighted investigator queues capture more money on real government-scale billing data.
2. Illustrate how linking shared devices, IPs, and payout accounts uncovers stealth payment rings, and how an adaptive security algorithm balances fraud losses against customer friction.
3. Demonstrate why legacy stolen-card ATO rules miss first-party bust-out and friendly fraud, and compare blanket account closures against targeted bank controls.

## Data used (real vs simulated)
- **Track A (Real public data, 51.1M rows):** **51,101,383 real CMS Medicare Part D healthcare billing rows** (2021 to 2022, $347.4B in drug claims) joined to **HHS OIG federal fraud exclusions** (8,844 banned providers). This track proves data scale, network scoring, uncaught-fraud estimation, and investigator triage on noisy real records.
- **Track B (Simulated payments sandbox, 18,000 accounts):** Because public datasets never expose private phone IDs, IP logs, or live checkout challenges, this separate simulation models payment collusion rings and adaptive checkout friction.
- **Track C (Simulated card/banking cohort, 24,000 accounts):** A controlled retail-card simulation built specifically to show why device/IP ATO rules miss first-party bust-out and friendly fraud, and why targeted bank actions save more net value.

## Steps taken
1. **Built a DuckDB SQL pipeline on 51.1M real billing rows:** Aggregated 2021 and 2022 Medicare drug claims, joined them to federal exclusion dates, and measured how many years passed between active billing and exclusion.
2. **Tested network scoring and dollar-weighted queues on unseen 2022 providers (real):** Trained on 2021 providers and evaluated strictly on **199,525 unseen 2022 providers** predicting future 2023 to 2026 exclusions.
3. **Estimated hidden uncaught fraud (real):** Applied **Positive-Unlabeled (PU) learning** (a method for data where confirmed fraud is labeled, while unlabeled accounts still contain uncaught abuse).
4. **Simulated stealth payment rings and adaptive security checks (Track B):** Linked accounts, devices, IPs, and payout accounts, capped legitimate customer false declines at 1.0%, and tested a self-adjusting **contextual bandit** against fixed security rules during a mid-stream attack shift.
5. **Simulated first-party bust-out and friendly fraud with honest-customer overlap (Track C):** Mixed financially stressed honest borrowers and frequent online shoppers alongside bust-out, synthetic identity, and friendly-fraud accounts to test a unified model and a 3-way bank action matrix.

---

## Key findings

### Track A: 51.1M real Medicare billing rows + federal fraud exclusions
- **Most fraudsters bill for years before getting caught (real):** Across 51.1 million rows, **85% to 88%** of active providers later banned by federal investigators were not excluded until **2+ years later** (average lag **2.8 to 3.3 years**, spanning **$327.4M** in pre-exclusion spend).
- **Shared drug and region networks improved risk ranking on unseen 2022 providers (real):** Linking providers through shared prescribing patterns raised **ROC-AUC** (overall ranking score, 0.50 = random, 1.00 = perfect) from **0.7403** to **0.7654**, and raised **Precision-Recall lift** (improvement over random guessing on rare events) from **5.47x** to **8.42x**.
- **Ranking by expected dollar loss caught far more money at fixed investigator headcount (real):** A **Special Investigations Unit (SIU, human fraud investigators)** reviewing only the top **1.0%** of providers (1,996 cases) captured **$22.98M (52.8% of at-risk dollars)** using `fraud probability x dollars billed`, compared to **$4.66M (10.7%)** using billing-only probability. At **5.0%** capacity, expected-dollar ranking captured **$34.91M (80.2%)**.
- **Hidden fraud estimate (real):** PU learning estimated that federal exclusions catch roughly 2% of active abuse (`c_hat = 0.02`), implying that an observed 0.07% exclusion rate reflects roughly **3.58%** underlying improper billing.

<p align="center"><img src="outputs/charts/01_cms_51m_scale_and_detection_lag.png" alt="51.1M real CMS Medicare Part D scale and OIG detection lag" width="740"></p>
<p align="center"><img src="outputs/charts/02_cms_graph_siu_capture_and_pu.png" alt="Real out-of-time SIU capture curves and dollar triage" width="740"></p>

### Track B: Simulated payments collusion rings & adaptive checkout checks
Evaluated on **18,000 simulated payment accounts** while keeping legitimate customer false declines capped at **1.0%**:
- **Catching stealth rings (simulated):** A standard table-based model caught only **12.1%** of ring accounts (**0.8923** AUC, **$102.3k** net value), whereas adding shared device/IP/payout network features raised ring recall to **97.0%** (**0.9969** AUC, **$153.4k** net value). *Note: that 97% jump is by construction of the simulation (ring accounts were deliberately built to look normal individually while sharing devices/payouts), meant to illustrate why graph links matter rather than claim a guaranteed real-world score.*
- **Adaptive checkout security checks (simulated):** Comparing fixed thresholds against an online **contextual bandit** (an algorithm that learns in real time whether to `Allow`, trigger a **Multi-Factor Authentication / MFA** text or biometric challenge, or `Block`) during a mid-stream phishing wave showed a realistic tradeoff: a simple hard block earned slightly higher total net value ($22.2k vs $20.7k) when attacks were sharp, while the bandit clearly beat a fixed MFA rule ($20.7k vs $15.7k) by selectively challenging 6.8% of borderline payments.

<p align="center"><img src="outputs/charts/03_adversarial_ring_graph_vs_tabular.png" alt="Simulated collusion ring graph vs tabular detection" width="740"></p>
<p align="center"><img src="outputs/charts/04_contextual_bandit_adaptive_friction.png" alt="Simulated online contextual bandit vs static friction thresholds" width="740"></p>

### Track C: First-party bust-out and friendly fraud (simulated 24k card accounts)
In **third-party Account Takeover (ATO)**, a thief uses an unknown phone or distant location. In **first-party fraud**, the real cardholder (or an aged **synthetic identity**, a fabricated profile seasoned over months of small clean payments) uses their own phone and passes MFA. I built this simulation specifically to show why device/IP ATO rules miss first-party fraud by design (not as a performance claim on real bank records), while mixing in financially stressed honest borrowers and frequent online shoppers for realistic overlap.

*Table comparison uses one uniform baseline rule across both models (assuming every false alarm costs $85 in customer annoyance/support and every caught fraud stops 75% of exposure) at a 1.0% false-positive cap:*

| Model (Simulated Future Cohort, Uniform Baseline Rule) | Third-Party ATO Recall | Credit Bust-Out Recall | Friendly Fraud Recall | Sleeper Synthetic Recall | Baseline Net Value |
|---|---:|---:|---:|---:|---:|
| Legacy Third-Party ATO Model | **83.3%** | 0.0% | 0.0% | 0.0% | $86.2k |
| **Unified First + Third Party Strategy** | 64.4% | **90.9%** | **46.2%** | **80.0%** | **$555.1k** |

- **Why the targeted actions below sum to $597.1k vs $555.1k above:** Instead of applying one flat $85 / 75% rule to every alert (**$555.1k**), routing each flagged account to the bank control built for that fraud type lowers false-alarm costs and improves recovery (adding **+$41.9k** to reach **$597.1k** combined):
  - **Credit Bust-Out** (rapid credit-line max-out + **NSF / Non-Sufficient Funds** bounced bank payments cycled to artificially reopen spending limits + cash-equivalent spikes): routed to **Credit Freeze & ACH Float Hold** (temporarily delaying available credit on incoming bank transfers until the payment clears; 84 accounts, 81 true fraud / 3 false alarms, $45 FP cost, 82% recovery = **$478.5k net**).
  - **Third-Party ATO:** routed to **Hard Decline & Card Reissue** (116 accounts, 63 true fraud / 53 false alarms, $135 FP cost = **$91.8k net**).
  - **Friendly Fraud** (genuine cardholders filing repeated disputes from their own device): routed to **Automated Dispute Representment** (formally challenging bogus chargebacks with the card network using matching device ID and prior delivery evidence; 72 accounts, 34 true fraud / 38 false alarms, $18 FP cost = **$26.8k net**).
- **Practical takeaway:** Friendly-fraud recall stays modest (**46.2%**) because honest heavy shoppers also dispute orders from home devices, and cramming ATO and bust-out into one shared 1% alert queue trimmed ATO recall from 83.3% down to 64.4%, showing why banks separate first-party and third-party queues.

<p align="center"><img src="outputs/charts/05_first_party_bustout_and_friendly_fraud.png" alt="Simulated first-party bust-out and friendly fraud recall and bank treatment matrix" width="740"></p>

---

## Deeper docs and how to run

- Executive memo: [docs/EXECUTIVE_RISK_MEMO.md](docs/EXECUTIVE_RISK_MEMO.md) | Technical walkthrough: [docs/METHODOLOGY_DEEP_DIVE.md](docs/METHODOLOGY_DEEP_DIVE.md)
- Interactive dashboard: [app/dashboard.py](app/dashboard.py) | DuckDB SQL: `sql/cms_01..03.sql`

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_cms_data.py    # 51.1M real CMS rows + OIG LEIE
python scripts/run_pipeline.py         # Tracks A, B, and C + charts
pytest -v
```

*Personal portfolio project by Adedayo Adediran ([github.com/dayoadediran](https://github.com/dayoadediran)) | MIT License*
