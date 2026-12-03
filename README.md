# Fraud Risk, Collusion Graphs and First-Party Strategy Engine

## Background
Catching fraud in real life is much harder than scoring a clean textbook dataset. Fraud teams at banks, insurers, and payment companies constantly run into four tough problems:
- **Delayed labels:** Fraudsters are often not caught until years after the bad activity happens, so many "clean" accounts in today's database are actually uncaught fraud.
- **Fixed investigator headcount:** Human fraud teams can only review a small fraction of alerts each week, so catching high-dollar cases matters much more than chasing tiny ones.
- **Hidden fraud rings:** Organized groups split activity across many accounts that look normal individually, hiding the connection inside shared phones, IP addresses, or bank payout accounts.
- **First-party fraud:** Traditional fraud rules look for stolen cards or logins (**third-party fraud**). In **first-party fraud**, the real account holder (or a carefully aged fake identity) uses their own phone, passes security checks, and either maxes out and abandons a credit line (**bust-out**) or files repeated false disputes (**friendly fraud**).

## Objective
This project builds and tests practical fraud defenses across three clearly separated tracks:
1. Measure how long real fraud goes undetected and whether network features + dollar-weighted review queues catch more money on real government-scale billing data.
2. Show how linking shared devices and payout accounts catches stealth payment rings, and how an online decision algorithm balances fraud losses against customer inconvenience.
3. Demonstrate why legacy stolen-card rules miss first-party bust-out and friendly fraud, and compare blanket account closures against targeted bank actions.

## Data used (real vs simulated)
- **Track A (Real public data, 51.1M rows):** **51,101,383 real CMS Medicare Part D healthcare billing rows** (2021 to 2022, $347.4B in drug claims) joined to **HHS OIG federal fraud exclusions** (8,844 banned providers). This track proves data scale, network scoring, uncaught-fraud estimation, and investigator queue sizing on noisy real records.
- **Track B (Simulated payments sandbox, 18,000 accounts):** Because public datasets never expose private phone IDs, IP logs, or live checkout security challenges, this separate simulation models payment collusion rings and adaptive checkout friction.
- **Track C (Simulated card/banking cohort, 24,000 accounts):** A controlled retail-card simulation built specifically to show why stolen-account rules miss first-party bust-out and friendly fraud, and how targeted controls save more money.

## Steps taken
1. **Built an out-of-core SQL pipeline on 51.1M real billing rows:** Aggregated 2021 and 2022 Medicare drug claims in DuckDB SQL, joined them to federal exclusion dates, and measured how many years passed between active billing and getting caught.
2. **Tested network scoring and dollar-weighted review queues on unseen future providers (real):** Trained on 2021 providers and tested strictly on **199,525 unseen 2022 providers** predicting future 2023 to 2026 exclusions, comparing billing-only features against shared drug/region network features and dollar-weighted ranking.
3. **Estimated hidden uncaught fraud (real):** Used **Positive-Unlabeled (PU) learning** (a method for data where confirmed fraud is labeled, but "unlabeled" accounts still hide uncaught fraud) to estimate true underlying improper billing.
4. **Simulated stealth payment rings and adaptive security checks (Track B):** Built a network linking accounts, devices, IPs, and payout accounts, capped legitimate customer false declines at 1.0%, and compared static security rules against a self-adjusting **contextual bandit** algorithm during an attack shift.
5. **Simulated first-party bust-out and friendly fraud with realistic overlap (Track C):** Mixed honest financially stressed borrowers and frequent online shoppers alongside bust-out, synthetic identity, and friendly-fraud accounts to test a unified model and a 3-way bank action matrix.

---

## Key findings

### Track A: 51.1M real Medicare billing rows + federal fraud exclusions
- **Most fraudsters bill for years before getting caught (real):** Across 51.1 million rows, **85% to 88%** of active providers later banned by federal investigators were not excluded until **2+ years later** (average delay **2.8 to 3.3 years**, covering **$327.4M** in pre-exclusion spend).
- **Shared drug and region networks improved risk ranking on unseen 2022 providers (real):** Linking providers through shared prescribing networks raised **ROC-AUC** (overall ranking score, 0.50 = random, 1.00 = perfect) from **0.7403** to **0.7654**, and raised **Precision-Recall lift** (how much better the model is than random guessing on rare events) from **5.47x** to **8.42x**.
- **Ranking by expected dollar loss caught far more money with the same investigator team (real):** A **Special Investigations Unit (SIU, human fraud investigators)** reviewing only the top **1.0%** of providers (1,996 cases) captured **$22.98M (52.8% of at-risk dollars)** when ranking by `fraud probability x dollars billed`, compared to **$4.66M (10.7%)** using billing-only probability. At **5.0%** capacity, expected-dollar ranking captured **$34.91M (80.2%)**.
- **Hidden fraud estimate (real):** PU learning estimated that federal exclusions only catch about 2% of active abuse (`c_hat = 0.02`), implying that an observed 0.07% exclusion rate reflects roughly **3.58%** underlying improper billing.

<p align="center"><img src="outputs/charts/01_cms_51m_scale_and_detection_lag.png" alt="51.1M real CMS Medicare Part D scale and OIG detection lag" width="740"></p>
<p align="center"><img src="outputs/charts/02_cms_graph_siu_capture_and_pu.png" alt="Real out-of-time SIU capture curves and dollar triage" width="740"></p>

### Track B: Simulated payments collusion rings & adaptive checkout checks
Evaluated on **18,000 simulated payment accounts** while keeping legitimate customer false declines capped at **1.0%**:
- **Catching stealth rings (simulated):** Because each ring account looks normal on its own, a standard table-based model caught only **12.1%** of ring accounts (**0.8923** AUC, **$102.3k** net value saved after customer-insult penalties). Adding network counts (shared phones, IPs, and payout accounts) raised ring recall to **97.0%** (**0.9969** AUC, **$153.4k** net value).
- **Adaptive checkout security checks (simulated):** Comparing static rules against an online **contextual bandit** (an algorithm that learns in real time whether to `Allow`, send a **Multi-Factor Authentication / MFA** text or biometric challenge, or `Block`) during a mid-stream phishing wave showed a realistic tradeoff: a simple hard block earned slightly higher total net value ($22.2k vs $20.7k) when attacks were clear-cut, while the bandit clearly beat a fixed MFA rule ($20.7k vs $15.7k) by selectively challenging 6.8% of borderline payments.

<p align="center"><img src="outputs/charts/03_adversarial_ring_graph_vs_tabular.png" alt="Simulated collusion ring graph vs tabular detection" width="740"></p>
<p align="center"><img src="outputs/charts/04_contextual_bandit_adaptive_friction.png" alt="Simulated online contextual bandit vs static friction thresholds" width="740"></p>

### Track C: First-party bust-out and friendly fraud (simulated 24k card accounts)
In **third-party Account Takeover (ATO)**, a thief uses an unknown phone or distant location. In **first-party fraud**, the real cardholder (or an aged **synthetic identity**, a fabricated profile seasoned over months of small payments) uses their own phone and passes MFA. This simulation was built specifically to show why device/IP ATO rules miss first-party fraud by design, while including financially stressed honest borrowers and frequent online shoppers so separation stays realistic:

| Model (Simulated Future Cohort, 1.0% False-Positive Cap, Flat $85 FP Cost / 75% Recovery) | Third-Party ATO Recall | Credit Bust-Out Recall | Friendly Fraud Recall | Sleeper Synthetic Recall | Flat-Action Net Value |
|---|---:|---:|---:|---:|---:|
| Legacy Third-Party ATO Model | **83.3%** | 0.0% | 0.0% | 0.0% | $86.2k |
| **Unified First + Third Party Strategy** | 64.4% | **90.9%** | **46.2%** | **80.0%** | **$555.1k** |

- **Why the targeted actions below total $597.1k vs $555.1k above:** The table above applies one flat cost rule ($85 customer-insult cost, 75% loss recovery) to compare both scores fairly (**$555.1k**). Matching each fraud type to the right bank response lowers false-alarm costs and improves recovery (adding **+$41.9k** to reach **$597.1k** combined):
  - **Credit Bust-Out** (rapid credit-line max-out + bounced **NSF/ACH payment cycling** to free up spending room + cash-equivalent spikes): routed to **Credit Freeze & ACH Float Hold** (84 accounts, 81 true fraud / 3 false alarms, $45 FP cost, 82% recovery = **$478.5k net**).
  - **Third-Party ATO:** routed to **Hard Decline & Card Reissue** (116 accounts, 63 true fraud / 53 false alarms, $135 FP cost = **$91.8k net**).
  - **Friendly Fraud** (repeated disputes from the customer's own device): routed to **Automated Dispute Representment** using matched-device evidence (72 accounts, 34 true fraud / 38 false alarms, $18 FP cost = **$26.8k net**).
- **Practical takeaway:** Friendly-fraud recall stays modest (**46.2%**) because honest heavy shoppers also file disputes from home devices, and mixing ATO and bust-out into one shared 1% alert queue trimmed ATO recall from 83.3% down to 64.4%, showing why banks run separate queues by fraud type.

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
