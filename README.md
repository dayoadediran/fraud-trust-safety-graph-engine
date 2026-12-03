# Fraud Risk, Collusion Graphs and Adaptive Friction

_Python | DuckDB SQL | Graph Risk Propagation | Positive-Unlabeled Learning | Contextual Bandits | MIT license_

Five modules covering the main fraud and Trust and Safety problems across healthcare billing and digital payments: how long it actually takes for fraud to get caught, how network relationships help an audit team find more fraud dollars within a fixed review budget, how to spot quiet collusion rings without blocking good customers, and when adaptive step-up rules pay off after fraudsters adapt.

**How to read this:** every section has a *30-second version* (plain English for anyone), a *what it means for the business* section (fraud ops, product, and risk leaders), and a *how it works* section (analysts and modelers). Code, SQL, tables, and charts are in the folders below.

**Honesty note:** this is a personal portfolio project, not employer work. I keep real public data and simulated benchmarks clearly separated:
- **Real data (Track A):** **51,101,383 real Medicare Part D prescribing rows** from 2021 and 2022 ($347.4B total drug spend) from CMS, joined by National Provider Identifier (`NPI`) to the federal **HHS OIG LEIE Exclusion List** (8,844 NPI-matched federal exclusions). To avoid any provider memorization or label leakage, models train on 2021 billing and are tested out-of-time on **completely unseen 2022 NPIs** against **future 2023 to 2026 exclusions**.
- **Simulated adversarial benchmark (Track B):** Public Medicare files do not contain device IDs, IP subnets, shared payout banks, or live MFA pass rates during an attack shift. Track B simulates 18,000 accounts with organized collusion rings and a mid-stream OTP-phishing shift to measure graph lift and bandit tradeoffs. Dollar costs ($35 to $45 customer insult, 2.2% margin, 1.15x chargeback loss) are my own labeled assumptions, so trust the rankings and tradeoffs more than exact dollars. I report mixed results plainly where a simpler rule won.

| # | Module | Question | Method | Data |
|---|---|---|---|---|
| 1 | `cms_warehouse` | How much Medicare spend happens before fraudsters are caught, and how long is the lag? | Out-of-core DuckDB SQL on Parquet | CMS Part D 2021 to 2022 (**51.10M real rows**) + HHS OIG LEIE (**real**) |
| 2 | `cms_fwa_graph` | How do we pick the top 0.25% to 5% of providers for investigators to audit? | Bipartite drug and city risk propagation + specialty peer z-scores + dollar-weighted triage | Unseen 2022 NPIs tested on 2023 to 2026 exclusions (**real**) |
| 3 | `pu_learning` | How much hidden fraud sits inside the unlabeled (`label = 0`) pool? | Elkan-Noto positive-unlabeled observability estimation | CMS Part D + OIG LEIE (**real**) |
| 4 | `adversarial_ring_graph` | How do we catch quiet collusion rings without exceeding a 1.0% false-positive cap? | 2-hop Account, Device, Payout, and IP graph vs tabular-only GBDT | Collusion ring simulator (**synthetic**, 18k accounts) |
| 5 | `contextual_bandit` | When OTP phishing weakens MFA mid-stream, should we use an online bandit or static rules? | Discounted LinUCB bandit with delayed feedback vs static 1-tier and 2-tier rules | Attack-drift simulator (**synthetic**) |

## Headline charts

<p align="center"><img src="outputs/charts/01_cms_51m_scale_and_detection_lag.png" alt="CMS 51M-row Medicare spend and OIG fraud exclusion statutes" width="760"></p>
<p align="center"><img src="outputs/charts/02_cms_graph_siu_capture_and_pu.png" alt="Out-of-time SIU fraud recall and dollar capture curves" width="760"></p>
<p align="center"><img src="outputs/charts/03_adversarial_ring_graph_vs_tabular.png" alt="Tabular vs graph recall on solo ATO and stealth collusion rings" width="760"></p>
<p align="center"><img src="outputs/charts/04_contextual_bandit_adaptive_friction.png" alt="Online LinUCB bandit vs static friction rules across attack drift" width="760"></p>

---

## 1. Real Medicare scale and detection lag (51.1M prescribing rows)
**30-second version.** Before training any model, I joined 51.1 million real 2021 to 2022 Medicare Part D prescribing rows to the federal fraud exclusion list in DuckDB to see how long bad providers keep billing before they are barred from Medicare.

**What it means for the business.**
- **Fraud labels arrive years late.** Active 2021 prescribers who were later excluded took an average of **3.31 years** to appear on the federal list (**88.1%** were excluded 2 or more years later). For 2022 prescribers, average lag was **2.76 years** (**85.3%** at 2 or more years). Any fraud team training on recent months is always working with incomplete labels.
- **Program fraud drives the largest dollar losses.** Among 2021 to 2022 prescribers excluded in 2022 or later, **242 providers** convicted of Medicare or Medicaid program fraud (`1128a1`) billed **$150.4M** before exclusion ($621.5k average per provider). Another **330 providers** excluded for license revocation (`1128b4`) billed **$90.1M**, and **109 providers** convicted of controlled-substance felonies (`1128a4`) billed **$33.0M** with the highest share of controlled drugs (**16.3%**).

| Billing Year | Provider-Drug Rows | Unique Prescribers | Total Medicare Spend | Future OIG Exclusions | Pre-Exclusion Spend | Avg Detection Lag | Caught 2+ Yrs Later |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2021 | 25,231,862 | 1,017,417 | $164.23B | 759 (7.46 bps) | $193.87M | 3.31 yrs | 88.1% |
| 2022 | 25,869,521 | 1,057,566 | $183.16B | 557 (5.27 bps) | $133.50M | 2.76 yrs | 85.3% |

**How it works.** `scripts/download_cms_data.py` converts 7.04 GB of raw CMS CSV files and `UPDATED.csv` into 744 MB of ZSTD Parquet. `sql/cms_01..03.sql` run directly in DuckDB out-of-core.

---

## 2. Picking which providers investigators should audit (graph features and dollar triage)
**30-second version.** An investigative unit cannot audit a million doctors. It might review the top 0.25% to 2% of providers. I tested a basic billing model against a graph and peer-comparison model (linking providers through shared drug baskets and local cities) and a dollar-weighted ranking on **unseen 2022 NPIs** against **future 2023 to 2026 exclusions**.

**What it means for the business.**
- **Global ROC-AUC barely moved, yet top-queue fraud catches doubled.** Adding bipartite drug risk propagation, city history, and specialty peer z-scores nudged overall ROC-AUC by only +0.001 (**0.7524** vs **0.7514** for Tabular Only). On ROC-AUC alone, the extra graph work looks pointless.
- **At realistic audit sizes, graph and peer features made a clear difference.** PR-AUC rose **33%** (**0.00415** vs **0.00313**, or **6.74x** base rate vs **5.07x**). At **1.0% audit capacity** (1,996 reviews), the graph and peer model **more than doubled fraudster recall** from **7.32% to 15.45%** (19 vs 9 future-excluded providers caught, **15.44x** lift vs **7.31x**).
- **Ranking by expected dollar exposure (`P(fraud) * sqrt(spend)`) mattered even more.** Ranking purely by fraud probability puts small-dollar providers ahead of high-billing ones. Weighting by expected dollar exposure captured **40.2% of all future-excluded Medicare spend ($17.5M) inside just the top 0.25% of audits (499 providers)**, **45.0% ($19.6M) at 1.0%**, **65.0% ($28.3M) at 2.0%**, and **74.3% ($32.3M) at 5.0%**.
- **Positive-unlabeled (PU) check:** Elkan-Noto calibration on held-out 2021 positives hit the `0.02` observability floor (0.072% observed exclusion rate vs ~3.6% implied abuse prevalence), which reflects how many questionable billers never reach a formal federal exclusion.

| Model (Unseen 2022 NPIs, 2023 to 2026 Exclusions) | Top 0.25% Lift | Top 1.0% Recall | Top 1.0% Dollars Captured | Top 2.0% Dollars Captured | Top 5.0% Dollars Captured |
|---|---:|---:|---:|---:|---:|
| Tabular Billing Only | 19.50x | 7.32% | $4.14M (9.5%) | $7.71M (17.7%) | $21.47M (49.3%) |
| **Graph + Peer-Outlier Model** | **22.76x** | **15.45%** | **$6.30M (14.5%)** | **$8.45M (19.4%)** | **$21.89M (50.3%)** |
| **Graph Expected-Dollar Triage** | 19.50x | 6.50% | **$19.61M (45.0%)** | **$28.30M (65.0%)** | **$32.34M (74.3%)** |

**How it works.** For billing year `Y`, drug fraud-affinity and `(State, City)` rates only use exclusions from years strictly before `Y` (`excl_year < Y`), propagated back to each provider weighted by claim count (`sql/cms_03_provider_graph_feature_warehouse.sql`). Train and test split by hashed NPI so zero test providers appeared in training.

**Limits.** OIG exclusions capture severe criminal and licensing cases, not civil clawbacks or routine claim denials. Dollar capture reflects total pre-exclusion Part D billing of excluded providers, not the exact portion proven fraudulent in court.

---

## 3. Catching quiet collusion rings without blocking good customers
**30-second version.** Lone account-takeover thieves move fast and look noisy, so standard tabular models catch them easily. Organized synthetic-identity and mule rings stay slow and quiet on each individual account. Linking accounts that share devices, payout banks, and IP subnets catches those rings without raising false positives on good customers.

**What it means for the business.**
- **At a strict 1.0% false-positive cap on good users:**
  - The tabular-only model caught **97.3%** of loud solo account takeover, but missed **88%** of stealth collusion rings (**12.1%** ring recall, **$102.3k** net value saved).
  - Adding 2-hop entity graph features (shared device, payout bank, and IP counts, connected cluster size, ring density, and historical neighbor fraud) lifted **stealth ring recall from 12.1% to 97.0%** at the exact same 1.0% false-positive cap, increasing net fraud value saved by **+$51.1k (+50%)** (**$153.4k** vs **$102.3k**).

| Model (1.0% False-Positive Cap) | ROC-AUC | PR-AUC | Solo ATO Recall | Stealth Ring Recall | Overall Recall | Net Value Saved |
|---|---:|---:|---:|---:|---:|---:|
| Tabular-Only GBDT | 0.8923 | 0.5720 | 97.27% | **12.05%** | 46.01% | $102,279 |
| **Entity Graph GBDT** | **0.9969** | **0.9836** | **99.09%** | **96.99%** | **97.83%** | **$153,424** |

**Limits.** Synthetic Track B simulation. Real device graphs degrade when fraudsters clear cookies or spoof browsers, so production setups need fuzzy device matching and ongoing linkage hygiene.

---

## 4. Adaptive friction with contextual bandits (and when a simpler rule wins)
**30-second version.** Fraud teams choose among three actions: **Allow**, **Step-Up MFA**, or **Hard Block**. I simulated an attack shift where OTP phishing cut MFA effectiveness from 85% down to 35% and raised fraud amounts by 1.6x, then tested an online contextual bandit (Discounted LinUCB) against static rules.

**What it means for the business.**
- **Static two-threshold MFA broke after the attack shift.** Because it kept sending compromised ring traffic to MFA after OTP phishing reduced MFA catch rates, post-drift net value dropped to **$3,365** (**$15,655** total).
- **The online bandit beat static two-threshold MFA by +$5,014.** Using a 35-step delayed feedback queue and exponential forgetting (`0.995`), LinUCB noticed falling MFA rewards and shifted risky transactions to Hard Block, earning **$7,526** post-drift (**$20,669** total, 0.93% good-customer insult).
- **Honest result against a simple hard-block cutoff:** Because the upstream graph score already separated fraud cleanly from legitimate traffic, a plain **single-threshold hard-block rule** still edged out the bandit (**$22,189** vs **$20,669**) by avoiding online exploration cost. The practical takeaway is straightforward: do not add bandit complexity when your base score is already sharp. Use bandits in wide gray-zone queues where step-up pass rates change faster than offline retraining.

---

## Main takeaways
1. **Judge fraud models on audit capacity and dollars, not global ROC-AUC.** On 51.1M real CMS rows, graph and peer features moved ROC-AUC by only +0.001 yet doubled top-1% provider recall (15.45% vs 7.32%), and dollar triage captured 40.2% of exposure in the top 0.25% of audits.
2. **Entity links catch what single-account velocity misses.** Tabular features caught 97% of solo ATO and only 12% of quiet collusion rings; 2-hop graph features brought ring recall to 97% at the same 1% false-positive cap.
3. **Account for label lag and exploration cost.** Medicare exclusion labels lag by 2.8 to 3.3 years, and online bandits only beat simple cutoffs when gray-zone friction performance drifts rapidly.

---

## Project layout and how to run

- **Short executive memo:** [docs/EXECUTIVE_RISK_MEMO.md](docs/EXECUTIVE_RISK_MEMO.md)
- **Math and technical guide:** [docs/METHODOLOGY_DEEP_DIVE.md](docs/METHODOLOGY_DEEP_DIVE.md)
- **Interactive Streamlit dashboard:** [app/dashboard.py](app/dashboard.py)
- **SQL queries:** `sql/cms_01..03.sql` (51.10M real CMS rows + OIG LEIE)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download and convert 51.1M real CMS Medicare Part D rows (2021-2022) + OIG LEIE to Parquet
python scripts/download_cms_data.py --years 2021 2022 --remove-raw-csv

# Run both tracks and generate tables and charts
python scripts/run_pipeline.py

# Run tests (3/3 passing)
pytest -v

# Open interactive dashboard
streamlit run app/dashboard.py
```
