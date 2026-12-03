# Fraud Risk, Collusion Graphs & Adaptive Friction Engine

_Python | DuckDB SQL | Heterogeneous Graph Risk Propagation | Positive-Unlabeled Learning | Discounted LinUCB Bandits | MIT license_

Standard transaction-fraud classifiers catch loud, isolated thieves well—and quietly miss organized collusion rings, long-lag healthcare fraudsters, and adversaries who adapt after you deploy MFA. This repo builds an end-to-end Fraud Risk and Trust & Safety decision stack bridging **Healthcare FWA** (on **51.1 million real Medicare Part D records** joined to federal OIG fraud exclusions) and **Payments / Platform Trust & Safety** (heterogeneous entity collusion rings and online adaptive friction under attack drift).

**Read this first.** This is a personal portfolio project, not employer work. I keep real data and synthetic counterfactuals strictly separated:
- **Track A (real data):** **51,101,383 real prescribing records** across 2021–2022 from the official **CMS Medicare Part D Prescribers (by Provider and Drug)** public files ($347.4B total drug spend), joined by National Provider Identifier (`NPI`) to the federal **HHS OIG LEIE Exclusion List** (8,844 NPI-matched federal exclusions). To prevent memorization or label leakage, all models train on 2021 billing and are tested Out-of-Time on **completely unseen 2022 NPIs** against **future 2023–2026 federal exclusions**.
- **Track B (synthetic adversarial benchmark):** Public healthcare files do not expose device fingerprints, IP subnets, payout bank linkages, or counterfactual MFA abandonment under live attack shifts. Track B simulates 18,000 accounts with stealth collusion rings and a mid-stream OTP-phishing shift to measure graph vs. tabular lift and online bandit tradeoffs honestly. Cost assumptions ($45–$35 customer insult, 2.2% margin, 1.15x chargeback loss) are my own labeled assumptions; trust policy rankings and tradeoffs more than exact dollar totals. I report mixed and negative results as they came out.

| # | Module | Fraud / Trust & Safety Problem | Methods | Data |
|---|---|---|---|---|
| 1 | `cms_warehouse` | Real-world fraud scale, federal exclusion statutes & multi-year detection lag | Out-of-core DuckDB SQL over ZSTD Parquet | CMS Part D 2021–2022 (**51.10M real rows**) + HHS OIG LEIE (**real**) |
| 2 | `cms_fwa_graph` | Prospective healthcare FWA under fixed Special Investigations Unit (SIU) review capacity | 51M-edge bipartite drug/geo historical risk propagation + specialty peer z-scores + dollar triage | Unseen-NPI Out-of-Time 2022 → 2023–26 exclusions (**real**) |
| 3 | `pu_learning` | Severe label under-reporting (`label = 0` contains uncaught fraudsters) | Elkan-Noto (2008) observability estimation `c = P(s=1 \| y=1)` | CMS Part D + OIG LEIE (**real**) |
| 4 | `adversarial_ring_graph` | Stealth synthetic-identity / mule collusion rings at a strict 1.0% false-positive cap | 2-hop Heterogeneous Entity Graph (Account–Device–Payout–IP) vs Tabular-Only GBDT | Adversarial Ring Network (**synthetic**, 18k accounts) |
| 5 | `contextual_bandit` | Allow vs. Step-Up MFA vs. Hard Block when OTP phishing breaks MFA mid-stream | Discounted Disjoint LinUCB with 35-step delayed feedback vs static thresholds | Streaming Attack-Drift Benchmark (**synthetic**) |

## Headline charts

<p align="center"><img src="outputs/charts/01_cms_51m_scale_and_detection_lag.png" alt="CMS 51M-row scale and federal OIG exclusion statutes" width="780"></p>
<p align="center"><img src="outputs/charts/02_cms_graph_siu_capture_and_pu.png" alt="Real CMS Out-of-Time SIU capture and dollar-weighted triage" width="780"></p>
<p align="center"><img src="outputs/charts/03_adversarial_ring_graph_vs_tabular.png" alt="Heterogeneous graph vs tabular on stealth collusion rings" width="780"></p>
<p align="center"><img src="outputs/charts/04_contextual_bandit_adaptive_friction.png" alt="Online LinUCB contextual bandit vs static friction rules" width="780"></p>

---

## 1. What 51.1M real Medicare records show about fraud lag and exposure
**30-second version.** Before building any model, I joined all 51.1 million 2021–2022 Medicare Part D prescribing lines to the federal HHS OIG fraud exclusion list in DuckDB to measure how much money excluded providers bill before getting caught—and how long detection actually takes.

**What it means for the business.**
- **Detection lag is measured in years, not weeks.** Active 2021 prescribers who were later federally excluded took an average of **3.31 years** to land on the OIG exclusion list (**88.1%** were excluded 2+ years later). For 2022 prescribers, average lag was **2.76 years** (**85.3%** at 2+ years). In fraud and Trust & Safety, your recent training data is always heavily right-censored.
- **Confirmed pre-exclusion spend is concentrated in program fraud.** Across 2021–2022 active prescribers excluded in 2022+, **242 providers** convicted under `1128a1` (Medicare/Medicaid program fraud) billed **$150.4M** ($621.5k average per provider) before exclusion, while **330 providers** excluded under `1128b4` (license revocation) billed **$90.1M**, and **109 providers** convicted under `1128a4` (controlled substance felony) billed **$33.0M** with the highest controlled-substance share (**16.3%**).

| Billing Year | Provider-Drug Rows | Unique Prescribers | Total Medicare Spend | Future OIG Exclusions | Pre-Exclusion Spend | Avg Detection Lag | Caught 2+ Yrs Later |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2021 | 25,231,862 | 1,017,417 | $164.23B | 759 (7.46 bps) | $193.87M | 3.31 yrs | 88.1% |
| 2022 | 25,869,521 | 1,057,566 | $183.16B | 557 (5.27 bps) | $133.50M | 2.76 yrs | 85.3% |

**How it works.** `scripts/download_cms_data.py` converts 7.04 GB of raw CMS CSVs and `UPDATED.csv` into 744 MB of ZSTD Parquet. `sql/cms_01..03.sql` execute out-of-core in DuckDB without loading the 51.1M table into RAM.

---

## 2. Out-of-time graph propagation, PU learning and SIU review capacity
**30-second version.** An investigative team cannot audit a million providers—it might audit the top 0.25% to 1.0%. I compared a tabular billing baseline against a 51M-edge bipartite graph + specialty peer-outlier model and a dollar-weighted triage score on **unseen 2022 NPIs** evaluated against **2023–2026 future exclusions**.

**What it means for the business.**
- **Global ROC-AUC barely moved, yet top-queue fraud detection more than doubled.** Adding bipartite drug-risk propagation, city contagion, and specialty peer z-scores moved overall ROC-AUC by only +0.001 (**0.7524** vs **0.7514** for Tabular Only). If you picked models on global ROC-AUC alone, the extra graph engineering would look trivial.
- **At actual SIU audit capacity, graph + peer features won decisively.** PR-AUC rose **+33%** (**0.00415** vs **0.00313**, **6.74x** base rate vs **5.07x**). At **1.0% review capacity** (1,996 audits), the graph + peer model **more than doubled fraudster recall** from **7.32% to 15.45%** (19 vs 9 future-excluded providers caught; **15.44x** lift vs **7.31x**), and outperformed Tabular Only at every single audit tier from 0.25% to 5.0%.
- **Dollar-weighted triage (`P(fraud) * sqrt(spend)`) changed the economics completely.** Ranking strictly by probability catches small-dollar bad actors alongside large ones. Weighting by expected dollar exposure captured **40.2% of all future-excluded Medicare spend ($17.5M) in just the top 0.25% of audits (499 providers)**, **45.0% ($19.6M) at 1.0% capacity**, **65.0% ($28.3M) at 2.0%**, and **74.3% ($32.3M) at 5.0%**.
- **Positive-Unlabeled (PU) reality check:** Elkan-Noto calibration on held-out 2021 positives estimated label observability `c_hat` at the `0.02` floor (reflecting how rare federal OIG exclusions are compared to true underlying billing abuse: 0.072% observed exclusion rate vs ~3.6% implied abuse prevalence, consistent with CMS improper-payment benchmarks).

| Model (Unseen 2022 NPIs → 2023–26 Exclusions) | Top 0.25% Lift | Top 1.0% Recall | Top 1.0% Dollars Captured | Top 2.0% Dollars Captured | Top 5.0% Dollars Captured |
|---|---:|---:|---:|---:|---:|
| Tabular Billing Only | 19.50x | 7.32% | $4.14M (9.5%) | $7.71M (17.7%) | $21.47M (49.3%) |
| **Graph + Peer-Outlier Augmented** | **22.76x** | **15.45%** | **$6.30M (14.5%)** | **$8.45M (19.4%)** | **$21.89M (50.3%)** |
| **Graph Expected-Dollar Triage** | 19.50x | 6.50% | **$19.61M (45.0%)** | **$28.30M (65.0%)** | **$32.34M (74.3%)** |

**How it works.** For billing year `Y`, bipartite drug fraud-affinity and `(State, City)` contagion rates use *strictly pre-year* OIG exclusions (`excl_year < Y`), propagated back to providers via claim-weighted message passing (`sql/cms_03_provider_graph_feature_warehouse.sql`). Train/test split hashes unique NPIs so no provider in 2022 test ever appeared in 2021 train.

**Limits.** Federal OIG exclusions are the tip of the iceberg—they capture severe criminal/licensing outcomes, not civil clawbacks or quiet Medicare Advantage denials. Dollar capture measures total pre-exclusion billing of future-excluded providers, not the exact fraction of claims proven fraudulent in court.

---

## 3. Stealth collusion rings: why tabular ML fails at a 1% false-positive cap
**30-second version.** Solo account-takeover thieves trigger velocity alarms and get caught by tabular models. Organized synthetic-identity and mule rings deliberately stay low-and-slow—so only a heterogeneous entity graph (shared devices, payout bank accounts, and IP subnets) catches them without blowing up legitimate customer false positives.

**What it means for the business.**
- **Solo ATO vs. Stealth Rings (at a fixed 1.0% False-Positive Customer-Insult cap):**
  - Tabular-Only GBDT caught **97.3%** of loud Solo ATO fraud, but **missed 88% of Stealth Collusion Rings** (**12.1%** ring recall; **$102.3k** net value saved).
  - Adding 2-hop Heterogeneous Entity Graph features (shared device/payout/IP fan-in, connected-component size, multi-entity ring density, and strictly historical 1-hop/2-hop confirmed-fraud neighbor propagation) lifted **Stealth Ring recall from 12.1% to 97.0%** at the exact same 1.0% false-positive cap, increasing net fraud value saved by **+$51.1k (+50%)** (**$153.4k** vs **$102.3k**).

| Model (1.0% Legitimate False-Positive Cap) | ROC-AUC | PR-AUC | Solo ATO Recall | Stealth Ring Recall | Overall Recall | Net Value Saved |
|---|---:|---:|---:|---:|---:|---:|
| Tabular-Only GBDT | 0.8923 | 0.5720 | 97.27% | **12.05%** | 46.01% | $102,279 |
| **Heterogeneous Graph GBDT** | **0.9969** | **0.9836** | **99.09%** | **96.99%** | **97.83%** | **$153,424** |

**Limits.** Synthetic Track B benchmark. Even with realistic household/office shared IP noise and partial 80–85% entity linkage, real-world device graphs degrade under cookie clearing and browser spoofing, requiring probabilistic fuzzy device matching in production.

---

## 4. Adaptive friction via LinUCB contextual bandits under attack drift
**30-second version.** Fraud teams choose among **Allow**, **Step-Up MFA**, and **Hard Block**. I simulated a mid-stream adversarial shift where OTP-phishing kits cut MFA effectiveness from 85% down to 35% and raised fraud ticket sizes 1.6x, then compared static rules against an online Discounted LinUCB contextual bandit with delayed feedback.

**What it means for the business.**
- **Static Two-Threshold MFA collapsed after the attack shift.** Because it kept routing compromised ring accounts to Step-Up MFA after OTP phishing broke MFA, its post-drift net value dropped to **$3,365** (**$15,655** total).
- **Online Discounted LinUCB recovered +$5,014 vs. Static MFA.** Using a 35-step delayed feedback buffer and exponential forgetting (`0.995`), LinUCB detected falling Step-Up rewards and shifted high-risk contexts to Hard Block, delivering **$7,526** post-drift (**$20,669** total, 0.93% legit insult).
- **Honest tradeoff vs. a simple Hard-Block cutoff:** Because the upstream graph model was already very sharp, a **Static Single-Threshold Hard Block** still finished slightly ahead of LinUCB (**$22,189** vs **$20,669**) since it paid zero online exploration cost. The practical lesson: do not deploy contextual bandits when your upstream score already cleanly separates fraud from legit—use them in wide gray-zone queues where friction effectiveness drifts faster than offline retraining cycles.

---

## What ties these together
1. **Optimize for operational capacity and dollars, not global ROC-AUC.** On 51.1M real CMS rows, graph + peer features moved global ROC-AUC by just +0.001 yet **more than doubled top-1% provider recall (15.45% vs 7.32%)**—and dollar-weighted triage captured **40.2%** of future-excluded exposure in the top 0.25% of audits (**65.0%** at top 2%).
2. **Graph structure solves what tabular velocity cannot.** Tabular features caught 97% of noisy solo ATO and only 12% of low-and-slow collusion rings; 2-hop entity linkage closed the gap to 97% without raising customer false positives.
3. **Respect exploration cost and label lag.** Real fraud labels arrive years late (2.8–3.3 years in Medicare), and online bandits only pay for their exploration tax when static multi-tier friction rules are exposed to gray-zone drift.

---

## Repository structure and quick start

- **Executive memo (3-min read):** [docs/EXECUTIVE_RISK_MEMO.md](docs/EXECUTIVE_RISK_MEMO.md)
- **Full math & intuition guide:** [docs/METHODOLOGY_DEEP_DIVE.md](docs/METHODOLOGY_DEEP_DIVE.md)
- **Interactive Streamlit lab:** [app/dashboard.py](app/dashboard.py)
- **DuckDB SQL lakehouse:** `sql/cms_01..03.sql` (51.10M real CMS rows + OIG LEIE)

```bash
# 1. Environment setup
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Download & convert 51.1M real CMS Medicare Part D rows (2021-2022) + OIG LEIE to Parquet
python scripts/download_cms_data.py --years 2021 2022 --remove-raw-csv

# 3. Run the end-to-end pipeline (Track A real CMS + Track B collusion rings & bandits)
python scripts/run_pipeline.py

# 4. Run unit and invariant tests (3/3 passing)
pytest -v

# 5. Launch interactive Streamlit fraud lab
streamlit run app/dashboard.py
```
