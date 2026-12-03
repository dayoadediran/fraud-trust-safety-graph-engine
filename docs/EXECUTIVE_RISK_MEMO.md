# Fraud and Trust and Safety Decision Memo

**To:** Head of Fraud Risk, VP of Trust and Safety, Director of Special Investigations (SIU)  
**From:** Adedayo Adediran  
**Subject:** Moving from Single-Account Velocity Rules to Graph Triage, Dollar-Weighted Audits, and Drift-Aware Friction  

---

## Summary (3-minute read)

Across healthcare billing fraud and digital payments risk, three operational bottlenecks hold back standard fraud models:
1. **Multi-year label lag:** On **51.1 million real Medicare Part D prescribing lines (2021 to 2022)** joined to federal HHS OIG exclusions, excluded providers billed for an average of **2.8 to 3.3 years** before exclusion, so `label = 0` always contains active unconfirmed fraud.
2. **Global AUC misallocates investigator time:** Picking models on global ROC-AUC ignores what matters most to an audit team, namely precision and dollars at risk inside the top 0.25% to 2% review queue.
3. **Quiet collusion rings evade single-account velocity:** Organized networks keep each account looking normal and only stand out when linked through shared devices, payout banks, and local or drug patterns.

| Decision Area | Common Legacy Approach | Recommended Approach | Result |
|---|---|---|---|
| **SIU Audit Queue (51.1M Real CMS Rows)** | Tabular probability ranking (9.5% of excluded spend at 1% capacity) | **Bipartite Graph + Peer Z-Scores + Expected-Dollar Triage** (`P(fraud) * sqrt(spend)`) | Captures **$19.61M (45.0% of future-excluded spend)** at 1.0% capacity (**4.7x** tabular dollar capture, and **65.0%** at 2%) |
| **Top-Queue Provider Recall** | Tabular billing baseline (7.32% recall at top 1%) | **51M-Edge Bipartite Graph + Specialty Outliers** | **15.45% recall (15.44x lift)** at top 1% (**2.1x** more fraudsters caught, PR-AUC **+33%**) |
| **Stealth Collusion Rings (1% FP Cap)** | Tabular-Only GBDT (12.1% ring recall, $102.3k net value) | **2-Hop Entity Graph GBDT** | **97.0% ring recall** at the exact same 1.0% false-positive cap (**+$51.1k / +50%** net value) |
| **MFA Friction During OTP Phishing** | Static two-threshold MFA ($3.4k post-drift, $15.7k total) | **Discounted LinUCB Bandit** in gray-zone queues (keep simple Hard Block where base scores are already sharp) | **+$4.2k** post-drift recovery (**+$5.0k** total vs static MFA) |

---

## 1. Real Medicare FWA Findings (51.1M Rows, $347.4B Spend)

- **Program fraud drives the biggest pre-exclusion bleed:** Just 242 active prescribers excluded under `1128a1` (Medicare/Medicaid program fraud) billed **$150.4M** before exclusion ($621.5k average). Another 330 excluded for state license revocation (`1128b4`) billed **$90.1M**.
- **Do not pick FWA models on global ROC-AUC:** On unseen 2022 NPIs tested against future 2023 to 2026 exclusions, adding bipartite drug risk propagation and specialty peer z-scores barely moved ROC-AUC (0.751 to 0.752), while raising PR-AUC **+33%** and doubling top-1% provider recall (7.32% to 15.45%).
- **Rank audit queues by expected dollars, not raw probability:** Weighting by `P(fraud) * sqrt(spend)` captured **$17.48M (40.2%)** of future-excluded spend in the top 0.25% of audits (499 providers), **$19.61M (45.0%)** at 1%, and **$28.30M (65.0%)** at 2%.

---

## 2. Payments and Trust and Safety Policy Notes (Simulated Track B)

- **Entity resolution beats deeper tabular tuning on organized rings:** Tabular velocity caught 97% of solo account takeover but only 12% of quiet ring accounts. Linking shared devices, payout banks, and IP subnets lifted ring recall to 97% without pushing false positives above 1.0%.
- **Use contextual bandits selectively:** Discounted LinUCB beat static two-threshold MFA by +$5,014 when OTP phishing broke MFA mid-stream, but its ~0.9% exploration insult let a simple single-threshold hard-block policy finish slightly ahead overall ($22.2k vs $20.7k). Deploy bandits inside wide gray-zone review tiers where step-up pass rates change quickly, not where a base score already cleanly separates fraud from good users.
