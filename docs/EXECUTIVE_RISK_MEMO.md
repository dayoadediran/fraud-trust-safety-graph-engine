# Fraud & Trust/Safety Decision Memo

**To:** Head of Fraud Risk, VP of Trust & Safety, Director of Special Investigations (SIU)  
**From:** Adedayo Adediran  
**Subject:** Moving from Tabular Velocity Rules to Graph Triage, Dollar-Weighted SIU Queues, and Drift-Aware Friction  

---

## Summary (3-minute read)

Across both healthcare Fraud, Waste & Abuse (FWA) and digital payments / Trust & Safety, three structural bottlenecks cap the performance of standard fraud models:
1. **Long label lag & under-reporting:** On **51.1 million real Medicare Part D prescribing lines (2021–2022)** joined to federal HHS OIG exclusions, bad actors bill for an average of **2.8 to 3.3 years** before exclusion—meaning `label = 0` always hides active fraud.
2. **Global AUC misallocates scarce investigator hours:** Ranking models by ROC-AUC favors broad separation rather than precision and dollar exposure in the top 0.25%–1.0% audit queue where SIU teams actually operate.
3. **Stealth collusion rings dodge single-account velocity rules:** Organized networks stay quiet per account and only surface when linked through shared devices, payout rails, and local/drug cliques.

| Decision Lever | Legacy Practice | Recommended Approach | Verified Result |
|---|---|---|---|
| **SIU Audit Queue (51.1M Real CMS Rows)** | Tabular billing probability ranking (`9.5%` spend captured @ 1% capacity) | **Bipartite Graph + Peer Z-Scores + Expected-Dollar Triage** (`P(fraud) * sqrt(spend)`) | Captures **`$19.61M` (`45.0%` of future-excluded spend)** at 1.0% audit capacity (**4.7x** tabular dollar capture; **`65.0%`** at 2%) |
| **Top-Queue Investigation Recall** | Tabular billing baseline (`7.32%` recall / `7.31x` lift @ top 1%) | **51M-Edge Bipartite Graph + Specialty Outliers** | **`15.45%` recall (`15.44x` lift)** @ top 1% (**2.1x** more fraudsters caught; PR-AUC **+33%**) |
| **Stealth Collusion Rings (1% FP Cap)** | Tabular-Only GBDT (`12.1%` stealth ring recall; `$102.3k` net value) | **2-Hop Heterogeneous Entity Graph GBDT** | **`97.0%` stealth ring recall** at the exact same 1.0% FP cap (**`+$51.1k` / +50%** net value saved) |
| **MFA Friction Under OTP-Phishing Drift** | Static Two-Threshold MFA (`$3.4k` post-drift value; `$15.7k` total) | **Discounted LinUCB Bandit** (when gray-zone MFA degrades) | **+$4.2k** post-drift recovery (**+$5.0k** total vs static MFA); keep simple Hard Block when base graph scores are already polarized |

---

## 1. Real-World Medicare FWA Findings (51.1M Rows, $347.4B Spend)

- **Program fraud drives the largest pre-exclusion bleed:** Only 242 active prescribers excluded under `1128a1` (Medicare/Medicaid program fraud) accounted for **$150.4M** in pre-exclusion Part D spend ($621.5k average per provider). Another 330 excluded for state license revocation (`1128b4`) billed **$90.1M**.
- **Do not select FWA models on global ROC-AUC:** On strictly unseen 2022 NPIs tested against future 2023–2026 exclusions, adding bipartite drug-risk propagation and specialty peer z-scores barely moved ROC-AUC (0.751 → 0.752) while lifting PR-AUC **+33%** and more than doubling top-1% provider recall (7.32% → 15.45%).
- **Triage by expected dollar risk, not raw probability:** Switching the SIU queue from unweighted probability to `P(fraud) * sqrt(spend)` captured **$17.48M (40.2%)** of future-excluded spend in just the top 0.25% of audits (499 providers), **$19.61M (45.0%)** at 1%, and **$28.30M (65.0%)** at 2%.

---

## 2. Payments & Trust/Safety Policy Takeaways (Synthetic Counterfactual Track)

- **Invest in entity-resolution infrastructure before deeper tabular tuning:** Against low-and-slow synthetic-identity rings, tabular velocity caught 97% of loud solo ATO but only 12% of ring members. Linking accounts across shared devices, payout banks, and IP subnets closed ring recall to 97% without moving legitimate false positives above 1.0%.
- **Deploy contextual bandits selectively:** Online Discounted LinUCB outperformed static two-threshold MFA by +$5,014 when OTP phishing broke MFA mid-stream, but paid a small exploration tax (~0.9% legit insult) that let a simple single-threshold hard-block policy slightly beat it overall ($22.2k vs $20.7k). Use bandits only inside wide gray-zone challenge queues where step-up pass rates fluctuate rapidly.
