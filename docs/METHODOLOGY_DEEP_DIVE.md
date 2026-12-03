# Methodology Deep Dive: Fraud Graphs, PU Learning & Adaptive Friction

This document explains *why* standard fraud classifiers break down against organized rings, delayed labels, and adversarial drift—first in plain English, then with the exact math implemented in `src/fraud_engine/`.

---

## 1. Bipartite Graph Risk Propagation on 51M+ Real Prescribing Edges

### Plain-English Intuition
In healthcare Fraud, Waste & Abuse (FWA), a doctor rarely commits fraud in total isolation. Pill mills, kickback networks, and abusive compounding schemes leave structural fingerprints in **what drugs they prescribe together** and **which local specialty clusters have prior federal enforcement**.

Even if a provider's raw claim count looks average for a doctor overall, comparing them against their exact **specialty peer group** and tracing **1-hop bipartite edges** (`Provider ↔ Drug`) and **local geographic cliques** (`State × City`) exposes anomalous exposure—without ever leaking future labels.

### Formal Out-of-Time Graph Propagation (Zero Leakage)
For billing year $Y \in \{2021, 2022\}$, let $\mathcal{L}_{<Y}$ be the set of providers excluded on the HHS OIG LEIE list strictly *before* year $Y$ ($\text{excl\_year} < Y$). For each generic drug $d$, we compute its smoothed historical fraud affinity across all active edges in year $Y$:

$$r_Y(d) = \frac{\sum_{(u, d) \in E_Y} \mathbb{I}[u \in \mathcal{L}_{<Y}] + \alpha_0}{|E_Y(d)| + \beta_0}$$

We propagate this affinity back onto every provider $u$ weighted by their claim volume $c_{u,d}$:

$$g_{\text{drug}}(u) = \frac{\sum_{d \in \mathcal{N}(u)} c_{u,d}\, r_Y(d)}{\sum_{d \in \mathcal{N}(u)} c_{u,d}}$$

alongside the provider's **Herfindahl-Hirschman Index (HHI)** drug concentration $\sum_d (c_{u,d} / C_u)^2$, **inverse-log drug rarity (IDF)**, and **specialty peer z-scores** (cost per claim, log claims, and controlled-substance share normalized within exact `Prscrbr_Type`).

To prevent any provider memorization across years, evaluation holds out **25% of completely unseen NPIs** in 2022 and evaluates strictly against **future 2023–2026 OIG exclusions**.

---

## 2. Positive-Unlabeled (PU) Learning & Delayed Fraud Labels

### Plain-English Intuition
In credit risk, a borrower who misses 90 days of payments is labeled a default right away. In fraud and Trust & Safety, **you only label the bad actors you actually catch**. Everyone else sits in the `label = 0` bucket—including active fraudsters whose federal indictment or chargeback hasn't landed yet.

### Elkan-Noto (2008) Observability Calibration
Let $y \in \{0, 1\}$ denote true (latent) fraud and $s \in \{0, 1\}$ denote whether fraud was observed/confirmed. Under the Selected Completely At Random (SCAR) approximation, $P(s=1 \mid y=1, x) = c$, so:

$$P(s = 1 \mid x) = c \cdot P(y = 1 \mid x) \implies \hat{P}(y = 1 \mid x) = \text{clip}\!\left(\frac{\hat{P}(s = 1 \mid x)}{\hat{c}},\; 0,\; 1\right)$$

where $\hat{c}$ is estimated on held-out labeled validation positives: $\hat{c} = \mathbb{E}[\hat{P}(s=1 \mid x) \mid s=1]$. Even when ranking order is preserved by monotonic scaling, dividing by $\hat{c}$ shifts raw observed-fraud scores toward realistic true-prevalence risk—which directly changes cost-sensitive block/review thresholds.

---

## 3. Heterogeneous Collusion Rings: Why Tabular ML Misses Stealth Networks

### Plain-English Intuition
An opportunistic account-takeover (ATO) thief logs in from a foreign IP at 3 AM and tries five large transfers in an hour. Any tabular gradient-boosted model catches that easily.

An organized synthetic-identity or mule **collusion ring** operates differently: each individual account ages for 60–90 days and sends modest, low-velocity transfers that look almost indistinguishable from normal customers. What betrays the ring is **infrastructure reuse**: 12 seemingly separate accounts quietly sharing 2–3 devices, 1–2 payout bank accounts, and 2 IP subnets.

### 2-Hop Heterogeneous Entity Graph
In `src/fraud_engine/adversarial_ring_graph.py`, we construct the heterogeneous graph $G = (V_A \cup V_D \cup V_P \cup V_I, E)$ linking accounts ($A$) to devices ($D$), payout banks ($P$), and IP subnets ($I$), and extract:
- Entity fan-in degrees (`device_shared_accounts`, `payout_shared_accounts`, `ip_shared_accounts`)
- Connected-component cluster size (`component_size`) & multi-entity ring density $\log(1 + \text{deg}_D \cdot \text{deg}_P) + 0.5\log(1 + |C|)$
- Strictly historical **1-hop & 2-hop confirmed-fraud neighbor propagation** (leave-one-out on train; strictly pre-cutoff labels on test — zero leakage!)

---

## 4. Adaptive Friction via Discounted LinUCB Contextual Bandits

### Plain-English Intuition
Fraud defense is not a binary flag—it is a **3-way friction allocation problem**:
- **Allow:** zero friction, earns net interchange margin if legit, eats full chargeback loss if fraud.
- **Step-Up MFA:** blocks most fraud cheaply, but adds friction and ~12% legitimate abandonment.
- **Hard Block:** stops 100% of fraud, but inflicts high customer-insult / churn cost on false positives.

Static rules fail when adversaries adapt—for example, deploying OTP-phishing kits that cut MFA catch rates in half on collusion-ring accounts while raising ticket sizes.

### Discounted Disjoint LinUCB with Delayed Feedback
For each action $a \in \{0, 1, 2\}$ and transaction context vector $x_t$, we maintain ridge regression statistics $(A_a, b_a)$ updated with a **40-step delayed-feedback buffer** and exponential forgetting factor $\lambda \in (0, 1)$:

$$A_a \leftarrow \lambda A_a + x_{t-\Delta} x_{t-\Delta}^\top, \qquad b_a \leftarrow \lambda b_a + r_{t-\Delta} x_{t-\Delta}$$

At decision time $t$, the policy selects the action maximizing the upper confidence bound on expected dollar reward:

$$a_t = \arg\max_{a \in \{0,1,2\}} \left( x_t^\top A_a^{-1} b_a + \alpha \sqrt{x_t^\top A_a^{-1} x_t} \right)$$

When OTP phishing degrades Step-Up MFA rewards mid-stream, the forgetting factor $\lambda$ down-weights stale pre-drift observations so the bandit automatically shifts risky ring contexts from Step-Up to Hard Block while keeping low-risk users frictionless.
