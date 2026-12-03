# Methodology Guide: Plain English First, Exact Math Second

This guide explains the methods in `src/fraud_engine/`, starting with plain-English intuition and followed by the formal setup.

---

## 1. Bipartite Graph Risk Propagation on 51M Prescribing Edges

### Plain-English Idea
Healthcare fraud schemes like pill mills and kickback networks leave clear patterns in *which drugs* a provider bills and *where* prior enforcement has occurred. Comparing each provider to peers in the exact same specialty and passing historical exclusion risk across shared drugs and cities surfaces anomalies that raw claim counts miss.

### Formal Setup (`sql/cms_03_provider_graph_feature_warehouse.sql`)
For billing year $Y \in \{2021, 2022\}$, let $\mathcal{L}_{<Y}$ be providers excluded strictly *before* year $Y$ ($\text{excl\_year} < Y$). For each generic drug $d$, we compute smoothed historical fraud affinity:

$$r_Y(d) = \frac{\sum_{(u, d) \in E_Y} \mathbb{I}[u \in \mathcal{L}_{<Y}] + \alpha_0}{|E_Y(d)| + \beta_0}$$

and aggregate it back onto each provider $u$ weighted by claim count $c_{u,d}$:

$$g_{\text{drug}}(u) = \frac{\sum_{d \in \mathcal{N}(u)} c_{u,d}\, r_Y(d)}{\sum_{d \in \mathcal{N}(u)} c_{u,d}}$$

alongside drug concentration (HHI), inverse-log drug rarity, local `(State, City)` historical exclusion rate, and specialty peer z-scores. Evaluation holds out 25% of completely unseen NPIs in 2022 and scores strictly against future 2023 to 2026 exclusions.

---

## 2. Positive-Unlabeled (PU) Learning

### Plain-English Idea
In fraud and Trust and Safety, you only label the bad actors you actually catch. Everyone else sits in `label = 0`, including active fraudsters who have not been caught yet.

### Formal Setup (`pu_learning.py`)
Let $y \in \{0, 1\}$ denote true fraud and $s \in \{0, 1\}$ denote observed fraud. Under Elkan and Noto (2008), if $P(s=1 \mid y=1, x) = c$, then:

$$\hat{P}(y = 1 \mid x) = \text{clip}\!\left(\frac{\hat{P}(s = 1 \mid x)}{\hat{c}},\; 0,\; 1\right)$$

where $\hat{c} = \mathbb{E}[\hat{P}(s=1 \mid x) \mid s=1]$ is estimated on held-out labeled validation positives.

---

## 3. 2-Hop Heterogeneous Entity Graph for Collusion Rings

### Plain-English Idea
Organized synthetic-identity and mule rings age accounts and keep individual transfers modest so velocity rules stay quiet. Linking accounts through shared devices, payout bank accounts, and IP subnets exposes the cluster.

### Formal Setup (`adversarial_ring_graph.py`)
We build the heterogeneous graph $G = (V_A \cup V_D \cup V_P \cup V_I, E)$ connecting accounts ($A$) to devices ($D$), payout banks ($P$), and IP subnets ($I$), and compute:
- Shared-entity fan-in degrees (`device_shared_accounts`, `payout_shared_accounts`, `ip_shared_accounts`)
- Connected-component size via BFS and ring density $\log(1 + \text{deg}_D \cdot \text{deg}_P) + 0.5\log(1 + |C|)$
- Strictly historical 1-hop and 2-hop confirmed-fraud neighbor rates (leave-one-out on train, pre-cutoff only on test)

---

## 4. Discounted LinUCB Contextual Bandits Under Attack Drift

### Plain-English Idea
Fraud defense picks among three actions per transaction: Allow, Step-Up MFA, or Hard Block. When attackers roll out OTP phishing that breaks MFA mid-stream, static rules keep sending fraud into a broken challenge. A discounted contextual bandit down-weights stale pre-drift rewards and adapts online.

### Formal Setup (`contextual_bandit.py`)
For each action $a \in \{0, 1, 2\}$ and context $x_t$, we maintain ridge statistics $(A_a, b_a)$ updated from a 35-step delayed feedback queue with forgetting factor $\lambda = 0.995$:

$$A_a \leftarrow \lambda A_a + x_{t-\Delta} x_{t-\Delta}^\top, \qquad b_a \leftarrow \lambda b_a + r_{t-\Delta} x_{t-\Delta}$$

and choose:

$$a_t = \arg\max_{a} \left( x_t^\top A_a^{-1} b_a + \alpha \sqrt{x_t^\top A_a^{-1} x_t} \right)$$

within the decisionable risk band (`score >= 0.04`), while keeping clearly clean low-risk users frictionless.
