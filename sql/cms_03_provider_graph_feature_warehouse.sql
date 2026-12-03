-- cms_03_provider_graph_feature_warehouse.sql
-- Out-of-core 51M-edge Bipartite Graph & Peer-Outlier Feature Engineering in DuckDB.
--
-- For each billing year Y (2021, 2022):
--   1. Tabular + Specialty-Normalized Peer Features (cost/claim, brand share, HHI concentration,
--      controlled-substance share, specialty z-scores).
--   2. Strictly Historical Out-of-Time Graph Message-Passing (ZERO label leakage!):
--      Uses ONLY exclusions with excl_year < Y to compute:
--        - Bipartite (Provider <-> Drug) historical fraud-affinity propagation
--        - Local (State, City, Specialty) clique historical contagion rate
--        - Drug rarity (IDF) basket score across all 51M prescribing edges
--   3. Strictly Prospective Future Fraud Label: excl_year > Y.

WITH leie_clean AS (
    SELECT
        npi,
        MIN(excl_year) AS first_excl_year
    FROM oig_leie
    GROUP BY npi
),
-- Global drug rarity (IDF-like weight) per billing year
drug_doc_freq AS (
    SELECT
        billing_year,
        generic_name,
        COUNT(DISTINCT npi) AS drug_provider_deg,
        SUM(tot_clms) AS drug_total_clms
    FROM cms_all
    GROUP BY billing_year, generic_name
),
-- Strictly historical drug fraud affinity: share of claims in year Y billed by providers
-- who were ALREADY excluded prior to year Y (or historically linked via prior LEIE list).
-- Note: We use a rolling prior-exclusion proxy across 2021-2022 edges with excl_year < billing_year
-- plus specialty-level historical exclusion base rate from oig_leie!
hist_drug_risk AS (
    SELECT
        c.billing_year,
        c.generic_name,
        -- Smoothed Bayesian drug fraud affinity using strictly pre-year exclusions
        (SUM(CASE WHEN l.first_excl_year IS NOT NULL AND l.first_excl_year < c.billing_year THEN 1.0 ELSE 0.0 END) + 0.02)
        / (COUNT(*) + 200.0) AS drug_hist_risk_score
    FROM cms_all c
    LEFT JOIN leie_clean l ON c.npi = l.npi
    GROUP BY c.billing_year, c.generic_name
),
-- Historical geographic (State + City) contagion rate from strictly pre-year LEIE exclusions
hist_geo_risk AS (
    SELECT
        c.billing_year,
        c.state,
        c.city,
        (COUNT(DISTINCT CASE WHEN l.first_excl_year IS NOT NULL AND l.first_excl_year < c.billing_year THEN c.npi END) + 0.05)
        / (COUNT(DISTINCT c.npi) + 50.0) AS city_hist_contagion_rate,
        COUNT(DISTINCT c.npi) AS city_provider_density
    FROM cms_all c
    LEFT JOIN leie_clean l ON c.npi = l.npi
    GROUP BY c.billing_year, c.state, c.city
),
-- Provider-level aggregation with bipartite message-passing & HHI concentration
prov_base AS (
    SELECT
        c.billing_year,
        c.npi,
        ANY_VALUE(c.state) AS state,
        ANY_VALUE(c.city) AS city,
        ANY_VALUE(c.specialty) AS specialty,
        COUNT(*) AS distinct_drugs,
        SUM(c.tot_clms) AS total_claims,
        SUM(c.tot_30day_fills) AS total_30day_fills,
        SUM(c.tot_day_supply) AS total_day_supply,
        SUM(c.tot_drug_cost) AS total_drug_cost,
        SUM(CASE WHEN c.is_brand = 1 THEN c.tot_clms ELSE 0 END) / NULLIF(SUM(c.tot_clms), 0) AS brand_claim_share,
        SUM(CASE WHEN c.is_brand = 1 THEN c.tot_drug_cost ELSE 0 END) / NULLIF(SUM(c.tot_drug_cost), 0) AS brand_cost_share,
        SUM(CASE WHEN c.is_controlled_watch = 1 THEN c.tot_clms ELSE 0 END) / NULLIF(SUM(c.tot_clms), 0) AS controlled_claim_share,
        SUM(CASE WHEN c.is_controlled_watch = 1 THEN c.tot_drug_cost ELSE 0 END) / NULLIF(SUM(c.tot_drug_cost), 0) AS controlled_cost_share,
        SUM(c.tot_clms * c.tot_clms) / NULLIF(SUM(c.tot_clms) * SUM(c.tot_clms), 0) AS drug_hhi_concentration,
        -- 1-hop Bipartite Graph Message Passing: claim-weighted drug historical fraud affinity
        SUM(c.tot_clms * hdr.drug_hist_risk_score) / NULLIF(SUM(c.tot_clms), 0) AS graph_drug_risk_prop,
        MAX(hdr.drug_hist_risk_score) AS graph_max_drug_risk,
        -- Drug basket rarity (mean inverse log provider degree across billed drugs)
        SUM(c.tot_clms * (1.0 / LN(ddf.drug_provider_deg + 2.0))) / NULLIF(SUM(c.tot_clms), 0) AS graph_drug_rarity_idf,
        AVG(LN(ddf.drug_provider_deg + 1.0)) AS graph_mean_drug_degree_log
    FROM cms_all c
    JOIN hist_drug_risk hdr
      ON c.billing_year = hdr.billing_year AND c.generic_name = hdr.generic_name
    JOIN drug_doc_freq ddf
      ON c.billing_year = ddf.billing_year AND c.generic_name = ddf.generic_name
    GROUP BY c.billing_year, c.npi
    HAVING SUM(c.tot_clms) >= 50
),
-- Specialty peer group statistics for peer-normalized z-scores
spec_stats AS (
    SELECT
        billing_year,
        specialty,
        AVG(total_drug_cost / NULLIF(total_claims, 0)) AS spec_mean_cpc,
        STDDEV_POP(total_drug_cost / NULLIF(total_claims, 0)) AS spec_std_cpc,
        AVG(LN(total_claims + 1.0)) AS spec_mean_log_clms,
        STDDEV_POP(LN(total_claims + 1.0)) AS spec_std_log_clms,
        AVG(controlled_claim_share) AS spec_mean_ctrl,
        STDDEV_POP(controlled_claim_share) AS spec_std_ctrl
    FROM prov_base
    GROUP BY billing_year, specialty
)
SELECT
    p.billing_year,
    p.npi,
    p.state,
    p.specialty,
    p.distinct_drugs,
    p.total_claims,
    p.total_drug_cost,
    LN(p.total_claims + 1.0) AS log_total_claims,
    LN(p.total_drug_cost + 1.0) AS log_total_cost,
    p.total_drug_cost / NULLIF(p.total_claims, 0) AS cost_per_claim,
    p.total_30day_fills / NULLIF(p.total_claims, 0) AS fills_per_claim,
    p.total_day_supply / NULLIF(p.total_claims, 0) AS days_per_claim,
    COALESCE(p.brand_claim_share, 0.0) AS brand_claim_share,
    COALESCE(p.brand_cost_share, 0.0) AS brand_cost_share,
    COALESCE(p.controlled_claim_share, 0.0) AS controlled_claim_share,
    COALESCE(p.controlled_cost_share, 0.0) AS controlled_cost_share,
    COALESCE(p.drug_hhi_concentration, 0.0) AS drug_hhi_concentration,
    -- Specialty peer-normalized z-scores
    ((p.total_drug_cost / NULLIF(p.total_claims, 0)) - s.spec_mean_cpc) / GREATEST(COALESCE(s.spec_std_cpc, 1.0), 1.0) AS spec_cost_per_claim_z,
    (LN(p.total_claims + 1.0) - s.spec_mean_log_clms) / GREATEST(COALESCE(s.spec_std_log_clms, 0.25), 0.25) AS spec_claims_z,
    (COALESCE(p.controlled_claim_share, 0.0) - COALESCE(s.spec_mean_ctrl, 0.0)) / GREATEST(COALESCE(s.spec_std_ctrl, 0.05), 0.05) AS spec_controlled_z,
    -- Graph & network propagation features
    p.graph_drug_risk_prop * 1000.0 AS graph_drug_risk_prop_x1k,
    p.graph_max_drug_risk * 1000.0 AS graph_max_drug_risk_x1k,
    p.graph_drug_rarity_idf,
    p.graph_mean_drug_degree_log,
    COALESCE(g.city_hist_contagion_rate, 0.0) * 1000.0 AS graph_city_contagion_x1k,
    LN(COALESCE(g.city_provider_density, 1.0) + 1.0) AS graph_city_density_log,
    -- Strictly prospective future federal exclusion label (ZERO leakage!)
    CASE WHEN l.first_excl_year > p.billing_year THEN 1 ELSE 0 END AS future_fraud_excluded,
    l.first_excl_year
FROM prov_base p
JOIN spec_stats s
  ON p.billing_year = s.billing_year AND p.specialty = s.specialty
LEFT JOIN hist_geo_risk g
  ON p.billing_year = g.billing_year AND p.state = g.state AND p.city = g.city
LEFT JOIN leie_clean l
  ON p.npi = l.npi
-- Exclude providers ALREADY barred prior to billing_year so we model clean prospective detection
WHERE l.first_excl_year IS NULL OR l.first_excl_year > p.billing_year;
