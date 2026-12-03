-- cms_01_scale_and_fraud_lag.sql
-- Out-of-core DuckDB aggregation across ~51 MILLION real CMS Medicare Part D rows (2021-2022)
-- joined to the federal HHS OIG LEIE exclusion list to quantify scale and real Fraud Detection Lag.

WITH provider_years AS (
    SELECT
        billing_year,
        npi,
        SUM(tot_clms) AS total_claims,
        SUM(tot_drug_cost) AS total_drug_cost,
        COUNT(*) AS drug_lines
    FROM cms_all
    GROUP BY billing_year, npi
),
leie_dedup AS (
    SELECT
        npi,
        MIN(excl_year) AS first_excl_year,
        MAX(is_core_fraud_statute) AS is_core_fraud
    FROM oig_leie
    GROUP BY npi
),
joined AS (
    SELECT
        p.billing_year,
        p.npi,
        p.drug_lines,
        p.total_claims,
        p.total_drug_cost,
        l.first_excl_year,
        CASE WHEN l.first_excl_year > p.billing_year THEN 1 ELSE 0 END AS excluded_future,
        CASE WHEN l.first_excl_year > p.billing_year THEN l.first_excl_year - p.billing_year END AS lag_years
    FROM provider_years p
    LEFT JOIN leie_dedup l ON p.npi = l.npi
)
SELECT
    billing_year,
    SUM(drug_lines) AS total_provider_drug_rows,
    COUNT(*) AS unique_prescribers,
    ROUND(SUM(total_claims) / 1e6, 2) AS total_claims_millions,
    ROUND(SUM(total_drug_cost) / 1e9, 2) AS total_medicare_spend_billions,
    SUM(excluded_future) AS future_oig_excluded_providers,
    ROUND(10000.0 * AVG(excluded_future), 2) AS future_exclusion_rate_bps,
    ROUND(SUM(CASE WHEN excluded_future = 1 THEN total_drug_cost ELSE 0 END) / 1e6, 2) AS future_excluded_spend_mm,
    ROUND(AVG(lag_years), 2) AS avg_detection_lag_years,
    ROUND(100.0 * AVG(CASE WHEN lag_years >= 2 THEN 1.0 WHEN lag_years IS NOT NULL THEN 0.0 END), 1) AS pct_caught_2plus_years_later
FROM joined
GROUP BY billing_year
ORDER BY billing_year;
