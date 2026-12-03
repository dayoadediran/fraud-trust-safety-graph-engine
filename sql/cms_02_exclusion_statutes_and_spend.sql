-- cms_02_exclusion_statutes_and_spend.sql
-- Breaks down real HHS OIG exclusion statutes matched to active 2021-2022 Medicare Part D prescribers,
-- showing which federal fraud categories drive the largest pre-exclusion Medicare drug spend.

WITH provider_spend AS (
    SELECT
        npi,
        SUM(tot_drug_cost) AS total_spend_2yr,
        SUM(tot_clms) AS total_claims_2yr,
        AVG(CASE WHEN is_controlled_watch = 1 THEN 1.0 ELSE 0.0 END) AS controlled_line_share
    FROM cms_all
    GROUP BY npi
),
leie_future AS (
    SELECT
        npi,
        MIN(excl_year) AS first_excl_year,
        ANY_VALUE(excl_type) AS excl_type
    FROM oig_leie
    WHERE excl_year >= 2022
    GROUP BY npi
)
SELECT
    l.excl_type,
    CASE l.excl_type
        WHEN '1128a1' THEN 'Program-Related Fraud Conviction (Medicare/Medicaid)'
        WHEN '1128a2' THEN 'Patient Abuse or Neglect Conviction'
        WHEN '1128a3' THEN 'Felony Healthcare Fraud Conviction'
        WHEN '1128a4' THEN 'Controlled Substance Felony Conviction'
        WHEN '1128b4' THEN 'State License Revocation / Suspension'
        WHEN '1128b1' THEN 'Misdemeanor Healthcare Fraud'
        ELSE 'Other Federal Exclusion Statute'
    END AS statute_description,
    COUNT(*) AS excluded_active_prescribers,
    ROUND(SUM(p.total_spend_2yr) / 1e6, 2) AS pre_exclusion_medicare_spend_mm,
    ROUND(AVG(p.total_spend_2yr) / 1e3, 1) AS avg_spend_per_provider_k,
    ROUND(100.0 * AVG(p.controlled_line_share), 2) AS avg_controlled_drug_share_pct
FROM leie_future l
JOIN provider_spend p ON l.npi = p.npi
GROUP BY l.excl_type
ORDER BY excluded_active_prescribers DESC
LIMIT 10;
