"""Download and convert 2021-2022 CMS Medicare Part D (~51M real rows) + HHS OIG LEIE fraud list.

Converts raw multi-GB CMS Part D Prescriber CSVs and the federal OIG LEIE Exclusion List
into lean ZSTD-compressed Parquet files queried out-of-core by DuckDB.

Usage:
    python scripts/download_cms_data.py --years 2021 2022
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import duckdb

LEIE_URL = "https://oig.hhs.gov/exclusions/downloadables/UPDATED.csv"
CMS_PARTD_URLS = {
    2021: "https://data.cms.gov/sites/default/files/2024-05/43359391-e7fa-40b9-9bd4-5dc295e18712/MUP_DPR_RY24_P04_V10_DY21_NPIBN.csv",
    2022: "https://data.cms.gov/sites/default/files/2024-05/18f82097-61a6-4889-9941-9a0b6ad7523c/MUP_DPR_RY24_P04_V10_DY22_NPIBN.csv",
    2023: "https://data.cms.gov/sites/default/files/2025-04/0d5915ce-002c-4d87-bde8-24ffb08bb6cc/MUP_DPR_RY25_P04_V10_DY23_NPIBN.csv",
}


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"[skip] Already present: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url} -> {dest}")
    subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(dest), url], check=True)


def convert_leie_to_parquet(csv_path: Path, parquet_path: Path) -> int:
    t0 = time.time()
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    query = f"""
    COPY (
        SELECT
            TRIM(NPI) AS npi,
            TRIM(EXCLTYPE) AS excl_type,
            TRY_CAST(SUBSTR(TRIM(EXCLDATE), 1, 4) AS INTEGER) AS excl_year,
            TRY_CAST(SUBSTR(TRIM(EXCLDATE), 5, 2) AS INTEGER) AS excl_month,
            TRIM(EXCLDATE) AS excl_date_raw,
            TRIM(REINDATE) AS rein_date_raw,
            TRIM(SPECIALTY) AS leie_specialty,
            TRIM(STATE) AS leie_state,
            CASE
                WHEN EXCLTYPE IN ('1128a1', '1128a3', '1128a4', '1128b1', '1128b7') THEN 1
                ELSE 0
            END AS is_core_fraud_statute
        FROM read_csv('{csv_path.as_posix()}', header=true, all_varchar=true, ignore_errors=true)
        WHERE LENGTH(TRIM(NPI)) = 10
          AND TRIM(NPI) != '0000000000'
          AND TRY_CAST(SUBSTR(TRIM(EXCLDATE), 1, 4) AS INTEGER) IS NOT NULL
    ) TO '{parquet_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """
    con.execute(query)
    n_rows = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{parquet_path.as_posix()}')").fetchone()[0])
    con.close()
    print(f"[done] {parquet_path.name}: {n_rows:,} NPI-matched federal exclusions in {time.time() - t0:.1f}s")
    return n_rows


def convert_cms_year_to_parquet(year: int, csv_path: Path, parquet_path: Path) -> int:
    t0 = time.time()
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    con.execute("PRAGMA threads=4;")
    con.execute("PRAGMA memory_limit='6GB';")
    query = f"""
    COPY (
        SELECT
            {int(year)} AS billing_year,
            TRIM(Prscrbr_NPI) AS npi,
            UPPER(TRIM(Prscrbr_City)) AS city,
            UPPER(TRIM(Prscrbr_State_Abrvtn)) AS state,
            TRIM(Prscrbr_Type) AS specialty,
            UPPER(TRIM(Brnd_Name)) AS brand_name,
            UPPER(TRIM(Gnrc_Name)) AS generic_name,
            TRY_CAST(Tot_Clms AS DOUBLE) AS tot_clms,
            TRY_CAST(Tot_30day_Fills AS DOUBLE) AS tot_30day_fills,
            TRY_CAST(Tot_Day_Suply AS DOUBLE) AS tot_day_supply,
            TRY_CAST(Tot_Drug_Cst AS DOUBLE) AS tot_drug_cost,
            TRY_CAST(Tot_Benes AS DOUBLE) AS tot_benes,
            CASE WHEN UPPER(TRIM(Brnd_Name)) != UPPER(TRIM(Gnrc_Name)) THEN 1 ELSE 0 END AS is_brand,
            CASE
                WHEN UPPER(Gnrc_Name) LIKE '%OXYCODONE%'
                  OR UPPER(Gnrc_Name) LIKE '%HYDROCODONE%'
                  OR UPPER(Gnrc_Name) LIKE '%FENTANYL%'
                  OR UPPER(Gnrc_Name) LIKE '%MORPHINE%'
                  OR UPPER(Gnrc_Name) LIKE '%HYDROMORPHONE%'
                  OR UPPER(Gnrc_Name) LIKE '%TRAMADOL%'
                  OR UPPER(Gnrc_Name) LIKE '%METHADONE%'
                  OR UPPER(Gnrc_Name) LIKE '%ALPRAZOLAM%'
                  OR UPPER(Gnrc_Name) LIKE '%AMPHETAMINE%'
                  OR UPPER(Gnrc_Name) LIKE '%BUPRENORPHINE%'
                  OR UPPER(Gnrc_Name) LIKE '%GABAPENTIN%'
                THEN 1 ELSE 0
            END AS is_controlled_watch
        FROM read_csv('{csv_path.as_posix()}', header=true, all_varchar=true, ignore_errors=true)
        WHERE LENGTH(TRIM(Prscrbr_NPI)) = 10
          AND TRY_CAST(Tot_Clms AS DOUBLE) > 0
    ) TO '{parquet_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 250000);
    """
    con.execute(query)
    n_rows = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{parquet_path.as_posix()}')").fetchone()[0])
    con.close()
    size_mb = parquet_path.stat().st_size / 1e6
    print(f"[done] {parquet_path.name}: {n_rows:,} rows ({size_mb:.1f} MB) in {time.time() - t0:.1f}s")
    return n_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & convert CMS Part D + OIG LEIE datasets.")
    parser.add_argument("--years", nargs="+", type=int, default=[2021, 2022])
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--remove-raw-csv", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    proc_dir = root / "data" / "processed"

    if not args.skip_download:
        download_file(LEIE_URL, raw_dir / "oig_leie_updated.csv")
        for yr in args.years:
            download_file(CMS_PARTD_URLS[yr], raw_dir / f"cms_partd_{yr}.csv")

    convert_leie_to_parquet(raw_dir / "oig_leie_updated.csv", proc_dir / "oig_leie.parquet")

    total_rows = 0
    for yr in args.years:
        csv_p = raw_dir / f"cms_partd_{yr}.csv"
        pq_p = proc_dir / f"cms_partd_{yr}.parquet"
        if pq_p.exists():
            con = duckdb.connect()
            n_rows = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{pq_p.as_posix()}')").fetchone()[0])
            con.close()
            print(f"[skip] {pq_p.name} already exists ({n_rows:,} rows)")
            total_rows += n_rows
        else:
            total_rows += convert_cms_year_to_parquet(yr, csv_p, pq_p)
            if args.remove_raw_csv and csv_p.exists():
                csv_p.unlink()

    print(f"\n=== TOTAL REAL CMS MEDICARE PART D ROWS READY IN PARQUET: {total_rows:,} ===")


if __name__ == "__main__":
    main()
