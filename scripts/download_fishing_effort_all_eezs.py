#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script name: download_fishing_effort.py

Purpose:
    Download GFW apparent fishing effort per EEZ per year and cache each
    EEZ-year as its own file. Nothing else -- no filtering, gridding or rasters.
    Re-running skips anything already cached, so new countries or years can be
    added later without re-downloading.

Output:
    One file per EEZ-year in cache_dir:
    fishing_effort_{territory}_eez{id}_{year}_res_{spatial_resolution}_by_{GROUP_BY}.parquet
    Rows = apparent fishing hours per grid cell per gear type (or flag) for that year.

Note (Dec 2026):
    GFW paused vessel-level 4Wings queries on 3 Nov 2026 ("Changes to Vessel
    Track Downloads and Vessel-Level API 4wings Reports"), so group_by="VESSEL_ID"
    currently returns a 404. Grouping by GEARTYPE (or FLAG) still gives fishing
    hours per grid cell. Switch GROUP_BY back to "VESSEL_ID" if/when it returns.
"""

# %% Packages

import os
import time
import asyncio
from pathlib import Path

import pandas as pd
import gfwapiclient as gfw
from dotenv import load_dotenv
import nest_asyncio

nest_asyncio.apply()

def run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)

load_dotenv()

# %% Config

COUNTRIES = ["ZAF", "NAM"]          # ISO3 codes
COUNTRIES = [
    # North Africa (Mediterranean / Atlantic / Red Sea)
    "MAR",  # Morocco
    "DZA",  # Algeria
    "TUN",  # Tunisia
    "LBY",  # Libya
    "EGY",  # Egypt

    # West & Central Africa (Atlantic)
    "MRT",  # Mauritania
    "SEN",  # Senegal
    "GMB",  # Gambia
    "GNB",  # Guinea-Bissau
    "GIN",  # Guinea
    "SLE",  # Sierra Leone
    "LBR",  # Liberia
    "CIV",  # Côte d'Ivoire
    "GHA",  # Ghana
    "TGO",  # Togo
    "BEN",  # Benin
    "NGA",  # Nigeria
    "CMR",  # Cameroon
    "GNQ",  # Equatorial Guinea
    "GAB",  # Gabon
    "COG",  # Republic of the Congo
    "COD",  # DR Congo
    "AGO",  # Angola

    # Southern Africa
    "NAM",  # Namibia
    "ZAF",  # South Africa
    "MOZ",  # Mozambique

    # East Africa (Indian Ocean / Red Sea)
    "TZA",  # Tanzania
    "KEN",  # Kenya
    "SOM",  # Somalia
    "DJI",  # Djibouti
    "ERI",  # Eritrea
    "SDN",  # Sudan

    # Island states
    "CPV",  # Cabo Verde
    "STP",  # São Tomé and Príncipe
    "MDG",  # Madagascar
    "COM",  # Comoros
    "MUS",  # Mauritius
    "SYC",  # Seychelles
]



start_year = 2024
end_year = 2024
spatial_resolution = "HIGH"         # LOW (0.1 deg) or HIGH (0.01 deg)
GROUP_BY = "GEARTYPE"               # "GEARTYPE" or "FLAG" (VESSEL_ID currently paused by GFW)

cache_dir = Path(os.environ.get("FISHING_EFFORT_CACHE_DIR", "outputs/fishing_effort_cache"))
cache_dir.mkdir(parents=True, exist_ok=True)

max_retries = 3

def cache_file_for(eez_id, year):
    name = eez_names[eez_id]
    return cache_dir / f"fishing_effort_{name}_eez{eez_id}_{year}_res_{spatial_resolution}_by_{GROUP_BY}.parquet"

# %% Connect to GFW

gfw_client = gfw.Client(access_token=os.environ.get("GFW_API_ACCESS_TOKEN"))

# %% Find EEZ ids for the chosen countries (check the printed table)

# Older gfwapiclient versions can't filter by iso3 in the request,
# so get the full EEZ list and filter it here
eez_df = run(gfw_client.references.get_eez_regions()).df()
eez_df = eez_df[eez_df["iso3"].isin(COUNTRIES)]

# SA returns two EEZs: 8396 mainland, 8384 Prince Edward Islands
# Uncomment to skip the Prince Edward Islands
eez_df = eez_df[eez_df["id"] != "8384"]

print(eez_df[["id", "label", "iso3", "territory1"]])

eez_ids = eez_df["id"].astype(str).tolist()

# Name used in the file names: territory1 (e.g. "South Africa", "Prince Edward
# Islands", "Namibia") with spaces -> underscores, so SA mainland and PEI differ
eez_names = dict(zip(eez_df["id"].astype(str),
                     eez_df["territory1"].str.replace(" ", "_")))

# %% Download: one request per EEZ per year

t_start = time.time()

for eez_id in eez_ids:
    for year in range(start_year, end_year + 1):

        cache_file = cache_file_for(eez_id, year)

        if cache_file.exists():
            print(f"EEZ {eez_id} {year}: already cached")
            continue

        region = {"dataset": "public-eez-areas", "id": eez_id}

        for attempt in range(1, max_retries + 1):
            try:
                print(f"EEZ {eez_id} {year}: downloading (attempt {attempt})")
                t0 = time.time()

                report = run(gfw_client.fourwings.create_fishing_effort_report(
                    spatial_resolution=spatial_resolution,
                    temporal_resolution="YEARLY",
                    group_by=GROUP_BY,
                    start_date=f"{year}-01-01",
                    end_date=f"{year}-12-31",
                    region=region,
                ))
                df = report.df()
                df["eez_id"] = eez_id
                df["eez_name"] = eez_names[eez_id]
                df.to_parquet(cache_file, index=False)
                print(f"EEZ {eez_id} {year}: saved {len(df):,} rows in {time.time() - t0:.0f} s")
                time.sleep(60)   # cooldown between requests
                break

            except Exception as e:
                print(f"EEZ {eez_id} {year}: error - {e}")
                if "404" in str(e):
                    print("404 = feature not available on GFW's side, retrying won't help")
                    break
                wait = 180 if ("429" in str(e) or "timed out" in str(e).lower()) else 60
                if attempt < max_retries:
                    print(f"Retrying in {wait} s")
                    time.sleep(wait)
                else:
                    print(f"EEZ {eez_id} {year}: FAILED - re-run the script to retry")

print(f"Total download time: {(time.time() - t_start) / 60:.1f} min")

# %% Summary: what's missing

missing = [(e, y) for e in eez_ids for y in range(start_year, end_year + 1)
           if not cache_file_for(e, y).exists()]
print(f"Missing EEZ-years: {missing if missing else 'none'}")