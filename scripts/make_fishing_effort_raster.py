#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script name: make_fishing_effort_raster.py

Purpose:
    Combine all cached fishing effort .pkl files (from download_fishing_effort.py)
    and write one GeoTIFF of total apparent fishing hours per grid cell
    (all gear types, SUM over everything in the folder).
"""

# %% Packages

import os
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from dotenv import load_dotenv

load_dotenv()

# %% Config

cache_dir = Path(os.environ.get("FISHING_EFFORT_CACHE_DIR", "outputs/fishing_effort_cache"))
raster_dir = Path(os.environ.get("FISHING_EFFORT_RASTER_DIR", "outputs/rasters"))
raster_dir.mkdir(parents=True, exist_ok=True)

spatial_resolution = "HIGH"     # must match the downloaded files
GROUP_BY = "GEARTYPE"

# Fixed grid extent for Africa (degrees) -- fixed so every output lines up
xmin_fixed, xmax_fixed = -32.0, 75.0
ymin_fixed, ymax_fixed = -52.0, 40.0

# %% Load and combine all cached files

files = sorted(cache_dir.glob(f"*_res_{spatial_resolution}_by_{GROUP_BY}.parquet"))
print(f"{len(files)} files found")

df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
print(df.columns.tolist())
print(f"{len(df):,} rows, years: {sorted(df['date'].unique())}")

# %% Drop cells reported by two neighbouring EEZs

n_before = len(df)
df = df.drop_duplicates(subset=["lat", "lon", "gear_type", "date"])
print(f"Dropped {n_before - len(df):,} duplicate boundary rows")

# %% Sum all fishing hours per grid cell (all gear types, all years in the folder)

df_cells = df.groupby(["lon", "lat"], as_index=False).agg(fishing_hours=("hours", "sum"))
print(f"{len(df_cells):,} cells with fishing effort, total {df_cells['fishing_hours'].sum():,.0f} hours")

# %% Put cells onto the fixed grid

res_deg = {"LOW": 0.1, "HIGH": 0.01}[spatial_resolution]

nx = int(round((xmax_fixed - xmin_fixed) / res_deg)) + 1
ny = int(round((ymax_fixed - ymin_fixed) / res_deg)) + 1

# Row/column of each cell (row 0 = north)
col = np.round((df_cells["lon"].values - xmin_fixed) / res_deg).astype(int)
row = np.round((ymax_fixed - df_cells["lat"].values) / res_deg).astype(int)

inside = (col >= 0) & (col < nx) & (row >= 0) & (row < ny)
print(f"Cells outside the grid extent: {(~inside).sum():,}")

raster = np.full((ny, nx), np.nan, dtype="float32")
raster[row[inside], col[inside]] = df_cells["fishing_hours"].values[inside]

# Same convention as the old SA script (lon/lat treated as cell centres)
transform = from_origin(xmin_fixed - res_deg / 2, ymax_fixed + res_deg / 2, res_deg, res_deg)

# %% Write GeoTIFF

output_file = raster_dir / f"fishing_hours_ALL_GEAR_res_{spatial_resolution}_SUM.tif"

with rasterio.open(output_file, "w", driver="GTiff", height=ny, width=nx, count=1,
                   dtype="float32", crs="EPSG:4326", transform=transform,
                   compress="deflate", nodata=np.nan) as dst:
    dst.write(raster, 1)

    # Exact stats so QGIS shows the right range for this sparse raster
    valid = raster[~np.isnan(raster)]
    dst.update_tags(1,
                    STATISTICS_MINIMUM=str(float(valid.min())),
                    STATISTICS_MAXIMUM=str(float(valid.max())),
                    STATISTICS_MEAN=str(float(valid.mean())),
                    STATISTICS_STDDEV=str(float(valid.std())))

print("Saved:", output_file)
