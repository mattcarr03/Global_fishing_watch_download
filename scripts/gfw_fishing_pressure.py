#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""

Script name: gfw_fishing_pressure.py

Purpose of script:
    Create a raster of apparent fishing effort across South Africa's maritime
    domain (shore to EEZ edge). Each grid cell contains the mean annual 
    apparent fishing hours: the time-normalised sum of fishing hours
    per grid cell, optionally filtered by gear type and country flag -- an
    intensity measure of apparent fishing activity.

Author:
    Matthew Carr, Jock Currie, Claude

Date Created:
    23-03-2026

Notes:
    Extended notes on parameter choices, data source decisions, vessel type filtering,
    and known limitations are in docs/fishing_pressures_README.md.

## Method:
    Uses fetch_fishing_pressure() (GFW_API_functions.py), which wraps GFW's
    fourwings.create_fishing_effort_report -- the apparent-fishing-effort
    equivalent of the AIS presence report used by gfw_vessel_activity.py.
    Returns apparent fishing hours per vessel per grid cell, with self-reported
    gear type and flag.
    [Corrected 2026-09-29: this header previously described gfw_vessel_activity.py
    (marine vessel traffic / gfw_ais_presence) rather than this script -- looks
    like it was copied over when this script was created and never updated.]

"""

##############################################################################################
### packages

import gfwapiclient as gfw
from dotenv import load_dotenv
import asyncio
import os
import re
import geopandas as gpd
import pandas as pd
import numpy as np
from shapely import box
import rasterio
from rasterio.transform import from_origin
import time
import json
from pathlib import Path
import urllib.request
from dateutil.relativedelta import relativedelta
from datetime import timedelta
from GFW_API_functions import fetch_fishing_pressure
from GFW_fishing_pressure_functions import filter_by_gear_type, filter_by_flag

# Load .env now, before Config variables below, so machine-specific overrides
# (DATA_DIR, FISHING_PRESSURE_CACHE_DIR, FISHING_PRESSURE_RASTER_DIR) are picked up
load_dotenv()

###############################################################################
# Config variables - to edit
###############################################################################

### Root folder externally-supplied input files (e.g. coastline_file,
### RING_FENCE_file below) are recursively searched under -- see
### find_data_file()/find_all_data_files(). Overridable per machine via
### DATA_DIR in .env (falls back to the project-relative "data" folder if
### unset) -- e.g. point it at a folder containing a symlink to wherever the
### data actually lives; the recursive search finds files regardless of
### subfolder structure either way.
DATA_DIR = os.environ.get("DATA_DIR", "data")

### Setting the time period
# !Only whole calendar years are supported.!
start_date = "2017-01-01"
#start_date = "2024-01-01" # TEST RUN value: restricts to two complete years (2024-2025)
end_date = "2025-12-31"

### Spatial Resolution (can be LOW (0.1 degree) or HIGH (0.01 degrees)
spatial_resolution = "HIGH"

### Temporal Resolution
temporal_resolution = "MONTHLY" # YEARLY, MONTHLY, DAILY

### The area of the pressure map (test is small region used in development,
### eez for the whole region around South Africa)
REGION = "EEZ"   # options: "TEST", "EEZ"
# REGION = "TEST"   # options: "TEST", "EEZ"

### Size of the test region
lon_min=16; lon_max=19
lat_min=-36;lat_max=-33 

### Method of creating pressure map
METHOD = "SUM" # options "MEAN", "SUM"

### Upper percentile (of valid cells) the output raster's QGIS style (.qml) is
### colour-stretched to -- clips only the long right tail of rare extreme
### outliers, not the (meaningful, real-zero) low end. See write_qml_style().
QML_UPPER_PERCENTILE_CLIP = 98

### Exclude a certain vessel type for example vessel activity without fishing vessels
GEAR_TYPE = "SQUID_JIGGER" # options "ALL_FISHING","TRAWLERS","SET_LONGLINES", "POLE_AND_LINE", "DRIFTING_LONGLINES", 
                 #          "SQUID_JIGGER"
                 #
                 # list example -  ["TRAWLERS", "SET_LONGLINES"]

### Filter by country flag
FLAG = "ALL_FLAGS" # option "ALL_FLAGS", "ZAF", "CHN", "NOR", "KOR", "VUT", "UKR"

### Using the ringfence to mask fishing effort
### Particularly useful for trawling quick filter for false positive fishing pressure
### requires a spatial vector file of the fisheries ring fence
### WARNING: the ring fence is a trawl-permitted-area boundary -- only meaningful
### when GEAR_TYPE is trawling-related (e.g. "TRAWLERS"). Leaving RING_FENCE = True
### for any other GEAR_TYPE (e.g. "DRIFTING_LONGLINES", "ALL_FISHING") masks that
### gear's effort against a boundary that has nothing to do with it, and doesn't
### make sense.
RING_FENCE = False #options "True", "False"
### Path to ring fence shape file
### RING_FENCE_file is now located via find_data_file() under DATA_DIR when needed (see ring-fence filter section below)
# RING_FENCE_file = "/home/matthew/gitlab/gfw-testing/scripts/outputs/Trawl_Ring_Fence_v2025.shp"

### Add coastline mask to remove AIS presence on land, if none then built coastline from geopandas is used
COASTLINE_FILE = "USER_COASTLINE" #options "NONE", "GENERIC_COASTLINE", "USER_COASTLINE"
###   "NONE"              -> no coastline filtering at all
###   "GENERIC_COASTLINE" -> built-in Natural Earth 10m land polygons (downloaded
###                          and cached on first use); points on land are removed
###   "USER_COASTLINE"    -> user-supplied file (here the buffered mainland RSA
###                          EEZ); only points inside the polygon are kept
### coastline_file is now located via find_data_file() under DATA_DIR when needed (see coastline filter section below)

# Directory to store cached folders. Overridable per machine via
# FISHING_PRESSURE_CACHE_DIR / FISHING_PRESSURE_RASTER_DIR in .env (falls back
# to a project-relative outputs/ folder if unset) -- e.g. Matthew can point
# these at his external drive from his own .env without touching this script.
cache_dir = Path(os.environ.get("FISHING_PRESSURE_CACHE_DIR", "outputs/GFW_fishing_pressure/"))
raster_dir = Path(os.environ.get("FISHING_PRESSURE_RASTER_DIR", "outputs/GFW_fishing_pressure/"))

### SWITCH: whether to also cache each year's combined/aggregated fishing effort
### dataframe (fishing_effort_dataframe_{year}_...pkl), on top of the monthly
### cache files it's built from. Off by default -- benchmarked on the real
### full-EEZ cache (/media/jock/Elements/.../Fishing_pressure_cache_dataframes,
### all 9 years 2017-2025): rebuilding every year's annual dataframe from its 12
### monthly files instead of reading the cached annual file cost only 0.59s in
### total across all 9 years combined (~0.065s/year) -- trivial next to a run's
### ~60s-per-month API cooldowns -- while the annual files added 76% on top of
### the monthly files' total size (112.8MB monthly vs 85.8MB annual, close to
### doubling storage). Monthly-level caching (resumability) is unaffected either
### way and always happens regardless of this switch. Turn this on only if
### annual-file caching turns out to matter for some other reason.
CACHE_ANNUAL_FISHING_DATA = False # options "True", "False"

### Number of retries
max_retries = 3     # how many times to retry for connection errors (Must be at least EMPTY_RETRIES+1 )
EMPTY_RETRIES = 1   # how many times to retry an empty result before giving up on the month


### Number of months per year allowed to be missing (failed all retries) before
### the script raises an error rather than silently proceeding with a partial
### year. 0 = any missing month halts the script; raise this to knowingly
### tolerate a partial year.
### [Added 2026-09-29: this script previously just skipped a year silently
### (print + continue) if any months were missing, unlike gfw_vessel_activity.py
### which has always raised loudly here -- brought in line with that.]
MAX_MISSING_MONTHS = 0

###############################################################################
# Different region that can be used either a smaller custom region or the eez
# from gfw datasets ?or a custom shp file? 
###############################################################################

if REGION == "TEST":
    
    region_gdf = gpd.GeoDataFrame(
        geometry=[box(lon_min, lat_min, lon_max, lat_max)],
        crs="EPSG:4326",
    )
    
    geojson = region_gdf.geometry.iloc[0].__geo_interface__
    region = None
    region_name = "test_region"

elif REGION == "EEZ":
    
    # Option 1: use EEZ dataset (recommended if using GFW region API)
    geojson = None  # important
    region = {
        "dataset": "public-eez-areas",
        "id": "8396",  # South Africa EEZ
    }
    region_name = "sa_eez"

else:
    raise ValueError(f"Unknown REGION: {REGION}")
    
###############################################################################
# Authentication loading tokens for the api
###############################################################################

# .env was already loaded above (before Config variables), so DATA_DIR/cache_dir/
# raster_dir overrides are picked up too -- no need to call load_dotenv() again here

# Loads in the access token stored in .env (new users )
access_token = os.environ.get("GFW_API_ACCESS_TOKEN")

# Completes the authentication to access gfw datasets
gfw_client = gfw.Client(
    access_token=access_token,
)


###############################################################################
# Only whole calendar years are supported. Outputs are annual values and the
# monthly caches are named by YYYY-MM, so a partial year or month would be
# mixed with full years and could be silently reused by later runs.
###############################################################################
_start, _end = pd.Timestamp(start_date), pd.Timestamp(end_date)
if (_start.month, _start.day) != (1, 1) or (_end.month, _end.day) != (12, 31):
    raise ValueError(
        f"start_date ({start_date}) must be 1 January and end_date ({end_date}) "
        "must be 31 December: only whole calendar years are supported."
    )
###############################################################################
### Functions to locate externally-supplied input files (e.g. coastline_file,
# RING_FENCE_file) by recursively searching under DATA_DIR for a filename
# matching a regex (anchor with ^...$), rather than relying on a
# fixed/hardcoded path -- so the script keeps working regardless of which
# subfolder of DATA_DIR a file lives in, and survives DATA_DIR being
# reorganised, or mounted/symlinked differently, on another machine.
# followlinks=True so a symlinked folder placed inside DATA_DIR (e.g. a link
# to a shared drive) is actually descended into -- os.walk does not follow
# directory symlinks by default.
###############################################################################

def find_all_data_files(data_root, pattern):
    """Recursively find every file under data_root matching a regex (anchor with ^...$)."""
    regex = re.compile(pattern)
    return sorted(
        os.path.join(dirpath, f)
        for dirpath, _, filenames in os.walk(data_root, followlinks=True)
        for f in filenames if regex.match(f)
    )

def find_data_file(data_root, pattern):
    """Recursively find exactly one file under data_root matching a regex (anchor with ^...$)."""
    matches = find_all_data_files(data_root, pattern)
    if not matches:
        raise FileNotFoundError(f"No file matching {pattern!r} found under {data_root}")
    if len(matches) > 1:
        raise ValueError(f"Multiple files matching {pattern!r} found under {data_root}: {matches}")
    return matches[0]

###############################################################################
### Function to generate all the months between selected dates used in the sub
### loop.
###############################################################################

def year_ranges(start_date, end_date):
    start = pd.to_datetime(start_date) 
    end = pd.to_datetime(end_date) 
    years = range(start.year, end.year + 1) 
    ranges = [] 
    for y in years: 
        yr_start = max(start, pd.Timestamp(f"{y}-01-01")) 
        yr_end = min(end, pd.Timestamp(f"{y}-12-31")) 
        ranges.append((yr_start.date(), yr_end.date()))
        
    return ranges

###############################################################################
### Function to generate all the months between selected dates used in the sub 
### loop.
###############################################################################

def month_ranges(start_date, end_date):
    """Generate (month_start, month_end) string tuples between start and end dates."""
    current = pd.to_datetime(start_date).replace(day=1)
    end = pd.to_datetime(end_date)

    while current <= end:
        month_end = (current + relativedelta(months=1)) - timedelta(days=1)
        month_end = min(month_end, end)  # clamp to end_date
        yield current.strftime("%Y-%m-%d"), month_end.strftime("%Y-%m-%d")
        current += relativedelta(months=1)

###############################################################################
### Function to check data completeness for a year -- returns the month-start
### strings with no cached monthly fishing-effort file, i.e. months that failed
### all retries (or haven't been fetched yet). Checking cache-file presence
### rather than tracking failures live also catches a year that was already
### cached as incomplete in a previous run, not just months that fail in this
### run. [Added 2026-09-29, matching gfw_vessel_activity.py's function of the
### same name.]
###############################################################################

def get_missing_months(yr_start, yr_end, cache_dir, spatial_resolution, region_label):
    missing = []
    for mo_start, mo_end in month_ranges(yr_start, yr_end):
        cache_month_file = (
            cache_dir / f"fishing_effort_dataframe_{mo_start[:7]}_res_{spatial_resolution}_region_{region_label}.pkl")
        if not os.path.exists(cache_month_file):
            missing.append(mo_start)
    return missing

###############################################################################
### This function also for the functions to be run in an Ipython kernel
###############################################################################

import nest_asyncio
nest_asyncio.apply()

def run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)

###############################################################################
### Function to write a QGIS .qml style sidecar next to a raster output, so it
# displays consistently -- and with the correct value range -- every time it's
# opened, rather than relying on QGIS's own fast/approximate statistics, which
# badly undersample a sparse raster like this one (see docs/fishing_pressures_README.md).
# Classification stretches from the raster's true minimum (usually 0, a real
# value -- absence of activity, not an outlier) to the QML_UPPER_PERCENTILE_CLIP
# percentile of valid cells, clipping only the long right tail of rare extreme
# outliers rather than the meaningful low end, using a sequential YlOrRd colour
# ramp. Follows the project's QGIS style-sidecar convention (see CLAUDE.md):
# same basename as the raster with the extension replaced (foo.tif -> foo.qml),
# not appended. Hand-written XML rather than a PyQGIS dependency -- validated
# by round-tripping through a real QGIS install (loadNamedStyle) during
# development; QGIS is not a runtime dependency of this script.
###############################################################################

def write_qml_style(output_file, raster, upper_percentile=98, n_stops=6):
    valid = raster[~np.isnan(raster)]
    if valid.size == 0:
        return
    vmin = float(valid.min())
    vmax = float(np.percentile(valid, upper_percentile))
    if vmax <= vmin:
        vmax = float(valid.max())

    # YlOrRd sequential colour ramp (ColorBrewer) -- matches QGIS's built-in ramp of the same name
    ramp_stops = [
        (0.0, "#ffffb2"), (0.2, "#fed976"), (0.4, "#feb24c"),
        (0.6, "#fd8d3c"), (0.8, "#f03b20"), (1.0, "#bd0026"),
    ]

    def interp_color(frac):
        lo = max((s for s in ramp_stops if s[0] <= frac), key=lambda s: s[0])
        hi = min((s for s in ramp_stops if s[0] >= frac), key=lambda s: s[0])
        if lo[0] == hi[0]:
            return lo[1]
        t = (frac - lo[0]) / (hi[0] - lo[0])
        lo_rgb = tuple(int(lo[1][j:j + 2], 16) for j in (1, 3, 5))
        hi_rgb = tuple(int(hi[1][j:j + 2], 16) for j in (1, 3, 5))
        rgb = tuple(round(lo_rgb[k] + (hi_rgb[k] - lo_rgb[k]) * t) for k in range(3))
        return "#%02x%02x%02x" % rgb

    items_xml = "\n".join(
        f'          <item alpha="255" value="{vmin + (vmax - vmin) * i / (n_stops - 1)}" '
        f'color="{interp_color(i / (n_stops - 1))}" label="{vmin + (vmax - vmin) * i / (n_stops - 1):.2f}"/>'
        for i in range(n_stops)
    )

    qml = f"""<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34" styleCategories="AllStyleCategories">
  <pipe>
    <rasterrenderer type="singlebandpseudocolor" band="1" classificationMin="{vmin}" classificationMax="{vmax}" alphaBand="-1" nodataColor="" opacity="1">
      <minMaxOrigin>
        <limits>CumulativeCut</limits>
        <extent>WholeRaster</extent>
        <statAccuracy>Exact</statAccuracy>
        <cumulativeCutLower>0</cumulativeCutLower>
        <cumulativeCutUpper>{upper_percentile / 100}</cumulativeCutUpper>
        <stdDevFactor>2</stdDevFactor>
      </minMaxOrigin>
      <rastershader>
        <colorrampshader colorRampType="INTERPOLATED" classificationMode="1" clip="0" minimumValue="{vmin}" maximumValue="{vmax}" labelPrecision="2">
{items_xml}
        </colorrampshader>
      </rastershader>
    </rasterrenderer>
    <rasterresampler maxOversampling="2"/>
  </pipe>
</qgis>
"""
    qml_file = output_file.with_suffix(".qml")
    qml_file.write_text(qml)
    print(f"Saved QGIS style: {qml_file}")

###############################################################################
### Start loop
###############################################################################

time_range = year_ranges(start_date, end_date)

#Lists to be filled within the loop
fishing_pressure_df_all_years = []

# Start the "outer" per year loop  
for yr_start, yr_end in time_range:
       
    print(f"Running report for: {yr_start} to {yr_end}")
        
    cached_ais_file = (cache_dir /f"fishing_effort_dataframe_{yr_start.year}_res_{spatial_resolution}_region_{REGION}.pkl")

    ### Check for cached data (only if CACHE_ANNUAL_FISHING_DATA is on -- see switch above)
    if CACHE_ANNUAL_FISHING_DATA and os.path.exists(cached_ais_file):
        print("Loading cached data")
        df_fishing_pressure = pd.read_pickle(cached_ais_file)

        # Data completeness check -- even though this year is cached, verify it
        # isn't a partial year cached from an earlier run where some months
        # failed all retries.
        months_missing = get_missing_months(yr_start, yr_end, cache_dir, spatial_resolution, REGION)
        if len(months_missing) > MAX_MISSING_MONTHS:
            raise RuntimeError(
                f"Year {yr_start.year}: {len(months_missing)} month(s) missing from the cached fishing "
                f"effort data ({months_missing}) -- exceeds MAX_MISSING_MONTHS={MAX_MISSING_MONTHS}. "
                "Aborting before this year's data is used further, to avoid silently proceeding with "
                "an incomplete output. Delete the year's cache file to force a re-fetch of the missing "
                "months, or raise MAX_MISSING_MONTHS to knowingly proceed with a partial year."
            )
    else:
        print("Running AIS api requests")
        
        #To store the monthly dataframes
        monthly_frames = []
        #To store any error messages
        err= ''
        
        #Start "inner loop" one API call per month
        for mo_start, mo_end in month_ranges(yr_start, yr_end):
            
            # Building file name for cache
            cache_month_file = (
                cache_dir /f"fishing_effort_dataframe_{mo_start[:7]}_res_{spatial_resolution}_region_{REGION}.pkl")
            
            # Check and re used cached month if it exists (
            if os.path.exists(cache_month_file):
                print(f"  Loading cached month {mo_start}")
                monthly_frames.append(pd.read_pickle(cache_month_file))
                continue

            # If no files cached create a new, empty dataframe 
            df_month = None
            n_empty = 0
            
            # Start the API request plus fail safes
            for attempt in range(max_retries):
                df_month = None
                err = ''
                
                try:
                    # Running the GFW AIS presence function 
                    print(f"Running AIS api {mo_start}")
                    df_month = run(fetch_fishing_pressure(mo_start, mo_end, gfw_client, 
                                                  spatial_resolution, temporal_resolution, region, geojson))
                    
                    # Check to prevent empty dataframes being cached
                    if len(df_month) > 0:
                        print(f"Success for {mo_start} ({len(df_month)} rows)")
                        time.sleep(60)   # cooldown after success
                        break
                    
                    # Empty result: retry up to EMPTY_RETRIES times, then give up on this month
                    n_empty += 1
                    df_month = None
                    print(f"Empty result for {mo_start} (empty attempt {n_empty} of {EMPTY_RETRIES + 1})")
                    if n_empty > EMPTY_RETRIES:
                        print(f"Still empty after {EMPTY_RETRIES} retries, not caching {mo_start}")
                        break
                    err = "empty result"

                # JSON error FIRST
                except json.JSONDecodeError as e:
                    err = str(e)
                    print(f"JSON error on attempt {attempt+1}: {e}")

                except Exception as e:
                    err = str(e)
                    print(f"General error on attempt {attempt+1}: {e}")

                # Handling 429 (too many requests) properly
                if "429" in err:
                    wait_time = 180  # 3 minutes
                    print("429 detected → waiting for server job to finish...")

                # Timeout
                elif "timed out" in err.lower():
                    wait_time = 180 # 3 minutes

                else:
                    # unknown error → don’t blindly retry fast
                    wait_time = 60

                # retry logic
                if attempt < max_retries - 1:
                    print(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    print(f"Skipping month {mo_start}")

            #Skipping failed months - one missing month doesn't break the script
            if df_month is None:
                continue

            # Cache the individual month files
            df_month.to_pickle(cache_month_file)
            monthly_frames.append(df_month)

        # Data completeness check -- before this year's data is aggregated,
        # verify no more than MAX_MISSING_MONTHS months failed all retries and
        # were skipped (this also covers the case of zero months retrieved).
        # [Changed 2026-09-29: this used to just print and silently `continue`
        # to the next year, unlike gfw_vessel_activity.py's equivalent check --
        # brought in line with that so an incomplete year is never silently
        # dropped from the output.]
        months_missing = get_missing_months(yr_start, yr_end, cache_dir, spatial_resolution, REGION)
        if len(months_missing) > MAX_MISSING_MONTHS:
            raise RuntimeError(
                f"Year {yr_start.year}: {len(months_missing)} month(s) missing from the fishing effort "
                f"data after retries ({months_missing}) -- exceeds MAX_MISSING_MONTHS={MAX_MISSING_MONTHS}. "
                "Aborting before this year's data is aggregated, to avoid silently producing an "
                "incomplete output. Re-run to retry the missing months (already-successful months "
                "are cached and won't be re-fetched), or raise MAX_MISSING_MONTHS to knowingly "
                "proceed with a partial year."
            )

        # Getting the year to add to final dataset
        for df in monthly_frames:
            df["year"] = pd.to_datetime(df["date"]).dt.year
            
        # Combining (summing) the hours of all months into an annual dataframe per lon/lat and vessel_id
        df_fishing_pressure = (
                pd.concat(monthly_frames, ignore_index=True)
                .assign(
                    lat=lambda x: x["lat"].round(2),
                    lon=lambda x: x["lon"].round(2)
                )
                .fillna({
                    "vessel_type": "UNKNOWN",
                    "gear_type": "UNKNOWN",
                    "flag": "UNKNOWN"
                })
                .groupby(["vessel_id", "lat", "lon", "vessel_type","gear_type", "flag","year"], as_index=False)
                .agg({"hours": "sum"})
            )  
    
        ### Cache the ais data (only if CACHE_ANNUAL_FISHING_DATA is on -- see switch above; the
        ### monthly files cached above are enough to rebuild this cheaply on the next run)
        if CACHE_ANNUAL_FISHING_DATA:
            df_fishing_pressure.to_pickle(cache_dir / f"fishing_effort_dataframe_{yr_start.year}_res_{spatial_resolution}_region_{REGION}.pkl")

    
    ###########################################################################
    ### Filtering by gear type 
    ###########################################################################
    print(f"Filtering by gear type - {GEAR_TYPE}: {yr_start} to {yr_end}")

    df_fishing_pressure = filter_by_gear_type(df_fishing_pressure, GEAR_TYPE)
    
    
    ###########################################################################
    ### Filtering by flag 
    ###########################################################################
    print(f"Filtering by flag - {FLAG}: {yr_start} to {yr_end}")

    df_fishing_pressure = filter_by_flag(df_fishing_pressure, FLAG)
    
    ###########################################################################
    # Appending each year of the loop 
    ###########################################################################
    # Add each year to fishing_pressure_df_all_years
    fishing_pressure_df_all_years.append(df_fishing_pressure)
    
#Combine all years to single dataframe 
fishing_pressure_full_period_df = pd.concat(fishing_pressure_df_all_years, ignore_index=True)

###############################################################################
# Find the mean/sum kw_hours across all the years 
# Create a pivot table [dataframe to grid]
###############################################################################

# Aggerating from vessel rows to grid points
fishing_pressure_full_period_df = (
    fishing_pressure_full_period_df
    .groupby(["lon", "lat", "year"], as_index=False)
    .agg(hours=("hours", "sum"))
)

# Finding the mean fishing pressure across the time period SUM/number of years
if METHOD == "MEAN":
    
    n_years = len(time_range)
    
    fishing_pressure_full_period_df = (
        fishing_pressure_full_period_df.groupby(["lon", "lat"])
        .agg(fishing_hours=("hours", "sum"))
        .reset_index()
    )
    fishing_pressure_full_period_df["fishing_hours"] = fishing_pressure_full_period_df["fishing_hours"] / n_years

elif METHOD == "SUM":
    
    fishing_pressure_full_period_df = (
        fishing_pressure_full_period_df.groupby(["lon", "lat"])
        .agg(fishing_hours=("hours", "sum"))
        .reset_index()
    )

###############################################################################
### Coastline filter — remove erroneous points on land
###############################################################################

print("Applying coastline filtering")

if COASTLINE_FILE == "NONE":
    print("Coastline filter skipped - no points dropped")

else:
    if COASTLINE_FILE == "GENERIC_COASTLINE":
        
        # Loads built in coastline filter from geopandas (also cache coastline )
        data_dir = Path(DATA_DIR)
        land_path = data_dir / "ne_10m_land.zip"
        if not land_path.exists():
            data_dir.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(
                "https://naturalearth.s3.amazonaws.com/10m_physical/ne_10m_land.zip",
                land_path
                )
        #Creates land filter
        land = gpd.read_file(land_path)
        land = land.set_crs("EPSG:4326") if land.crs is None else land.to_crs("EPSG:4326")
        is_exclusion_mask = True   # "land" = area to exclude
        
    elif COASTLINE_FILE == "USER_COASTLINE":
        # Local file, recursively located under DATA_DIR:
        coastline_file = find_data_file(DATA_DIR, r"^eez_mainlandRSA_buffered_1km_allEEZversions\.shp$")
        # Create mask     
        land = gpd.read_file(coastline_file)
        land = land.set_crs("EPSG:4326") if land.crs is None else land.to_crs("EPSG:4326")
        is_exclusion_mask = False  # EEZ polygon = area to keep
    
    # Error message in case user inputs in mistyped          
    else:
        raise ValueError(
            f"Unknown COASTLINE_FILE option: {COASTLINE_FILE!r} "
            f"(expected 'NONE', 'GENERIC_COASTLINE' or 'USER_COASTLINE')"
        )
    
    
    # Convert points to GeoDataFrame
    gdf = gpd.GeoDataFrame(
            fishing_pressure_full_period_df,
            geometry=gpd.points_from_xy(
                fishing_pressure_full_period_df["lon"],
                fishing_pressure_full_period_df["lat"]
                ),
            crs="EPSG:4326"
            )

    # Spatial join — keep only points that do NOT intersect land
    joined = gpd.sjoin(gdf, land, how="inner", predicate="within")

    if is_exclusion_mask:
        # keep points NOT inside the mask (i.e. not on land)
        ocean_mask = ~gdf.index.isin(joined.index)
    else:
        # keep points INSIDE the mask (i.e. within the EEZ)
        ocean_mask = gdf.index.isin(joined.index)

    fishing_pressure_full_period_df = gdf[ocean_mask].drop(columns="geometry")

    print(f"Points after coastline/EEZ filter: {len(fishing_pressure_full_period_df):,}  "
          f"(removed {ocean_mask.shape[0] - ocean_mask.sum():,} points)")

###############################################################################
### Ring-fence filter — remove trawl fishing pressure outside permitted zone
###############################################################################
if RING_FENCE:
    # The ring fence is a trawl-permitted-area boundary -- warn if it's being
    # applied to a non-trawl gear type, since masking that gear's effort
    # against a boundary that has nothing to do with it doesn't make sense.
    gear_type_list = [GEAR_TYPE] if isinstance(GEAR_TYPE, str) else GEAR_TYPE
    if any(g != "TRAWLERS" for g in gear_type_list):
        print(f"WARNING: RING_FENCE is True but GEAR_TYPE is {GEAR_TYPE!r} -- "
              "the ring fence is a trawl-permitted-area boundary and is not "
              "meaningful for non-trawl gear types. Results may not make sense.")

    print("Applying ring-fence mask")

    RING_FENCE_file = find_data_file(DATA_DIR, r"^Trawl_Ring_Fence_v2025\.shp$")
    ring_fence = gpd.read_file(RING_FENCE_file)

    # This is needed again to include the coastline filtering (applied to fishing_pressure_full_period_df ) from the previous step
    gdf = gpd.GeoDataFrame(
        fishing_pressure_full_period_df,
        geometry=gpd.points_from_xy(
            fishing_pressure_full_period_df["lon"],
            fishing_pressure_full_period_df["lat"]
        ),
        crs="EPSG:4326"
    )

    if ring_fence.crs is None:
        print("WARNING: ring fence shapefile has no CRS defined — assuming EPSG:4326")
        ring_fence = ring_fence.set_crs("EPSG:4326")
    elif ring_fence.crs != gdf.crs:
        ring_fence = ring_fence.to_crs(gdf.crs)

    # Spatial join — keep only points that fall WITHIN the ring fence
    joined = gpd.sjoin(gdf, ring_fence, how="inner", predicate="within")
    ring_fence_mask = gdf.index.isin(joined.index)

    fishing_pressure_full_period_df = gdf[ring_fence_mask].drop(columns="geometry")

    print(f"Points after ring-fence filter: {len(fishing_pressure_full_period_df):,}  "
          f"(removed {ring_fence_mask.shape[0] - ring_fence_mask.sum():,} points)")

###############################################################################
### Grid to correct projection 
###############################################################################

if spatial_resolution == "LOW":
    res_deg = 0.1

elif spatial_resolution == "HIGH":
    res_deg = 0.01

else:
    raise ValueError(f"Unknown spatial_resolution: {spatial_resolution}")
    

# Creating the bounds of the fixed grid, it is important to use a fixed grid
# otherwise the grid is based on the max/min of AIS locations and may shift 
# with small subsets

if REGION == "TEST":
    xmin_fixed = lon_min
    xmax_fixed = lon_max
    ymin_fixed = lat_min
    ymax_fixed = lat_max
    
elif REGION == "EEZ":
    xmin_fixed = 12.0
    xmax_fixed = 38.0
    ymin_fixed = -48.0
    ymax_fixed = -21.0

###############################################################################
### Aggregate kw_hours onto a grid 
###############################################################################
fishing_pressure_grid = fishing_pressure_full_period_df.pivot(
    index="lat",
    columns="lon",
    values="fishing_hours"
)

# Settting coordinates to make sense 
fishing_pressure_grid = fishing_pressure_grid.sort_index(ascending=False)   # lat: top → bottom
fishing_pressure_grid = fishing_pressure_grid.sort_index(axis=1)            # lon: left → right

# Force fixed grid extent so raster is always the same size/origin
lon_grid = np.arange(xmin_fixed, xmax_fixed + res_deg, res_deg).round(10)
lat_grid = np.arange(ymin_fixed, ymax_fixed + res_deg, res_deg).round(10)[::-1]  # descending to match sort above
fishing_pressure_grid = fishing_pressure_grid.reindex(index=lat_grid, columns=lon_grid, fill_value=np.nan)

# Table to matrix/gridded array 
raster = fishing_pressure_grid.values

###############################################################################
### Build transform from fixed bounds
###############################################################################
transform = from_origin(
    xmin_fixed - res_deg / 2,
    ymax_fixed + res_deg / 2,
    res_deg,
    res_deg
)

###############################################################################
## Saving the output file as raster file
###############################################################################

output_file = raster_dir / f'fishing_pressure_{GEAR_TYPE}_{FLAG}_{start_date}_{end_date}_res_{spatial_resolution}_region_{REGION}_method_{METHOD}_ringfence_{RING_FENCE}.tif'


with rasterio.open(
    output_file,
    "w",
    driver="GTiff",
    height=raster.shape[0],
    width=raster.shape[1],
    count=1,
    dtype=raster.dtype,
    crs="EPSG:4326",
    transform=transform,
    compress="deflate",
    nodata=np.nan
) as dst:
    dst.write(raster, 1)

    # Write exact (not GDAL's fast/approximate-sampled) statistics into the file's
    # own metadata, computed directly from the full in-memory array -- this raster
    # is mostly nodata (only cells with any apparent fishing effort have a value),
    # and GDAL's default approximate statistics undersample sparse rasters like
    # this badly, missing rare high outliers by a wide margin. Writing the true
    # values here means QGIS (and any other GDAL-based tool) shows the correct
    # range from the first time the file is opened, with no manual "Actual
    # (slower)" recompute needed.
    valid_px = raster[~np.isnan(raster)]
    if valid_px.size > 0:
        dst.update_tags(
            1,
            STATISTICS_MINIMUM=str(float(valid_px.min())),
            STATISTICS_MAXIMUM=str(float(valid_px.max())),
            STATISTICS_MEAN=str(float(valid_px.mean())),
            STATISTICS_STDDEV=str(float(valid_px.std())),
            STATISTICS_VALID_PERCENT=str(100 * valid_px.size / raster.size),
        )

print("Saved:", output_file)

### Write a matching QGIS style (.qml) so the raster displays consistently -- and
### with the correct value range -- from the first time it's opened
write_qml_style(output_file, raster, upper_percentile=QML_UPPER_PERCENTILE_CLIP)
    
    
