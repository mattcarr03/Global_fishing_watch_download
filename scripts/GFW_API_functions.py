#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jul  3 12:56:26 2026

@author: matthew
"""
import pandas as pd
import asyncio

###############################################################################
### Getting AIS-based vessel for ALL vessels (presence for a region/time period)
# This function uses the fourwings.create.report call which is equivalent to
# the r function gfw_ais_presence. The function returns vessel presence in hours
# per grid cell based on AIS data (grouped by vessel_ID). It also returns self
# reported vessel type, this is validated against information from the official
# registry in a later function
#   
###############################################################################
 
async def fetch_presence(yr_start,yr_end, gfw_client, spatial_resolution, temporal_resolution, region, geojson):
    
    ### Using the 4wings (fourwings) function ais presence
    ais_report_result = await gfw_client.fourwings.create_report(
        spatial_resolution=spatial_resolution,     # start LOW 0.1 for testing HIGH for production 0.01
        temporal_resolution=temporal_resolution,      # YEARLY, MONTHLY, DAILY
        group_by="VESSEL_ID",              # group_by VESSEL_ID creates a line per vessel/per grid cell
        datasets=["public-global-presence:latest"],  # Use the lastest presence dataset
        start_date=yr_start,
        end_date=yr_end,
        geojson=geojson,
        region=region,
    )

    ais_data = ais_report_result.data() # Loads in memory the 'report'/table which is structure chosen by the 4wings api

    # Selecting variables from report to be stored in dataframe
    records = []
    for item in ais_data:
        records.append({
            "date": item.date,
            "hours": item.hours,
            #"gear_type": item.gear_type,     # Gear type not needed from the AIS data
            "vessel_type": item.vessel_type,
            "vessel_id": item.vessel_id,      # The actual self reported ID    
            "lat": item.lat,
            "lon": item.lon,
        })

    ### Turning list/table to dataframe
    df = pd.DataFrame(records)

    # return the dataframe
    # End of the function "fetch_presence"
    return df
    
###############################################################################
### Getting apparent fishing pressure using the
# fourwings.create_fishing_effort_report call -- the apparent-fishing-effort
# equivalent of the AIS presence report used by fetch_presence() above. The
# function returns fishing pressure in hours per grid
# [Corrected 2026-09-29: this previously said "equivalent to the r function
# gfw_ais_presence", which is actually the R equivalent of fetch_presence()
# (AIS vessel presence), not this function -- looks like this comment was
# copied from fetch_presence()'s and not updated for fishing effort.]
###############################################################################
 
async def fetch_fishing_pressure(yr_start,yr_end, gfw_client, spatial_resolution, temporal_resolution, region, geojson):
    
    ### Using the 4wings (fourwings) function ais presence
    ais_report_result = await gfw_client.fourwings.create_fishing_effort_report(
        spatial_resolution=spatial_resolution,     # start LOW 0.1 for testing HIGH for production 0.01
        temporal_resolution=temporal_resolution,      # YEARLY, MONTHLY, DAILY
        group_by="VESSEL_ID",              # group_by VESSEL_ID creates a line per vessel/per grid cell
        start_date=yr_start,
        end_date=yr_end,
    
        geojson=geojson,
        region=region,
    )

    ais_data = ais_report_result.data() # Loads in memory the 'report'/table which is structure chosen by the 4wings api

    # Selecting variables from report to be stored in dataframe
    records = []
    for item in ais_data:
        records.append({
            "date": item.date,
            "hours": item.hours,
            "gear_type": item.gear_type,
            "vessel_type": item.vessel_type,
            "vessel_id": item.vessel_id,      # The actual self reported ID    
            "ship_name": item.ship_name,
            "mmsi": item.mmsi,
            "flag": item.flag,
            "lat": item.lat,
            "lon": item.lon,
        })

    ### Turning list/table to dataframe
    df = pd.DataFrame(records)

    # return the dataframe
    # End of the function "fetch_presence"
    return df

###############################################################################
# Resolve a single vessel's info for a given detection year, following this
# decision order (matches how we actually want to think about it):
#
#   1. Has registry info at all?
#        no  -> use combined_sources_info only, has_registry_info=False
#        yes -> 2.
#   2. Find the registry_info entry whose transmission window covers the
#      detection year (fallback: first entry if none overlap).
#   3. Pull ssvid / flag / tonnage / length from that registry entry.
#   4. Gear type: take it from that SAME registry entry if it has one,
#      otherwise fall back to combined_sources_info (year-matched).
#
# Returns a plain dict of resolved fields -- no separate "match" + "resolve"
# functions to keep track of.
###############################################################################

def get_vessel_year_info(registry_list, combined_reg_list, self_reported_list, detection_year):

    has_registry_info = len(registry_list) > 0

    # --- Step 1: no registry info at all -> combined sources + self-reported ---
    if not has_registry_info:
        combined_reg = _year_match_combined(combined_reg_list, detection_year)
        vessel_type_self_reported = _gear_names_from_combined(combined_reg)

        # ssvid/flag/ship_name live on SelfReportedInfo, NOT CombinedSourceInfo --
        # match it to the same AIS identity via vessel_id.
        self_reported = _match_self_reported(self_reported_list, combined_reg)

        return {
            "combined_reg": combined_reg,
            "reg": None,
            "ssvid": getattr(self_reported, "ssvid", None),
            "flag": getattr(self_reported, "flag", None),
            "ship_name": getattr(self_reported, "ship_name", None),
            "tonnage_gt": None,
            "length_m": None,
            "vessel_type_from_reg": None,
            "vessel_type_self_reported": vessel_type_self_reported,
            "has_registry_info": False,
        }

    # --- Step 2: registry info exists -> find the year-matched entry ---
    reg = _year_match_registry(registry_list, detection_year)
    combined_reg = _year_match_combined(combined_reg_list, detection_year)

    # --- Step 3: physical specs always come from the matched registry entry ---
    ssvid      = getattr(reg, "ssvid", None)
    flag       = getattr(reg, "flag", None)
    ship_name  = getattr(reg, "ship_name", None)
    tonnage_gt = getattr(reg, "tonnage_gt", None)
    length_m   = getattr(reg, "length_m", None)

    # --- Step 4: gear type -- registry entry first, combined as fallback ---
    vessel_type_from_reg = list(getattr(reg, "gear_types", None) or []) or None
    vessel_type_self_reported = _gear_names_from_combined(combined_reg)

    return {
        "combined_reg": combined_reg,
        "reg": reg,
        "ssvid": ssvid,
        "flag": flag,
        "ship_name": ship_name,
        "tonnage_gt": tonnage_gt,
        "length_m": length_m,
        "vessel_type_from_reg": vessel_type_from_reg,
        "vessel_type_self_reported": vessel_type_self_reported,
        "has_registry_info": True,
    }


def _year_match_registry(registry_list, detection_year):
    """Registry entry whose transmission window covers detection_year. First entry if none match."""
    if detection_year:
        for reg in registry_list:
            date_from = getattr(reg, "transmission_date_from", None)
            date_to   = getattr(reg, "transmission_date_to", None)
            if date_from and date_to and date_from.year <= detection_year.year <= date_to.year:
                return reg
    return registry_list[0] if registry_list else None


def _year_match_combined(combined_reg_list, detection_year):
    """Combined-source entry whose gear_type year range covers detection_year. First entry if none match."""
    if detection_year:
        for source in combined_reg_list:
            for gt in (getattr(source, "gear_types", None) or []):
                year_from = getattr(gt, "year_from", None)
                year_to   = getattr(gt, "year_to", None)
                if year_from and year_to and year_from <= detection_year.year <= year_to:
                    return source
    return combined_reg_list[0] if combined_reg_list else None


def _match_self_reported(self_reported_list, combined_reg):
    """
    SelfReportedInfo holds ssvid/flag/ship_name (CombinedSourceInfo does not).
    Match on vessel_id/id so we get the self-reported identity for the SAME
    AIS-identity period as the combined source we already picked.
    Falls back to the first self-reported entry if no id match.
    """
    target_id = getattr(combined_reg, "vessel_id", None)
    for sr in self_reported_list:
        if getattr(sr, "id", None) == target_id:
            return sr
    return self_reported_list[0] if self_reported_list else None


def _gear_names_from_combined(combined_reg):
    """CombinedSourceInfo.gear_types is a list of GearType objects with .name -- extract names."""
    gear_list = getattr(combined_reg, "gear_types", None) or []
    return [getattr(gt, "name", None) for gt in gear_list] if gear_list else None


###############################################################################
### This function uses vessels_by_ids to look up official vessel data
# This function uses the AIS vessel_ID to get information (namely vessel type, length
# and tonnage) from the official registration, often self reported variables are
# wrong. This is the equivalent to the r function gfw_vessel_info(). Because the
# lookups are generally large (all ships in a region for a year) the request in
# chunked using the chunk_list function

# The inputs to this function are the vessel IDs (from AIS presence) 
# The output is a dataframe of vessel information 
###############################################################################

MAX_RETRIES = 5
BASE_DELAY = 5  # seconds

async def fetch_registry_chunk(ids, detection_year, gfw_client):
    ids_set = set(ids)
    
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # API call to fetch vessel registry info from AIS returned IDs
            info = await gfw_client.vessels.get_vessels_by_ids(ids=ids)
            vessel_objects = info.data()

            rows = []
            skipped_rows = []
            
            # Loop through the chunked vessel registry information
            for vessel in vessel_objects:
                
                #Getting the combined vessel information this is where vessel_ID corresponding to AIS is stored
                combined_reg_list = getattr(vessel, "combined_sources_info", None) or []
                #Getting the offical registry information where tonnage, length is stored
                registry_list = getattr(vessel, "registry_info", None) or getattr(vessel, "registryInfo", None) or []
                #Self-reported AIS identity info -- holds ssvid/flag/ship_name when registry has none
                self_reported_list = getattr(vessel, "self_reported_info", None) or []

                #Looking through all self reported data to see if the input ID exists
                matched_input_id = None
                for source in combined_reg_list:
                    vid = getattr(source, "vessel_id", None)
                    if vid in ids_set:
                        matched_input_id = vid
                        break

                # Single decision-tree lookup: has registry info? -> year match -> get info
                # (falls back to combined_sources_info / self_reported_info if no registry info at all)
                vessel_info = get_vessel_year_info(registry_list, combined_reg_list, self_reported_list, detection_year)

                ssvid                      = vessel_info["ssvid"]
                flag                       = vessel_info["flag"]
                ship_name                  = vessel_info["ship_name"]
                tonnage_gt                 = vessel_info["tonnage_gt"]
                length_m                   = vessel_info["length_m"]
                vessel_type_from_reg       = vessel_info["vessel_type_from_reg"]
                vessel_type_self_reported  = vessel_info["vessel_type_self_reported"]
                has_registry_info          = vessel_info["has_registry_info"]
                combined_reg               = vessel_info["combined_reg"]

                #IDs used in AIS detection that might differ from registry ID
                canonical_id = getattr(combined_reg, "vessel_id", None)

                if matched_input_id:
                    # We found the original AIS ID in the combined sources — use it as the join key
                    rows.append({
                        "vessel_id": matched_input_id,        # <-- AIS ID for merging
                        "canonical_vessel_id": canonical_id,  # <-- keep for reference
                        "ssvid": ssvid,
                        "ship_name": ship_name,
                        "tonnage_gt": tonnage_gt,
                        "length_m": length_m,
                        "flag": flag,
                        "vessel_type_from_reg": vessel_type_from_reg,
                        "vessel_type_self_reported": vessel_type_self_reported,
                        "has_registry_info": has_registry_info,
                    })
                else:
                    # Canonical ID genuinely not in input — truly skipped
                    skipped_rows.append({
                        "vessel_id_self_reported": canonical_id,
                        "ssvid": ssvid,
                        "ship_name": ship_name,
                        "tonnage_gt": tonnage_gt,
                        "length_m": length_m,
                        "flag": flag,
                        "vessel_type_from_reg": vessel_type_from_reg,
                        "vessel_type_self_reported": vessel_type_self_reported,
                        "has_registry_info": has_registry_info,
                        "reason": "self_reported_ID_not_in_input"
                    })


            vessels_df = pd.DataFrame(rows)
            skipped_vessels_df = pd.DataFrame(skipped_rows)

            return vessels_df, skipped_vessels_df
        
           
        except Exception as e:
            print(f"Attempt {attempt} failed: {e}")
        
            # If last attempt → FAIL HARD
            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    f"Registry API failed after {MAX_RETRIES} attempts for chunk: {ids[:5]}..."
                ) from e

            # Exponential backoff
            delay = BASE_DELAY * (2 ** (attempt - 1))
            print(f"Retrying in {delay} seconds...")
            await asyncio.sleep(delay)
            
###############################################################################
### This function uses vessels_by_ids to look up official vessel data
# This function uses the AIS IDs to get information (namely vessel type, length
# and tonnage) from the official registration, often self reported variables are
# wrong. This is the equivalent to the r function gfw_vessel_info(). Because the
# lookups are generally large (all ships in a region for a year) the request in
# chunked using the chunk_list function
###############################################################################

async def fetch_registry(vessel_ids, detection_year, gfw_client, chunk_size=100):
    
    # -------------------------------
    # 1. Split into chunks
    # -------------------------------
    chunks = []
    
    for i in range(0, len(vessel_ids), chunk_size):
        chunk = vessel_ids[i:i + chunk_size]
        chunks.append(chunk)
    
    print(f"Total vessels: {len(vessel_ids)}")
    print(f"Total chunks: {len(chunks)}")
    
    
    # -------------------------------
    # 2. Run all chunks
    # -------------------------------
    tasks = []
    
    for chunk in chunks:
        task = fetch_registry_chunk(chunk, detection_year, gfw_client)
        tasks.append(task)
    
    results = await asyncio.gather(*tasks)
    
    vessels_dfs = []
    skipped_dfs = []

    for df, skipped in results:
         vessels_dfs.append(df)
         skipped_dfs.append(skipped)
         
    # -------------------------------
    # 3. Combine results
    # -------------------------------
    vessels_df = pd.concat(vessels_dfs, ignore_index=True)
    skipped_df = pd.concat(skipped_dfs, ignore_index=True)    

    # -------------------------------
    # 4. Clean up
    # -------------------------------
    #vessels_df = vessels_df.dropna(subset=["vessel_id"])
    
    return vessels_df, skipped_df
