"""Source-to-sink steps 1-2: from regional meltwater flux to the local d18O per dye unit.

Script version of the notebooks
  CreateDyemaps_v2_RegionDischarge.ipynb  (regional flux; gdf_regions.pkl)
  DyeQuant_d18O_neu_sourcetosink.ipynb    (surface volume + mixing; regionalmeltdischarge_withd18O.pkl)

  1. melt flux per source region Q [Sv]. gdf_regions.pkl holds the flux of the scenario
     forcing files (xoup.wfix.lgm_*.nc, field672) summed inside each region polygon. These
     files contain the HadCM3 background waterfix PLUS the GLAC-1D meltwater, so the
     background (data/inputs/qrparm.waterfix.hadcm3.nc, summed in the same polygons) is
     subtracted to get the meltwater-only flux  ("nowaterfix" variant).
     V_melt = Q * 1e6 * 3.1536e7  [m^3/yr]
  2. V_region = sum over the region's dye cells of the 0-10 m layer volume   [m^3]
  3. dd18O_region = V_melt * d18O_melt / (V_region + V_melt), d18O_melt = -30/-35/-40 permil

Outputs (figures/):
  regional_d18O_table.csv             as published (forcing incl. waterfix); checked against the shipped pkl
  regional_d18O_table_nowaterfix.csv  meltwater only
  regional_d18O_waterfix_effect.csv   proxy-site totals (Fig. 7 cache) with both tables
and data/intermediates/regionalmeltdischarge_withd18O_nowaterfix.pkl (same columns as the
shipped pkl, so figure scripts can switch to it). The shipped pkl is only overwritten
with --write-pkl (published variant).

Run from anywhere:
    conda run -n dyetracer python scripts/precompute_regional_d18O.py
"""
import os
import sys
import pickle
import argparse
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
os.chdir(_REPO)

import numpy as np
import pandas as pd
import xarray as xr

from myconfig.DYES import DYE_TABLE
from mymodules.d18O_computation import (
    surface_volume_grid, region_surface_volumes, regional_d18O_table,
    region_flux_sv, subtract_background, SCENARIO_COLS, REGION_VARS,
)

PKL = "data/intermediates/regionalmeltdischarge_withd18O.pkl"
PKL_NOWFIX = "data/intermediates/regionalmeltdischarge_withd18O_nowaterfix.pkl"
WATERFIX = "data/inputs/qrparm.waterfix.hadcm3.nc"
PROXYMAG = "data/intermediates/dyestuff_modelpaper/proxymag.pkl"
SCEN_KEY = dict(zip(SCENARIO_COLS, ["17.8k", "18.2k", "19.4k", "20.7k"]))


def as_pkl(table, ref):
    """Same columns/order as the shipped pkl (extra unused columns copied from it)."""
    new = table[[c for c in ref.columns if c in table.columns]].copy()
    for c in ref.columns:
        if c not in new.columns:
            new[c] = ref[c]
    return new[ref.columns]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-pkl", action="store_true",
                    help="overwrite the shipped (published, incl. waterfix) pkl")
    args = ap.parse_args()

    ds_reg = xr.open_dataset("data/intermediates/dyestuff_modelpaper/dye_regions_norm.nc")
    gdf = pd.read_pickle("data/intermediates/gdf_regions.pkl")
    ref = pd.read_pickle(PKL)

    # step 2: surface volume per cell and per region
    sv = surface_volume_grid(ds_reg.longitude.values, ds_reg.latitude.values, 0.0, 10.0)
    V_region = region_surface_volumes(ds_reg, sv, REGION_VARS)

    # step 1: background waterfix in each polygon
    wf = xr.open_dataset(WATERFIX).field672.squeeze().isel(longitude=slice(0, 288))
    bg = region_flux_sv(wf.values, gdf, wf.longitude.values, wf.latitude.values)
    gdf_melt = subtract_background(gdf, bg)

    tables = {"published": regional_d18O_table(gdf, V_region),
              "nowaterfix": regional_d18O_table(gdf_melt, V_region)}
    for t in tables.values():
        t.insert(1, "region", DYE_TABLE["region"].values)
        t.insert(2, "dye", DYE_TABLE["dye"].values)

    # check the published variant against the shipped pkl
    t = tables["published"]
    num = [c for c in t.columns if c in ref.columns and pd.api.types.is_numeric_dtype(ref[c])]
    rel = max(float(np.nanmax(np.abs(t[c] - ref[c]) / np.abs(ref[c]).replace(0, np.nan))) for c in num)
    print(f"Published variant vs {PKL}: max relative difference {rel:.2e} ({len(num)} columns)")

    # overview: flux and local anomaly with / without background
    rows = []
    for sce in SCENARIO_COLS:
        for i in range(9):
            rows.append({
                "scenario": SCEN_KEY[sce], "region": DYE_TABLE["region"][i],
                "Q_forcing_mSv": 1e3 * gdf[f"Region Melt {sce} (Sv)"][i],
                "waterfix_mSv": 1e3 * bg[i],
                "Q_melt_mSv": 1e3 * gdf_melt[f"Region Melt {sce} (Sv)"][i],
                "dd18O_published": tables["published"][f"mean (-35.0) region d18O anomaly {sce}"][i],
                "dd18O_nowaterfix": tables["nowaterfix"][f"mean (-35.0) region d18O anomaly {sce}"][i],
            })
    ov = pd.DataFrame(rows)
    with pd.option_context("display.width", 200):
        print("\nRegional flux and local d18O (-35 permil), with / without background waterfix:")
        print(ov.round(3).to_string(index=False))

    # effect on the proxy sites (Fig. 7 cache): rescale each dye's contribution
    with open(PROXYMAG, "rb") as f:
        pm = pickle.load(f)
    eff = []
    for sce in SCENARIO_COLS:
        k = SCEN_KEY[sce]
        old = tables["published"][f"mean (-35.0) region d18O anomaly {sce}"].values
        new = tables["nowaterfix"][f"mean (-35.0) region d18O anomaly {sce}"].values
        ratio = {f"dye0{i}": (new[i] / old[i] if old[i] else 0.0) for i in range(9)}
        for mode, sites in pm[k].items():
            for site, c in sites.items():
                tot_new = sum(c[d] * ratio[d] for d in ratio)
                eff.append({"scenario": k, "mode": mode, "site": site,
                            "total_published": c["total"], "total_nowaterfix": tot_new,
                            "change_pct": 100 * (tot_new / c["total"] - 1)})
    eff = pd.DataFrame(eff)
    with pd.option_context("display.width", 200):
        print("\nProxy-site total meltwater d18O anomaly (permil), Fig. 7 cache:")
        print(eff.round(3).to_string(index=False))

    os.makedirs("figures", exist_ok=True)
    tables["published"].drop(columns="geometry").to_csv("figures/regional_d18O_table.csv", index=False)
    tables["nowaterfix"].drop(columns="geometry").to_csv("figures/regional_d18O_table_nowaterfix.csv", index=False)
    pd.concat([ov.set_index(["scenario", "region"])], axis=1).to_csv("figures/regional_d18O_waterfix_regions.csv")
    eff.to_csv("figures/regional_d18O_waterfix_effect.csv", index=False)
    nw = as_pkl(tables["nowaterfix"], ref)
    nw["Region Waterfix (Sv)"] = bg
    nw.to_pickle(PKL_NOWFIX)
    print(f"\nWrote figures/regional_d18O_table*.csv, figures/regional_d18O_waterfix_*.csv, {PKL_NOWFIX}")
    if args.write_pkl:
        as_pkl(tables["published"], ref).to_pickle(PKL)
        print(f"Overwrote {PKL}")


if __name__ == "__main__":
    main()
