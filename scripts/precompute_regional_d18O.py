"""Source-to-sink steps 1-2: from regional meltwater flux to the local d18O per dye unit.

Script version of the notebook DyeQuant_d18O_neu_sourcetosink.ipynb (the part that
builds data/intermediates/regionalmeltdischarge_withd18O.pkl, used by Figs. 2, 4/5, 7):

  1. melt flux per source region Q [Sv] (from gdf_regions.pkl; GLAC-1D routed discharge,
     computed upstream) -> yearly melt volume  V_melt = Q * 1e6 * 3.1536e7  [m^3/yr]
  2. surface volume of each source region  V_region = sum over the region mask of the
     0-10 m layer volume of each grid cell (HadCM3 top ocean level)          [m^3]
  3. local d18O anomaly (mixing, d18O_ocean = 0) for d18O_melt = -30/-35/-40 permil
         dd18O_region = V_melt * d18O_melt / (V_region + V_melt)             [permil]
     This is the d18O assigned to 1 ndi of the region's dye.

By default the rebuilt table is compared with the shipped pkl and written as a CSV;
the pkl is only overwritten with --write-pkl.

Run from anywhere:
    conda run -n dyetracer python scripts/precompute_regional_d18O.py
"""
import os
import sys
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
    SCENARIO_COLS, REGION_VARS,
)

PKL = "data/intermediates/regionalmeltdischarge_withd18O.pkl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-pkl", action="store_true",
                    help="overwrite the shipped regionalmeltdischarge_withd18O.pkl")
    args = ap.parse_args()

    ds_reg = xr.open_dataset("data/intermediates/dyestuff_modelpaper/dye_regions_norm.nc")
    gdf = pd.read_pickle("data/intermediates/gdf_regions.pkl")

    # step 2: surface volume per cell and per region
    sv = surface_volume_grid(ds_reg.longitude.values, ds_reg.latitude.values, 0.0, 10.0)
    V_region = region_surface_volumes(ds_reg, sv, REGION_VARS)

    # steps 1 + 3
    table = regional_d18O_table(gdf, V_region)
    table.insert(1, "region", DYE_TABLE["region"].values)
    table.insert(2, "dye", DYE_TABLE["dye"].values)

    show = ["region", "dye", "surface volume (m^3)"] + \
           [f"mean (-35.0) region d18O anomaly {s}" for s in SCENARIO_COLS]
    with pd.option_context("display.width", 200, "display.float_format", "{:.4g}".format):
        print(table[show].to_string(index=False))

    # check against the shipped pkl (ground truth for the figures)
    ref = pd.read_pickle(PKL)
    num = [c for c in table.columns if c in ref.columns and pd.api.types.is_numeric_dtype(ref[c])]
    rel = {c: float(np.nanmax(np.abs(table[c] - ref[c]) / np.abs(ref[c]).replace(0, np.nan))) for c in num}
    worst = max(rel, key=rel.get)
    print(f"\nCompared {len(num)} numeric columns with {PKL}: "
          f"max relative difference {rel[worst]:.2e} ({worst})")
    vtab = dict(zip(DYE_TABLE["dye"], DYE_TABLE["volume_m3"]))
    print("DYE_TABLE volume_m3 matches V_region (3 s.f.):",
          all(abs(v - vtab[d]) / vtab[d] < 5e-3 for v, d in zip(V_region, DYE_TABLE["dye"])))

    os.makedirs("figures", exist_ok=True)
    out = "figures/regional_d18O_table.csv"
    table.drop(columns="geometry").to_csv(out, index=False)
    print(f"Wrote {out}")
    if args.write_pkl:
        keep = [c for c in ref.columns if c in table.columns]
        extra = [c for c in ref.columns if c not in table.columns]   # e.g. unused 'target' columns
        new = table[keep].copy()
        for c in extra:
            new[c] = ref[c]
        new[ref.columns].to_pickle(PKL)
        print(f"Overwrote {PKL}")


if __name__ == "__main__":
    main()
