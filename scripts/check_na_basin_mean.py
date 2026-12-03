"""Check: surface d18O box means, published (with waterfix) vs nowaterfix caches.

- North Atlantic basin mean: the Fig. 4/5 box (20-65N, 80W-0, cos-lat weighted, NaN/land skipped),
  same as build_d18O_mean_lookup in fig4_fig5_scenario_maps.py -> abstract "basin-averaged" range.
- Bay of Biscay box mean (43-48N, 10W-0) -> candidate for the abstract's "local excursions".
- Grid-cell minimum in the North Atlantic (0-70N, 80W-20E).
Run from repo root in the dyetracer env.
"""
import os
import numpy as np
import xarray as xr

BASE = "data/intermediates/dyestuff_modelpaper/"
VARIANTS = {"published": BASE, "nowaterfix": BASE + "d18O_nowaterfix/"}
BOXES = {"NA_basin(20-65N,80W-0)": (20, 65, -80, 0),
         "BayOfBiscay(43-48N,10W-0)": (43, 48, -10, 0)}
MODES = ["cold", "zonal", "merid"]
SCEN = ["17.8k", "18.2k", "19.4k", "20.7k"]


def field(path):
    d = xr.open_dataset(path).d18O.isel(depth_1=0)
    d = d.assign_coords(longitude=((d.longitude + 180) % 360) - 180).sortby("longitude")
    return d


def box_mean(d, b):
    s = d.sel(latitude=slice(b[0], b[1]), longitude=slice(b[2], b[3]))
    return float(s.weighted(np.cos(np.deg2rad(s.latitude))).mean())


rows = []
for var, root in VARIANTS.items():
    for mode in MODES:
        for sc in SCEN:
            p = f"{root}{mode}/{sc}_d18O.nc"
            if not os.path.exists(p):
                continue
            d = field(p)
            r = {"variant": var, "mode": mode, "scen": sc}
            for name, b in BOXES.items():
                r[name] = box_mean(d, b)
            r["NA_gridmin"] = float(d.sel(latitude=slice(0, 70), longitude=slice(-80, 20)).min())
            rows.append(r)

import pandas as pd
df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(df.round(3).to_string(index=False))
print()
for var in VARIANTS:
    s = df[df.variant == var]
    print(var, "| NA basin range %.3f to %.3f | BoB max %.2f | grid min %.2f" % (
        s.iloc[:, 3].max(), s.iloc[:, 3].min(), s.iloc[:, 4].min(), s.NA_gridmin.min()))
os.makedirs("figures", exist_ok=True)
df.to_csv("figures/check_na_basin_mean.csv", index=False)
