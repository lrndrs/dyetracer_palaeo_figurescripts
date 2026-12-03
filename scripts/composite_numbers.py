"""All manuscript numbers from the COMPOSITE (ensemble-mean dye) fields, R2.O6.

Composite = mean_dye_<mode>.nc (ensemble mean of the dye runs per AMOC mode), scaled
per region with the regional d18O of each meltwater scenario (D18O_VARIANT table).
Same maths as precompute_proxymag.py, but the composite is used for all four scenarios
and all three modes (precompute_proxymag uses the scenario runs for 17.8k/19.4k).

Prints / writes figures/composite_numbers_<VARIANT>.csv:
  proxy-site totals, NA basin + Bay of Biscay box means (= Fig. 5), grid-cell minima.
Run from repo root in the dyetracer env.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(__file__))
from precompute_proxymag import (INTERMED, PROXYSITES, build_lookup, cell_area_2d,  # noqa: E402
                                 extract_land_proxy, extract_ocean_proxy)
from myconfig.D18O_VARIANT import VARIANT  # noqa: E402

MODES = ["cold", "zonal", "merid"]
UPTAKE = {"zonal": "xqeie", "cold": "xqeic", "merid": None}
SCEN = ["17.8k", "18.2k", "19.4k", "20.7k"]
BOXES = {"NA_basin": (20, 65, -80, 0), "BayOfBiscay": (43, 48, -10, 0)}


def load(mode):
    ds = xr.open_dataset(os.path.join(INTERMED, f"mean_dye_{mode}.nc")).load()
    ren = {k: v for k, v in {"lat": "latitude", "lon": "longitude"}.items() if k in ds.dims}
    ds = ds.rename(ren) if ren else ds
    if "depth_1" in ds.dims:
        ds = ds.isel(depth_1=0)
    return ds


def box_mean(field, b):
    f = field.assign_coords(longitude=((field.longitude + 180) % 360) - 180).sortby("longitude")
    s = f.sel(latitude=slice(b[0], b[1]), longitude=slice(b[2], b[3]))
    return float(s.weighted(np.cos(np.deg2rad(s.latitude))).mean())


def main():
    _, lookup = build_lookup()
    with open(os.path.join(INTERMED, "land_uptakemasks.pkl"), "rb") as f:
        raw = pickle.load(f)
    umasks = {"La Vallina (NISA)": raw["NISA_LaVallina"],
              "Cave Without a Name": raw["NonameCave"], "NGRIP": raw["NGRIP"]}
    rows = []
    for mode in MODES:
        ds = load(mode)
        area = cell_area_2d(ds.latitude.values, ds["dye00"])
        for scen in SCEN:
            total = sum(ds[f"dye0{d}"] * lookup[scen][f"dye0{d}"] for d in range(9))
            r = {"mode": mode, "scenario": scen}
            for name, b in BOXES.items():
                r[name] = box_mean(total, b)
            na = total.assign_coords(longitude=((total.longitude + 180) % 360) - 180)
            r["gridmin_global"] = float(total.min())
            r["gridmin_NA_0-70N_80W-20E"] = float(
                na.sortby("longitude").sel(latitude=slice(0, 70), longitude=slice(-80, 20)).min())
            for site, info in PROXYSITES.items():
                if info["type"] == "Marine Sediment Core":
                    r[site] = extract_ocean_proxy(total, info["lat"], info["lon"])
                elif UPTAKE[mode] is None:
                    r[site] = np.nan  # no uptake mask for merid
                else:
                    r[site] = extract_land_proxy(total, umasks[site][UPTAKE[mode]], area)
            rows.append(r)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(df.round(3).T.to_string(header=False))
    out = f"figures/composite_numbers_{VARIANT}.csv"
    df.to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
