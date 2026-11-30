"""Reviewer comment R1.17b: how much does southerly moisture matter at La Vallina (NISA)?

HadCM3's coarse topography lets moisture from the south cross the Cantabrian
Mountains without raining out, so the back-trajectory uptake mask for La Vallina
may overweight southerly sources. This script clips the southern part of the
uptake mask and recomputes the site's meltwater d18O anomaly, exactly as
precompute_proxymag.py does (uptake * area weighted mean of each dye field,
times the regional d18O weight).

Variants of the uptake mask:
  base     : as used in the paper (Fig. 7)
  noS43    : all uptake south of 43 N removed (La Vallina 43.4 N; Cantabrian crest ~43 N)
  noIberia : uptake south of 43 N between 10 W and 4 E removed (Iberian Peninsula and
             the adjacent western Mediterranean only)

Output: printed tables + figures/R1.17b_southerly_moisture.csv

Run from anywhere:
    conda run -n dyetracer python scripts/r1_17b_southerly_moisture.py
"""
import os
import sys
import pickle
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "scripts"))
os.chdir(_REPO)
os.makedirs("figures", exist_ok=True)

import numpy as np
import pandas as pd
import xarray as xr

import precompute_proxymag as pp
from myconfig.DYES import DYE_TABLE
from myconfig.EXPERIMENTS import EXPERIMENTS
from mymodules.dyefield_computation import run_pipeline

SITE = "NISA_LaVallina"
CUT_LAT = 43.0
IBERIA_LON = (-10.0, 4.0)
DYE_TO_REGION = dict(zip(DYE_TABLE["dye"], DYE_TABLE["region"]))


def variants(umask):
    lon180 = ((umask.lon + 180) % 360) - 180
    south = umask.lat < CUT_LAT
    iberia = south & (lon180 >= IBERIA_LON[0]) & (lon180 <= IBERIA_LON[1])
    return {
        "base": umask,
        "noS43": umask.where(~south, 0.0),
        "noIberia": umask.where(~iberia, 0.0),
    }


def main():
    _, lookup = pp.build_lookup()
    with open(os.path.join(pp.INTERMED, "land_uptakemasks.pkl"), "rb") as f:
        raw = pickle.load(f)[SITE]

    results = run_pipeline(
        experiments=EXPERIMENTS, outdir=pp.INTERMED + "/",
        keep_in_memory=True, save=False, overwrite=False,
        exclude=("xqeic", "xqeie", "xpujm"), preflight=False,
    )
    template = results["cold"]["xpujf"]["dye00_mean"].isel(depth_1=0)
    area_2d = pp.cell_area_2d(results["cold"]["xpujf"].latitude, template)
    area_ll = area_2d.rename({"latitude": "lat", "longitude": "lon"})

    # share of (area-weighted) uptake removed by each variant
    print("Share of La Vallina moisture uptake removed by clipping:")
    for mode, exp in pp.UPTAKE_MODES.items():
        v = variants(raw[exp])
        tot = float((v["base"] * area_ll).sum())
        for name in ("noS43", "noIberia"):
            kept = float((v[name] * area_ll).sum())
            print(f"  {mode:5s} {name:8s}: {100 * (1 - kept / tot):5.1f} %")

    def sim_field(mode, scen, d):
        exp = EXPERIMENTS[mode][scen]["exp"]
        return results[mode][exp][f"dye0{d}_mean"].isel(depth_1=0).load()

    pred = {m: xr.open_dataset(os.path.join(pp.INTERMED, f"mean_dye_{m}.nc")).load()
            for m in pp.MODES}
    pred = {m: ds.rename({k: v for k, v in {"lat": "latitude", "lon": "longitude"}.items()
                          if k in ds.dims}) for m, ds in pred.items()}

    def pred_field(mode, scen, d):
        return pred[mode][f"dye0{d}"]

    rows = []
    for scen, getter in [(s, sim_field) for s in pp.SIM_SCENARIOS] + \
                        [(s, pred_field) for s in pp.PRED_SCENARIOS]:
        for mode in pp.MODES:
            fields = {d: getter(mode, scen, d) for d in range(9)}
            for name, um in variants(raw[pp.UPTAKE_MODES[mode]]).items():
                for d in range(9):
                    dye = f"dye0{d}"
                    val = pp.extract_land_proxy(fields[d], um, area_2d)
                    rows.append({"scenario": scen, "mode": mode, "variant": name,
                                 "dye": dye, "region": DYE_TO_REGION[dye],
                                 "d18O": val * lookup[scen][dye]})

    df = pd.DataFrame(rows)
    df.to_csv("figures/R1.17b_southerly_moisture.csv", index=False)

    tot = df.groupby(["scenario", "mode", "variant"])["d18O"].sum().unstack("variant")
    tot["chg_noS43_%"] = 100 * (tot["noS43"] / tot["base"] - 1)
    tot["chg_noIberia_%"] = 100 * (tot["noIberia"] / tot["base"] - 1)
    print("\nTotal meltwater d18O anomaly at La Vallina (permil):")
    print(tot.round(3).to_string())

    share = df.pivot_table(index=["scenario", "mode", "region"], columns="variant",
                           values="d18O", aggfunc="sum")
    share = share / share.groupby(level=[0, 1]).transform("sum") * 100
    print("\nShare of the total anomaly per region (%), mean over scenarios:")
    print(share.groupby(level=[1, 2]).mean().round(1).to_string())


if __name__ == "__main__":
    main()
