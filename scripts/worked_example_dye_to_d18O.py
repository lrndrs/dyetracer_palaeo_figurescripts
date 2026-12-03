"""Worked example (reviewer comment R2.M1a): from dye tracer to a d18O anomaly, step by step.

Follows one input region (default: EIS_BayOfBiscay = dye01) in one scenario
(default: 17.8k) through the full chain used in the paper, printing every
intermediate number with units:

  1. meltwater flux  Q  [Sv]  ->  yearly melt volume  V_melt = Q * 1e6 m^3/s * 3.1536e7 s/yr  [m^3/yr]
  2. surface volume of the input region  V_region  [m^3]  (top ocean layer over the region)
  3. local d18O anomaly in the input region (Eq. mixing, d18O_ocean = 0):
         dd18O_region = V_melt * d18O_melt / (V_region + V_melt)        [permil]
     for d18O_melt = -35 permil (range -30 ... -40)
  4. normalised dye intensity at a target location (50-year mean, years 450-500)   [ndi]
         marine site : latitude-weighted mean in a +/-2 deg box
         land site   : moisture-uptake-weighted mean (back-trajectory mask)
  5. d18O anomaly at the target from this region:
         dd18O_site = dye_site * dd18O_region                           [permil]
     and the total anomaly = sum over the nine regions.

The numbers are cross-checked against proxymag.pkl (the Fig. 7 cache).

Run from anywhere:
    conda run -n dyetracer python scripts/worked_example_dye_to_d18O.py
    conda run -n dyetracer python scripts/worked_example_dye_to_d18O.py --dye dye06 --scenario 19.4k
"""
import os
import sys
import pickle
import argparse
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "scripts"))
os.chdir(_REPO)

import numpy as np
import pandas as pd

import precompute_proxymag as pp
from myconfig.DYES import DYE_TABLE
from myconfig.EXPERIMENTS import EXPERIMENTS
from myconfig.PROXYSITES import PROXYSITES
from mymodules.dyefield_computation import run_pipeline

from myconfig.D18O_VARIANT import REGION_TABLE, D18O_DIR, PROXYMAG, VARIANT
SEC_PER_YEAR = 365 * 24 * 3600          # 3.1536e7 s (as in the regional table)
D18O_MELT = {"mean": -35.0, "max": -30.0, "min": -40.0}
SCEN_COL = {"17.8k": "17.8ka", "18.2k": "18.2 ka", "19.4k": "19.4 ka", "20.7k": "20.7 ka"}
SITES = ["MD95-2042", "La Vallina (NISA)"]   # one marine, one land site
UPTAKE_KEY = {"La Vallina (NISA)": "NISA_LaVallina",
              "Cave Without a Name": "NonameCave", "NGRIP": "NGRIP"}


def fmt(x, unit=""):
    return f"{x:.4g} {unit}".strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dye", default="dye01")
    ap.add_argument("--scenario", default="17.8k", choices=["17.8k", "18.2k", "19.4k", "20.7k"],
                    help="17.8k/19.4k for the scenario runs; any scenario with --composite")
    ap.add_argument("--composite", action="store_true",
                    help="use the composite (ensemble-mean dye, mean_dye_<mode>.nc) as in Fig. 5 (R2.O6)")
    args = ap.parse_args()
    if not args.composite and args.scenario not in ("17.8k", "19.4k"):
        ap.error("18.2k/20.7k exist only as composite: add --composite")
    dye, scen = args.dye, args.scenario
    d = int(dye[-2:])
    region = dict(zip(DYE_TABLE["dye"], DYE_TABLE["region"]))[dye]

    gdg = pd.read_pickle(REGION_TABLE)
    row = gdg.iloc[d]
    sc = SCEN_COL[scen]

    print(f"\n=== Worked example: {region} ({dye}), scenario {scen} ===\n")

    # 1. melt volume
    Q = row[f"Region Melt {sc} (Sv)"]
    V_melt = Q * 1e6 * SEC_PER_YEAR
    print("Step 1  Meltwater flux into the region")
    print(f"        Q       = {fmt(Q, 'Sv')}  = {fmt(Q * 1e6, 'm^3/s')}")
    print(f"        V_melt  = Q x 3.1536e7 s/yr = {fmt(V_melt, 'm^3/yr')}"
          f"   (table: {fmt(row[f'Region melt volume {sc}'], 'm^3')})")

    # 2. region volume
    V_region = row["surface volume (m^3)"]
    print("\nStep 2  Surface volume of the input region")
    print(f"        V_region = {fmt(V_region, 'm^3')}")

    # 3. local anomaly
    print("\nStep 3  Local d18O anomaly in the input region (Eq. mixing, d18O_ocean = 0)")
    dd_region = {}
    for k, dm in D18O_MELT.items():
        dd_region[k] = V_melt * dm / (V_region + V_melt)
        print(f"        d18O_melt = {dm:+.0f} permil  ->  dd18O_region = "
              f"{V_melt:.4g} x ({dm:+.0f}) / ({V_region:.4g} + {V_melt:.4g}) = {dd_region[k]:+.4f} permil")
    print(f"        (table, -35 permil: {row[f'mean (-35.0) region d18O anomaly {sc}']:+.4f} permil)")

    # 4.+5. dye at sites
    if args.composite:
        return composite_sites(args, dye, d, region, scen, Q, V_melt, V_region, dd_region)
    results = run_pipeline(
        experiments=EXPERIMENTS, outdir=pp.INTERMED + "/",
        keep_in_memory=True, save=False, overwrite=False,
        exclude=("xqeic", "xqeie", "xpujm"), preflight=False,
    )
    template = results["cold"]["xpujf"]["dye00_mean"].isel(depth_1=0)
    area_2d = pp.cell_area_2d(results["cold"]["xpujf"].latitude, template)
    with open(os.path.join(pp.INTERMED, "land_uptakemasks.pkl"), "rb") as f:
        masks = pickle.load(f)
    with open(PROXYMAG, "rb") as f:
        proxymag = pickle.load(f)

    _, lookup = pp.build_lookup()

    rows = []
    print("\nStep 4+5  Normalised dye at the sites and resulting d18O anomaly")
    for mode in pp.MODES:
        exp = EXPERIMENTS[mode][scen]["exp"]
        all_fields = {k: results[mode][exp][f"dye0{k}_mean"].isel(depth_1=0).load()
                      for k in range(9)}
        for site in SITES:
            info = PROXYSITES[site]
            dye_val = {}
            for k, fld in all_fields.items():
                if info["type"] == "Marine Sediment Core":
                    dye_val[k] = pp.extract_ocean_proxy(fld, info["lat"], info["lon"])
                    how = "+/-2 deg box mean"
                else:
                    um = masks[UPTAKE_KEY[site]][pp.UPTAKE_MODES[mode]]
                    dye_val[k] = pp.extract_land_proxy(fld, um, area_2d)
                    how = "uptake-weighted mean"
            dd_site = {k: dye_val[d] * v for k, v in dd_region.items()}
            total = sum(dye_val[k] * lookup[scen][f"dye0{k}"] for k in range(9))
            check = proxymag[scen][mode][site][dye]
            share = 100 * dd_site["mean"] / total if total else np.nan
            print(f"\n  [{mode}] {site} ({how})")
            print(f"        dye_site      = {dye_val[d]:.4f} ndi")
            print(f"        dd18O_site    = {dye_val[d]:.4f} ndi x {dd_region['mean']:+.4f} permil = "
                  f"{dd_site['mean']:+.4f} permil  (range {dd_site['max']:+.4f} ... {dd_site['min']:+.4f})")
            print(f"        check (proxymag) = {check:+.4f} permil")
            print(f"        total, all 9 regions = {total:+.4f} permil  -> this region: {share:.0f} %")
            rows.append({"region": region, "dye": dye, "scenario": scen, "mode": mode, "site": site,
                         "Q_Sv": Q, "V_melt_m3": V_melt, "V_region_m3": V_region,
                         "dd18O_region_permil": dd_region["mean"], "dye_site_ndi": dye_val[d],
                         "dd18O_site_permil": dd_site["mean"],
                         "dd18O_site_min": dd_site["min"], "dd18O_site_max": dd_site["max"],
                         "total_all_regions_permil": total, "share_pct": share})

    os.makedirs("figures", exist_ok=True)
    out = f"figures/worked_example_{region}_{scen}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nWrote {out}")


def composite_sites(args, dye, d, region, scen, Q, V_melt, V_region, dd_region):
    """Steps 4+5 with the composite dye fields (same fields as Fig. 5 / composite_numbers.py)."""
    sys.path.insert(0, os.path.dirname(__file__))
    from composite_numbers import load
    with open(os.path.join(pp.INTERMED, "land_uptakemasks.pkl"), "rb") as f:
        masks = pickle.load(f)
    _, lookup = pp.build_lookup()
    rows = []
    print("\nStep 4+5  Normalised dye at the sites (COMPOSITE) and resulting d18O anomaly")
    for mode in pp.MODES:
        ds = load(mode)
        area_2d = pp.cell_area_2d(ds.latitude.values, ds["dye00"])
        all_fields = {k: ds[f"dye0{k}"] for k in range(9)}
        for site in SITES:
            info = PROXYSITES[site]
            dye_val = {}
            for k, fld in all_fields.items():
                if info["type"] == "Marine Sediment Core":
                    dye_val[k] = pp.extract_ocean_proxy(fld, info["lat"], info["lon"])
                else:
                    um = masks[UPTAKE_KEY[site]][pp.UPTAKE_MODES[mode]]
                    dye_val[k] = pp.extract_land_proxy(fld, um, area_2d)
            dd_site = {k: dye_val[d] * v for k, v in dd_region.items()}
            total = sum(dye_val[k] * lookup[scen][f"dye0{k}"] for k in range(9))
            share = 100 * dd_site["mean"] / total if total else np.nan
            print(f"\n  [{mode}] {site}")
            print(f"        dye_site      = {dye_val[d]:.4f} ndi")
            print(f"        dd18O_site    = {dye_val[d]:.4f} ndi x {dd_region['mean']:+.4f} permil = "
                  f"{dd_site['mean']:+.4f} permil  (range {dd_site['max']:+.4f} ... {dd_site['min']:+.4f})")
            print(f"        total, all 9 regions = {total:+.4f} permil  -> this region: {share:.0f} %")
            rows.append({"region": region, "dye": dye, "scenario": scen, "mode": mode, "site": site,
                         "field": "composite", "Q_Sv": Q, "V_melt_m3": V_melt, "V_region_m3": V_region,
                         "dd18O_region_permil": dd_region["mean"], "dye_site_ndi": dye_val[d],
                         "dd18O_site_permil": dd_site["mean"],
                         "dd18O_site_min": dd_site["min"], "dd18O_site_max": dd_site["max"],
                         "total_all_regions_permil": total, "share_pct": share})
    out = f"figures/worked_example_{region}_{scen}_composite.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
