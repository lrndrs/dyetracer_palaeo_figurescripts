"""Reviewer-2 numbers from the local (Zenodo) data, run from the repo root (dyetracer env).

  record   R2.M4b/M4g: per-record table, observed vs composite simulated d18Osw anomaly
           -> figures/r2_record_table.csv
  intvar   R2.M5a: internal variability (std over years 450-500) at the marine sites, per run,
           vs the end-member range (-30/-40 permil) -> figures/r2_internal_variability.csv
  ngrip    R2.O3: NGRIP (and the other land sites) with the cold vs the zonal uptake mask applied
           to the same composite field -> figures/r2_uptake_mask_swap.csv
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(__file__))
from composite_numbers import load  # noqa: E402
from precompute_proxymag import (INTERMED, PROXYSITES, build_lookup, cell_area_2d,  # noqa: E402
                                 extract_land_proxy, extract_ocean_proxy)

SCEN = ["17.8k", "18.2k", "19.4k", "20.7k"]
SCEN_KA = {"17.8k": 17.8, "18.2k": 18.2, "19.4k": 19.4, "20.7k": 20.7}
# observed changes as quoted in the manuscript (Sect. 4.1.2, Overleaf 2026-12-03)
RECORDS = [
    # name, archive, lat, lon, timing (ka), observed change (permil, negative = fresher), reference, note
    ("Irish margin (MD01-2461)", "planktic foram d18Osw", 51.75, -12.92, (18.5, 18.5), -0.3,
     "Peck et al. 2006", "500-yr binning (Stoll et al. 2022)"),
    ("W Iberian margin (MD95-2042 site)", "planktic foram d18Osw", 37.8, -10.1667, (19.0, 19.0), -0.5,
     "Skinner & Shackleton 2006", "Fig. 7 site MD95-2042"),
    ("PS2644-5 (Denmark Strait)", "planktic foram d18Osw", 67.8667, -21.7667, (17.2, 18.4), -1.5,
     "Sarnthein et al. 2025", ">1.5 permil, time segment III"),
    ("Orca Basin (MD02-2552)", "planktic foram d18Osw (Mg/Ca)", 26.95, -91.35, (16.75, 17.75), -1.3,
     "Williams et al. 2010", "binned average"),
]


def composite_fields():
    _, lookup = build_lookup()
    out = {}
    for mode in ("cold", "zonal", "merid"):
        ds = load(mode)
        for scen in SCEN:
            out[(mode, scen)] = sum(ds[f"dye0{d}"] * lookup[scen][f"dye0{d}"] for d in range(9))
    return out, lookup


def job_record():
    fields, _ = composite_fields()
    rows = []
    for name, archive, lat, lon, (t0, t1), obs, ref, note in RECORDS:
        tmid = 0.5 * (t0 + t1)
        near = sorted(SCEN, key=lambda s: abs(SCEN_KA[s] - tmid))[:2]  # two closest snapshots
        for scen in near:
            for mode in ("cold", "zonal", "merid"):
                sim = extract_ocean_proxy(fields[(mode, scen)], lat, lon)
                rows.append(dict(record=name, archive=archive, timing_ka=f"{t0}-{t1}" if t0 != t1 else f"{t0}",
                                 observed=obs, reference=ref, note=note, snapshot=scen, mode=mode,
                                 simulated=round(sim, 3), ratio_obs_sim=round(obs / sim, 1) if sim else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv("figures/r2_record_table.csv", index=False)
    print(df.to_string(index=False))


def job_intvar():
    _, lookup = build_lookup()
    rows = []
    for mode in ("cold", "zonal", "merid"):
        for scen in SCEN:
            f = os.path.join(INTERMED, mode, f"{scen}_mean_std.nc")
            if not os.path.exists(f):
                continue
            ds = xr.open_dataset(f).isel(depth_1=0)
            mean = sum(ds[f"dye0{d}_mean"] * lookup[scen][f"dye0{d}"] for d in range(9))
            # std of the total: dye contributions are not independent -> give both bounds
            sd_corr = sum(abs(ds[f"dye0{d}_std"] * lookup[scen][f"dye0{d}"]) for d in range(9))
            sd_ind = np.sqrt(sum((ds[f"dye0{d}_std"] * lookup[scen][f"dye0{d}"]) ** 2 for d in range(9)))
            for site, info in PROXYSITES.items():
                if info["type"] != "Marine Sediment Core":
                    continue
                m = extract_ocean_proxy(mean, info["lat"], info["lon"])
                rows.append(dict(mode=mode, scenario=scen, site=site, mean=round(m, 3),
                                 std_independent=round(extract_ocean_proxy(sd_ind, info["lat"], info["lon"]), 4),
                                 std_fully_correlated=round(extract_ocean_proxy(sd_corr, info["lat"], info["lon"]), 4),
                                 endmember_range=f"{m * 30 / 35:.3f} to {m * 40 / 35:.3f}"))
    df = pd.DataFrame(rows)
    df.to_csv("figures/r2_internal_variability.csv", index=False)
    print(df.to_string(index=False))


def job_ngrip():
    fields, _ = composite_fields()
    with open(os.path.join(INTERMED, "land_uptakemasks.pkl"), "rb") as f:
        raw = pickle.load(f)
    masks = {"La Vallina (NISA)": raw["NISA_LaVallina"], "Cave Without a Name": raw["NonameCave"],
             "NGRIP": raw["NGRIP"]}
    rows = []
    for (mode, scen), fld in fields.items():
        if mode == "merid":
            continue
        area = cell_area_2d(fld.latitude.values, fld)
        for site, m in masks.items():
            v_cold = extract_land_proxy(fld, m["xqeic"], area)
            v_zon = extract_land_proxy(fld, m["xqeie"], area)
            rows.append(dict(field_mode=mode, scenario=scen, site=site, with_cold_mask=round(v_cold, 3),
                             with_zonal_mask=round(v_zon, 3),
                             mask_effect_pct=round(100 * (v_cold - v_zon) / v_zon, 1) if v_zon else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv("figures/r2_uptake_mask_swap.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    job = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in (("record", job_record), ("intvar", job_intvar), ("ngrip", job_ngrip)):
        if job in (name, "all"):
            print(f"\n=== {name}")
            fn()
