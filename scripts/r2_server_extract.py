#!/usr/bin/env python
"""Reviewer-2 extractions on the Leeds server (reduce there, copy back only small files).

Standalone on purpose (no repo imports): copy this one file to the server and run it in
any env with xarray + netCDF4 + dask.

Jobs (see claude-meltmodelrevision/tmp/R2_friday_runsheet.md):
  inspect  list the time_series folder of one run and print dims/variables of the dye,
           velocity and MLD candidates (run this first; it decides whether B2/B3 work)
  norm     check the dye normalisation (global inventory of each dye relative to dye00; ~1 = same normalisation)
  b1       dye time series: cos-lat weighted surface box means for every year and dye
           -> r2_b1_dye_timeseries.csv            (R2.M2b numbers, R2.M2c, dyeevolve rerun)
  b2       3-D dye, years 450-500: depth-weighted means 0-10/0-50/0-100 m at the six marine
           sites, and the vertical split of the dye inventory in the NA box
           -> r2_b2_dye_depth_sites.csv, r2_b2_dye_vertical_budget.csv   (R2.M4e, R2.O8)
  maps     surface 50-yr mean maps of all dyes incl. dye09 (total dye), one netCDF per run (~1.6 MB each)
           -> r2_maps_surface_<mode>_<scen>_<exp>.nc      (R2.M4d untagged-forcing map, SI)
  b3       surface velocity, years 450-500, 17.8k cold (xpraj) and zonal (xprak):
           -> r2_b3_surface_velocity_17.8k.nc      (R2.O8)
  mld      mixed layer depth per run, from {MLD_DB}/{exp}/time_series/{exp}.oceanmixedpf.monthly.nc,
           same selection as build_mld_lookup (mixLyrDpth_mm_uo, first time step dropped, full segment):
           annual mean and DJFM mean -> r2_mld_<mode>_<scen>_<exp>.nc   (Fig. 1b annual MLD, R2.O5)

Usage:
  python r2_server_extract.py inspect --exp xpraj
  python r2_server_extract.py b1 [--out DIR]
  python r2_server_extract.py b2 [--out DIR]
  python r2_server_extract.py mld [--out DIR]
  python r2_server_extract.py b3   (defaults: {exp}.oceanuvelpf01/oceanvvelpf01.monthly.nc, first variable)
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

BASE_DIR = Path(os.environ.get("HADCM3_DB", "/nfs/annie/earpal/database/experiments"))
MLD_DB = Path(os.environ.get("HADCM3_MLD_DB", "/nfs/see-fs-01_users/eelse/database"))
FIRST_YEAR, LAST_YEAR = 450, 500  # analysis window (index-based, as in dyefield_computation)

# copy of myconfig/EXPERIMENTS.py (dye runs; hires runs left out)
EXPERIMENTS = {
    "cold": {"20.7k": "xpujf", "19.4k": "xpuji", "18.2k": "xpujl", "17.8k": "xpraj"},
    "merid": {"20.7k": "xpujg", "19.4k": "xpujj", "18.2k": "xpujm", "17.8k": "xpral"},
    "zonal": {"20.7k": "xpujh", "19.4k": "xpujk", "17.8k": "xprak"},
}
# lat_min, lat_max, lon_min, lon_max (lon in -180..180); same boxes as Fig. 4/5 and composite_numbers.py
BOXES = {
    "NA_basin": (20, 65, -80, 0),
    "BayOfBiscay": (43, 48, -10, 0),
    "IRD_belt": (40, 48, -45, -15),
    "GIN": (67, 73, -8, 5),
}
# myconfig/PROXYSITES.py, marine sites
SITES = {
    "MD95-2010": (66.6833, -4.5667), "PS2644-5": (67.8667, -21.7667),
    "MD03-2664": (57.4333, -48.6), "ODP980": (55.4833, -14.7),
    "MD95-2042": (37.8, -10.1667), "MD02-2552": (26.95, -91.35),
}
DEPTH_RANGES = {"0-10m": 10, "0-50m": 50, "0-100m": 100}


# ----------------------------------------------------------------------------- helpers
def dye_files(exp):
    return sorted(glob.glob(str(BASE_DIR / exp / "time_series" / f"{exp}.dye0?.annual.nc")))


def open_dyes(exp):
    files = dye_files(exp)
    if not files:
        sys.exit(f"no dye files for {exp} in {BASE_DIR / exp / 'time_series'}")
    # every file holds the same variable name (otracer1_ym_dpth) -> open one by one, name by file (dye00 ... dye09)
    out = {}
    for f in files:
        name = Path(f).name.split(".")[1]
        d = xr.open_dataset(f, chunks={})
        out[name] = d[list(d.data_vars)[0]]
    return xr.Dataset(out)


def dim_like(da, *keys):
    for d in da.dims:
        if any(k in d.lower() for k in keys):
            return d
    return None


def tdim(obj):
    """Time dimension by exact name: dim_like(..., "t") also matches 'latitude' or 'depth_1'."""
    for d in obj.dims:
        if d.lower() in ("t", "time"):
            return d
    for d in obj.dims:
        if d.lower().startswith("t"):
            return d
    sys.exit(f"no time dimension in {tuple(obj.dims)}")


def latlon(da):
    return dim_like(da, "lat"), dim_like(da, "lon")


def lon180(lon):
    return ((lon + 180) % 360) - 180


def box_mask(da, b):
    la, lo = latlon(da)
    lat, lon = da[la], lon180(da[lo])
    la0, la1, lo0, lo1 = b
    return (lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1)


def box_mean(da, b):
    la, lo = latlon(da)
    w = np.cos(np.deg2rad(da[la])) * box_mask(da, b)
    return da.weighted(w.fillna(0)).mean((la, lo))


def nearest4(da, lat, lon, size=2):
    """Cos-lat weighted mean in a +/- size degree box around a site, as
    precompute_proxymag.extract_ocean_proxy (the Fig. 7 ocean-site values)."""
    la, lo = latlon(da)
    m = box_mask(da, (lat - size, lat + size, lon - size, lon + size))
    w = np.cos(np.deg2rad(da[la])) * m
    return da.weighted(w.fillna(0)).mean((la, lo))


def window(ds):
    t = tdim(ds)
    return ds.isel({t: slice(FIRST_YEAR, LAST_YEAR)}), t


def layer_thickness(depth):
    """Thickness of each model level from level centres (m)."""
    z = np.asarray(depth, dtype=float)
    edges = np.concatenate([[0.0], 0.5 * (z[1:] + z[:-1]), [z[-1] + 0.5 * (z[-1] - z[-2])]])
    return np.diff(edges), edges


def depth_weights(depth, zmax):
    thk, edges = layer_thickness(depth)
    part = np.clip(np.minimum(edges[1:], zmax) - edges[:-1], 0, None)
    return xr.DataArray(part, dims=["__z"])


# ----------------------------------------------------------------------------- jobs
def job_inspect(exp):
    d = BASE_DIR / exp / "time_series"
    names = sorted(os.listdir(d))
    print(f"{d}: {len(names)} files")
    for key in ("dye", "u_", "v_", "vel", "uo", "vo", "mld", "mixed", "ocean", "insitu"):
        hits = [n for n in names if key in n.lower()]
        if hits:
            print(f"  *{key}*: {hits[:12]}{' ...' if len(hits) > 12 else ''}")
    for f in dye_files(exp)[:1]:
        with xr.open_dataset(f) as ds:
            print("\nfirst dye file:", Path(f).name)
            print(ds)


def job_b1(out):
    rows = []
    for mode, scen in EXPERIMENTS.items():
        for sc, exp in scen.items():
            ds = open_dyes(exp)
            z = dim_like(ds[list(ds.data_vars)[0]], "depth", "lev", "z")
            if z:
                ds = ds.isel({z: 0})
            t = tdim(ds)
            for dye in ds.data_vars:
                for b, bb in BOXES.items():
                    ts = box_mean(ds[dye], bb).load().values.ravel()
                    for year, v in enumerate(ts, start=1):
                        rows.append((mode, sc, exp, dye, b, year, float(v)))
            print(f"b1 {mode} {sc} {exp}: {ds.sizes[t]} years", flush=True)
    df = pd.DataFrame(rows, columns=["mode", "scenario", "exp", "dye", "box", "year", "value"])
    df.to_csv(out / "r2_b1_dye_timeseries.csv", index=False)
    print("->", out / "r2_b1_dye_timeseries.csv", len(df), "rows")


def job_b2(out):
    rows, budget = [], []
    for mode, scen in EXPERIMENTS.items():
        for sc, exp in scen.items():
            ds = open_dyes(exp)
            ds, t = window(ds)
            first = ds[list(ds.data_vars)[0]]
            z = dim_like(first, "depth", "lev", "z")
            if z is None or first.sizes[z] == 1:
                sys.exit(f"{exp}: dye files have no depth dimension ({first.dims}); "
                         "find the 3-D dye output with 'inspect' first")
            depth = ds[z].values
            thk, _ = layer_thickness(depth)
            for dye in ds.data_vars:
                m = ds[dye].mean(t).load()
                for site, (la, lo) in SITES.items():
                    prof = nearest4(m, la, lo)
                    for name, zmax in DEPTH_RANGES.items():
                        w = depth_weights(depth, zmax).rename({"__z": z})
                        rows.append((mode, sc, exp, dye, site, name,
                                     float((prof * w).sum(z) / w.sum())))
                # vertical split of the inventory in the NA box (area x thickness weighted)
                la_, lo_ = latlon(m)
                area = np.cos(np.deg2rad(m[la_])) * box_mask(m, BOXES["NA_basin"])
                inv = (m * xr.DataArray(thk, dims=[z]) * area).sum((la_, lo_))
                tot = float(inv.sum())
                lev_top = np.concatenate([[0.0], np.cumsum(thk)[:-1]])
                surf = float(inv.isel({z: 0}))
                mid = float(inv.where(xr.DataArray((lev_top >= thk[0]) & (lev_top < 100), dims=[z]), 0).sum())
                deep = float(inv.where(xr.DataArray(lev_top >= 100, dims=[z]), 0).sum())
                budget.append((mode, sc, exp, dye, surf / tot if tot else np.nan,
                               mid / tot if tot else np.nan, deep / tot if tot else np.nan, tot))
            print(f"b2 {mode} {sc} {exp} done", flush=True)
    pd.DataFrame(rows, columns=["mode", "scenario", "exp", "dye", "site", "depth_range", "value"]) \
        .to_csv(out / "r2_b2_dye_depth_sites.csv", index=False)
    pd.DataFrame(budget, columns=["mode", "scenario", "exp", "dye", "frac_top_layer",
                                  "frac_to_100m", "frac_below_100m", "inventory_rel"]) \
        .to_csv(out / "r2_b2_dye_vertical_budget.csv", index=False)
    print("->", out / "r2_b2_dye_depth_sites.csv", "and", out / "r2_b2_dye_vertical_budget.csv")


def job_norm(exp):
    """Check dye normalisation: global volume integral of each dye at a few years. The dyes are conservative, so the
    inventory grows by the input; equal inventories (ratio ~1 to dye00) = same normalisation (1 ndi/yr per dye)."""
    ds = open_dyes(exp)
    first = ds[list(ds.data_vars)[0]]
    z = dim_like(first, "depth", "lev", "z")
    la, lo = latlon(first)
    t = tdim(ds)
    thk, _ = layer_thickness(ds[z].values)
    w = xr.DataArray(thk, dims=[z]) * np.cos(np.deg2rad(ds[la]))
    print(f"{exp}: relative global inventory (sum dye x layer thickness x cos lat), ratio to dye00")
    for i in (0, 9, 99, ds.sizes[t] - 1):
        inv = {d: float((ds[d].isel({t: i}) * w).sum(skipna=True)) for d in ds.data_vars}
        ref = inv["dye00"]
        print(f"  year {i + 1:3d}: " + "  ".join(f"{d} {v / ref:.3f}" for d, v in inv.items()), flush=True)


def job_maps(out):
    """Surface (top layer) 50-yr mean (years 450-500) of all dyes incl. dye09 (= total dye), one file per run.
    For the untagged-forcing map (R2.M4d): dye09 minus the flux-weighted sum of dye00-dye08, computed locally."""
    for mode, scen in EXPERIMENTS.items():
        for sc, exp in scen.items():
            ds = open_dyes(exp)
            z = dim_like(ds[list(ds.data_vars)[0]], "depth", "lev", "z")
            if z:
                ds = ds.isel({z: 0})
            ds, t = window(ds)
            m = ds.mean(t).load()
            m.attrs.update(mode=mode, scenario=sc, exp=exp, years=f"{FIRST_YEAR}-{LAST_YEAR} (index)",
                           note="dye09 = total dye (Laura 2026-12-04)")
            f = out / f"r2_maps_surface_{mode}_{sc}_{exp}.nc"
            m.to_netcdf(f)
            print("maps ->", f.name, flush=True)


def job_b3(out, uvar, vvar, ufile, vfile):
    res = {}
    for mode, exp in (("cold", "xpraj"), ("zonal", "xprak")):
        d = BASE_DIR / exp / "time_series"
        fu = sorted(glob.glob(str(d / ufile.format(exp=exp))))
        fv = sorted(glob.glob(str(d / (vfile or ufile).format(exp=exp))))
        if not fu or not fv:
            sys.exit(f"{exp}: no files for {ufile} / {vfile} in {d}; run 'inspect' first")
        du = xr.open_mfdataset(fu, combine="by_coords")
        dv = xr.open_mfdataset(fv, combine="by_coords")
        u = du[uvar or list(du.data_vars)[0]]
        v = dv[vvar or list(dv.data_vars)[0]]
        td = tdim(u)
        nper = u.sizes[td] // 500 if u.sizes[td] >= 1000 else 1  # monthly -> 12 per year
        u = u.isel({td: slice(FIRST_YEAR * nper, LAST_YEAR * nper)})
        v = v.isel({td: slice(FIRST_YEAR * nper, LAST_YEAR * nper)})
        z = dim_like(u, "depth", "lev", "z")
        if z:
            u, v = u.isel({z: 0}), v.isel({z: 0})
        res[f"u_{mode}"] = u.mean(td).load()
        res[f"v_{mode}"] = v.mean(td).load()
        print(f"b3 {exp}: {nper} steps/yr, dims {u.dims}", flush=True)
    ds = xr.Dataset(res)
    ds["u_diff"] = ds["u_cold"] - ds["u_zonal"]
    ds["v_diff"] = ds["v_cold"] - ds["v_zonal"]
    ds.attrs["note"] = f"surface velocity, years {FIRST_YEAR}-{LAST_YEAR}, 17.8k cold (xpraj) minus zonal (xprak)"
    ds.to_netcdf(out / "r2_b3_surface_velocity_17.8k.nc")
    print("->", out / "r2_b3_surface_velocity_17.8k.nc")


def job_mld(out):
    """Annual-mean and DJFM-mean MLD over the full segment, as in mymodules.dyefield_computation.build_mld_lookup."""
    for mode, scen in EXPERIMENTS.items():
        for sc, exp in scen.items():
            fn = MLD_DB / exp / "time_series" / f"{exp}.oceanmixedpf.monthly.nc"
            if not fn.exists():
                print("missing", fn, flush=True)
                continue
            ds = xr.open_dataset(fn)
            mld = ds.mixLyrDpth_mm_uo.isel(unspecified=0, drop=True)[1:]
            annual = mld.mean("t").load()
            djfm = mld.where(mld.t.dt.month.isin([12, 1, 2, 3]), drop=True).mean("t").load()
            o = xr.Dataset({"mld_annual": annual, "mld_djfm": djfm})
            o.attrs.update(mode=mode, scenario=sc, exp=exp, n_months=int(mld.sizes["t"]),
                           note="full segment, first time step dropped (as build_mld_lookup)")
            f = out / f"r2_mld_{mode}_{sc}_{exp}.nc"
            o.to_netcdf(f)
            print("mld ->", f.name, flush=True)
            ds.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", choices=["inspect", "norm", "b1", "b2", "b3", "maps", "mld"])
    ap.add_argument("--exp", default="xpraj")
    ap.add_argument("--out", default=".")
    ap.add_argument("--uvar"); ap.add_argument("--vvar")
    ap.add_argument("--ufile", help="glob inside time_series/, {exp} is replaced, e.g. '{exp}.ucurr.annual.nc'")
    ap.add_argument("--vfile")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.job == "inspect":
        job_inspect(a.exp)
    elif a.job == "norm":
        job_norm(a.exp)
    elif a.job == "b1":
        job_b1(out)
    elif a.job == "b2":
        job_b2(out)
    elif a.job == "maps":
        job_maps(out)
    elif a.job == "mld":
        job_mld(out)
    else:
        job_b3(out, a.uvar, a.vvar, a.ufile or "{exp}.oceanuvelpf01.monthly.nc",
               a.vfile or "{exp}.oceanvvelpf01.monthly.nc")


if __name__ == "__main__":
    main()
