"""Supplementary figures (reviewer comment R1.10): zoomed ensemble spread behind Fig. 3.

Fig. 3 (fig3_dye_propagation.py) marks with thin blue contours where the spread of
the surface dye field across meltwater scenarios (within one AMOC mode) is large:

    std_across_scenarios > 0.01  and  ensemble_mean > 0.005

This script zooms in on those areas, one figure per dye region (merid | zonal | cold):
colour = across-scenario std, thick blue line = the Fig. 3 contour (same definition),
thin grey lines = ensemble-mean isolines. Regions without any contour get no figure.

It also prints, per region and mode, the share of the dyed ocean (mean > 0.005)
inside the contour, and the maximum std, to quantify "only a few regions".

Run from anywhere (anchors itself to the repo root):
    conda run -n dyetracer python scripts/sfig_dye_spread_zoom.py
Outputs: figures/SFig_DyeSpread_<region>.pdf/.png and figures/SFig_DyeSpread_summary.csv
"""
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
os.chdir(_REPO)
os.makedirs("figures", exist_ok=True)

import warnings

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib as mpl
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmcrameri.cm as cmc

from mymodules.dyefield_computation import run_pipeline, build_dye_field_lookup
from myconfig.EXPERIMENTS import EXPERIMENTS
from myconfig.DYES import DYE_TABLE

warnings.filterwarnings("ignore", category=RuntimeWarning)

# --------------------------------------------------
# Settings: identical to Fig. 3
# --------------------------------------------------
STD_THRESHOLD = 0.01
MEAN_THRESHOLD = 0.005
DYE_LIST = [f"dye{i:02d}" for i in range(1, 9)]
STATES = ["merid", "zonal", "cold"]
TITLES = {"merid": "Merid", "zonal": "Zonal", "cold": "Cold"}
# Fig. 3 region colours (column 1 of the published figure)
REGION_COLORS = dict(zip(
    DYE_LIST,
    ["tab:blue", "tab:orange", "tab:green", "tab:red",
     "tab:purple", "tab:brown", "tab:pink", "tab:olive"],
))
DYE_TO_REGION = dict(zip(DYE_TABLE["dye"], DYE_TABLE["region"]))

# New-figure settings
STD_BOUNDS = np.arange(0, 0.0301, 0.0025)   # shared colour scale for all regions
MEAN_LEVELS = [0.01, 0.02, 0.05, 0.1]
MARGIN_DEG = 6.0
MIN_SPAN_LON = 30.0
MIN_SPAN_LAT = 18.0
CONTOUR_COLOR = "blue"


def to_pm180(da):
    """Longitudes 0..360 -> -180..180, sorted (Atlantic becomes contiguous)."""
    da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180)
    return da.sortby("longitude")


def add_cyclic(da):
    """Append the first longitude column at +360 so polar maps have no seam."""
    first = da.isel(longitude=0)
    first = first.assign_coords(longitude=first.longitude + 360)
    return xr.concat([da, first], dim="longitude")


def extent_from_masks(masks):
    """Bounding box of all masked cells across modes, with margin and minimum span."""
    any_mask = sum(m.astype(int) for m in masks) > 0
    lat = any_mask.latitude.values
    lon = any_mask.longitude.values
    rows = np.where(any_mask.values.any(axis=1))[0]
    cols = np.where(any_mask.values.any(axis=0))[0]
    lat0, lat1 = lat[rows.min()], lat[rows.max()]
    lon0, lon1 = lon[cols.min()], lon[cols.max()]
    lon0, lon1 = lon0 - MARGIN_DEG, lon1 + MARGIN_DEG
    lat0, lat1 = lat0 - MARGIN_DEG / 2, lat1 + MARGIN_DEG / 2
    if lon1 - lon0 < MIN_SPAN_LON:
        c = (lon0 + lon1) / 2
        lon0, lon1 = c - MIN_SPAN_LON / 2, c + MIN_SPAN_LON / 2
    if lat1 - lat0 < MIN_SPAN_LAT:
        c = (lat0 + lat1) / 2
        lat0, lat1 = c - MIN_SPAN_LAT / 2, c + MIN_SPAN_LAT / 2
    return [max(lon0, -180), min(lon1, 180), max(lat0, -88), min(lat1, 88)]


def main():
    results = run_pipeline(
        experiments=EXPERIMENTS,
        outdir="data/intermediates/dyestuff_modelpaper/",
        keep_in_memory=True,
        save=False,
        overwrite=False,
        exclude=("xqeic", "xqeie", "xpujm"),
        preflight=False,
    )
    n_members = {m: len(results[m]) for m in STATES}
    print("Scenarios per mode:", n_members)

    lookup = build_dye_field_lookup(results, depth_index=0)

    rows = []
    for dye in DYE_LIST:
        region = DYE_TO_REGION[dye]
        fields = {}
        for mode in STATES:
            mean = to_pm180(lookup[mode]["mean"][dye].load())
            std = to_pm180(lookup[mode]["std"][dye].load())
            mask = (std > STD_THRESHOLD) & (mean > MEAN_THRESHOLD)
            fields[mode] = (mean, std, mask)

            dyed = mean > MEAN_THRESHOLD
            w = np.cos(np.deg2rad(mean.latitude)).broadcast_like(mean)
            frac = float(w.where(mask).sum() / w.where(dyed).sum() * 100) if dyed.any() else 0.0
            rows.append({
                "dye": dye, "region": region, "mode": mode,
                "n_scenarios": n_members[mode],
                "contour_cells": int(mask.sum()),
                "pct_of_dyed_area": round(frac, 2),
                "max_std": round(float(std.where(dyed).max()), 4),
                "max_std_inside": round(float(std.where(mask).max()), 4) if mask.any() else np.nan,
            })

        masks = [fields[m][2] for m in STATES]
        if not any(bool(m.any()) for m in masks):
            print(f"{dye} {region}: no contour in any mode -> no figure")
            continue

        lon0, lon1, lat0, lat1 = extent_from_masks(masks)
        polar = (lon1 - lon0) > 180   # Arctic regions: contour wraps around the pole
        if polar:
            lat0 = min(lat0, 62.0)
            lon0, lon1, lat1 = -180.0, 180.0, 90.0
            proj = ccrs.NorthPolarStereo(central_longitude=-30)
        else:
            proj = ccrs.LambertConformal(
                central_longitude=(lon0 + lon1) / 2,
                central_latitude=(lat0 + lat1) / 2,
                standard_parallels=(lat0 + (lat1 - lat0) / 4, lat1 - (lat1 - lat0) / 4),
                cutoff=lat0 - 20,
            )
        norm = mpl.colors.BoundaryNorm(STD_BOUNDS, ncolors=cmc.lipari_r.N, extend="max")

        fig, axes = plt.subplots(
            1, 3, figsize=(10, 3.9), subplot_kw={"projection": proj},
            layout="constrained",
        )
        for ax, mode in zip(axes, STATES):
            mean, std, mask = fields[mode]
            sub = dict(longitude=slice(lon0 - 10, lon1 + 10),
                       latitude=slice(lat0 - 10, lat1 + 10))
            m_s, s_s, k_s = mean.sel(**sub), std.sel(**sub), mask.sel(**sub)
            if polar:   # close the dateline seam
                m_s, s_s, k_s = (add_cyclic(d) for d in (m_s, s_s, k_s))

            ax.set_extent([lon0, lon1, lat0, lat1], crs=ccrs.PlateCarree())
            ax.add_feature(cfeature.LAND, facecolor="0.85", edgecolor="none", zorder=1)
            pcm = ax.pcolormesh(
                s_s.longitude, s_s.latitude, s_s.where(m_s > MEAN_THRESHOLD / 5),
                cmap=cmc.lipari_r, norm=norm, shading="nearest",
                transform=ccrs.PlateCarree(), zorder=2,
            )
            cs = ax.contour(
                m_s.longitude, m_s.latitude, m_s, levels=MEAN_LEVELS,
                colors="0.35", linewidths=0.5, linestyles="--",
                transform=ccrs.PlateCarree(), zorder=3,
            )
            ax.clabel(cs, fmt="%.2f", fontsize=6, inline=True)
            if k_s.any():
                ax.contour(
                    k_s.longitude, k_s.latitude, k_s.astype(float), levels=[0.5],
                    colors=CONTOUR_COLOR, linewidths=1.3,
                    transform=ccrs.PlateCarree(), zorder=5,
                )
            ax.coastlines(resolution="50m", linewidth=0.6, color="k", zorder=4)
            gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="0.6",
                              x_inline=False, y_inline=False)
            gl.top_labels = gl.right_labels = False
            if polar or ax is not axes[0]:
                gl.left_labels = False
            if polar:
                gl.bottom_labels = False
            gl.xlabel_style = gl.ylabel_style = {"size": 7}
            ax.set_title(f"{TITLES[mode]} (n = {n_members[mode]})", fontsize=10)

        fig.suptitle(region, fontsize=12, color=REGION_COLORS[dye], fontweight="bold")
        cb = fig.colorbar(pcm, ax=axes, location="right", shrink=0.85,
                          extend="max", ticks=STD_BOUNDS[::2])
        cb.set_label("Spread across scenarios\n(std of normalized dye)", fontsize=9)
        cb.ax.tick_params(labelsize=8)

        for ext in ("pdf", "png"):
            fig.savefig(f"figures/SFig_DyeSpread_{region}.{ext}", dpi=300)
        plt.close(fig)
        print(f"{dye} {region}: figure written, extent {lon0:.0f}..{lon1:.0f}E, {lat0:.0f}..{lat1:.0f}N")

    summary = pd.DataFrame(rows)
    summary.to_csv("figures/SFig_DyeSpread_summary.csv", index=False)
    print()
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
