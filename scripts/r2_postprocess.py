"""Reviewer-2: turn the server outputs of r2_server_extract.py into numbers, tables and draft SI figures.

Run from the repo root (dyetracer env) after copying the server files to data/intermediates/r2/:
  python scripts/r2_postprocess.py steady     R2.M2b/M2c from r2_b1_dye_timeseries.csv
  python scripts/r2_postprocess.py untagged   R2.M4d from r2_maps_surface_*.nc (dye09 = total dye)
  python scripts/r2_postprocess.py depth      R2.M4e from r2_b2_dye_depth_sites.csv
  python scripts/r2_postprocess.py budget     R2.O8 from r2_b2_dye_vertical_budget.csv
  python scripts/r2_postprocess.py velocity   R2.O8 from r2_b3_surface_velocity_17.8k.nc
Outputs: figures/r2_*.csv and figures/r2_*.pdf (draft SI material).
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

R2 = os.environ.get("R2_DIR", "data/intermediates/r2")
REGION_TABLE = "data/intermediates/regionalmeltdischarge_withd18O_nowaterfix.pkl"
DISCHARGE = "data/inputs/discharge_ts.csv"
SCEN = {"17.8k": ("17.8ka", -17800), "18.2k": ("18.2 ka", -18200),
        "19.4k": ("19.4 ka", -19400), "20.7k": ("20.7 ka", -20700)}
DYES = [f"dye{i:02d}" for i in range(9)]  # row order of REGION_TABLE = DYE_TABLE order
FIRST, LAST = 450, 500
SC_COLOR = {"17.8k": "tab:blue", "18.2k": "tab:orange", "19.4k": "tab:green", "20.7k": "tab:red"}
# Global dye inventory per year relative to dye00 (r2_server_extract.py norm). Constant in time = conservative.
# The regional dyes differ (0.22-1.13, scales with the cos(lat) of the region: per-cell normalisation), and dye09
# (total dye) is in other units (0.012). So each dye is converted to flux-equivalent units: dye * F / inventory.
INVENTORY = {
    "xpraj": dict(zip([f"dye{i:02d}" for i in range(10)],
                      [1.000, 0.804, 0.518, 0.223, 0.365, 0.517, 0.667, 1.006, 1.123, 0.012])),  # year 500, 2026-12-04
}


def fluxes():
    """Regional flux (Sv) per scenario and dye, total GLAC-1D flux (Sv) per scenario."""
    g = pd.read_pickle(REGION_TABLE)
    ts = pd.read_csv(DISCHARGE)
    reg, tot = {}, {}
    for sc, (col, t) in SCEN.items():
        reg[sc] = dict(zip(DYES, g[f"Region Melt {col} (Sv)"].values))
        tot[sc] = float(ts.iloc[(ts.t - t).abs().argmin()]["tot"])
    return reg, tot


# ----------------------------------------------------------------------------- R2.M2b / M2c
def plateau_fit(y):
    """Fit y(t) = A (1 - exp(-t/tau)); return A, tau (None if the fit fails)."""
    from scipy.optimize import curve_fit
    t = np.arange(1, len(y) + 1, dtype=float)
    try:
        p, _ = curve_fit(lambda t, a, tau: a * (1 - np.exp(-t / tau)), t, y,
                         p0=(max(y[-50:].mean(), 1e-12), 150.0), bounds=([0, 1], [np.inf, 1e5]), maxfev=20000)
        return p
    except Exception:
        return None, None


def job_steady():
    """Per box: d18O composite (sum of dye x regional d18O lookup) per 50-yr block, and the change of the
    450-500 mean against the 300-450 and 400-450 means. Per-dye plateau fits go to r2_steady_state_perdye.csv
    (the exponential fits are unstable where the dye oscillates, so the block table is the main result)."""
    from precompute_proxymag import build_lookup
    _, lookup = build_lookup()
    df = pd.read_csv(os.path.join(R2, "r2_b1_dye_timeseries.csv"))
    df = df[df.dye.isin(DYES)].copy()
    df["d18O"] = [v * lookup[s][d] for v, s, d in zip(df.value, df.scenario, df.dye)]
    comp = df.groupby(["mode", "scenario", "box", "year"]).d18O.sum().reset_index()
    rows = []
    for (mode, sc, box), g in comp.groupby(["mode", "scenario", "box"]):
        y = g.sort_values("year").d18O.values
        if len(y) < LAST - 1:
            print(f"  skip {mode} {sc} {box}: only {len(y)} years")
            continue
        e = y[FIRST:LAST].mean()
        r = dict(mode=mode, scenario=sc, box=box,
                 **{f"blk{i:03d}_{i + 50:03d}": y[i:i + 50].mean() for i in range(0, 500, 50)},
                 chg_vs_300_450_pct=100 * (e / y[300:450].mean() - 1),
                 chg_vs_400_450_pct=100 * (e / y[400:450].mean() - 1))
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv("figures/r2_steady_state.csv", index=False)
    print("d18O composite: change of the 450-500 mean vs 300-450 / 400-450 (%)")
    print(out.pivot_table(index=["mode", "scenario"], columns="box",
                          values="chg_vs_300_450_pct").round(0).to_string())
    # per-dye plateau fits (diagnostic only)
    pd_rows = []
    for (mode, sc, box, dye), g in df.groupby(["mode", "scenario", "box", "dye"]):
        y = g.sort_values("year").value.values
        if len(y) < LAST:
            continue
        a, tau = plateau_fit(y)
        pd_rows.append(dict(mode=mode, scenario=sc, box=box, dye=dye, mean_450_500=y[FIRST:LAST].mean(),
                            plateau=a, tau_yr=tau))
    pd.DataFrame(pd_rows).to_csv("figures/r2_steady_state_perdye.csv", index=False)
    # draft SI figure: NA-basin composite, 10-yr running mean
    na = comp[comp.box == "NA_basin"]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for ax, m in zip(axs, ("cold", "merid", "zonal")):
        for sc, g in na[na["mode"] == m].groupby("scenario"):
            g = g.sort_values("year")
            ax.plot(g.year, g.d18O.rolling(10, center=True).mean(), label=sc, color=SC_COLOR[sc])
        ax.axvspan(FIRST, LAST, color="0.85", zorder=0)
        ax.set_title(m); ax.set_xlabel("simulation year")
    axs[0].set_ylabel("NA basin d18O anomaly from tagged dyes (permil)")
    axs[0].invert_yaxis(); axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig("figures/r2_steady_state_NA.pdf")
    print("-> figures/r2_steady_state.csv, r2_steady_state_perdye.csv, r2_steady_state_NA.pdf (draft SI figure)")


# ----------------------------------------------------------------------------- R2.M4d
def job_untagged():
    reg, tot = fluxes()
    files = sorted(glob.glob(os.path.join(R2, "r2_maps_surface_*.nc")))
    if not files:
        sys.exit(f"no r2_maps_surface_*.nc in {R2}")
    rows, per_mode = [], {}
    for f in files:
        ds = xr.open_dataset(f)
        mode, sc = ds.attrs["mode"], ds.attrs["scenario"]
        if "dye09" not in ds or bool(np.isnan(ds["dye01"]).all()):
            print(f"  skip {ds.attrs['exp']} ({mode} {sc}): no dye09 file or no years 450-500 on the server")
            continue
        # flux-equivalent fields: dye * F / (inventory per year); the common factor of dye00 cancels in the ratios
        inv = INVENTORY.get(ds.attrs["exp"]) or INVENTORY["xpraj"]
        if ds.attrs["exp"] not in INVENTORY:
            print(f"  note: {ds.attrs['exp']} uses the xpraj inventories (run 'norm' for it to check dye09)")
        total = ds["dye09"] * tot[sc] / inv["dye09"]
        tagged = sum(ds[d] * reg[sc][d] / inv[d] for d in DYES)
        untag = total - tagged
        frac = untag / total
        lat = ds[[c for c in ds.dims if "lat" in c][0]]
        lon = ds[[c for c in ds.dims if "lon" in c][0]]
        lon180 = ((lon + 180) % 360) - 180
        box = (lat >= 20) & (lat <= 65) & (lon180 >= -80) & (lon180 <= 0)
        w = np.cos(np.deg2rad(lat)) * box
        rows.append(dict(mode=mode, scenario=sc, exp=ds.attrs["exp"],
                         tagged_flux_share=sum(reg[sc].values()) / tot[sc],
                         NA_untagged_share_of_total_dye=float(untag.weighted(w).sum() / total.weighted(w).sum()),
                         global_min_untagged=float(untag.min())))
        per_mode.setdefault(mode, []).append(frac)
    out = pd.DataFrame(rows)
    out.to_csv("figures/r2_untagged.csv", index=False)
    print(out.round(3).to_string(index=False))
    print("CHECK: negative untagged values (global_min_untagged << 0) would mean dye09 is not normalised as assumed.")
    modes = [m for m in ("cold", "merid", "zonal") if m in per_mode]
    fig, axs = plt.subplots(1, len(modes), figsize=(4.2 * len(modes), 3.6), squeeze=False)
    for ax, m in zip(axs[0], modes):
        fr = xr.concat(per_mode[m], "run").mean("run")
        lat = fr[[c for c in fr.dims if "lat" in c][0]]
        lon = fr[[c for c in fr.dims if "lon" in c][0]]
        fr = fr.assign_coords({lon.name: ((lon + 180) % 360) - 180}).sortby(lon.name)
        pc = ax.pcolormesh(fr[lon.name], lat, 100 * fr, vmin=0, vmax=100, cmap="viridis", shading="auto")
        ax.set_xlim(-100, 40); ax.set_ylim(0, 85); ax.set_title(m)
    fig.colorbar(pc, ax=axs[0].tolist(), label="untagged share of the total meltwater dye (%)")
    fig.savefig("figures/r2_untagged_share.pdf")
    print("-> figures/r2_untagged.csv, figures/r2_untagged_share.pdf (draft SI figure)")


# ----------------------------------------------------------------------------- R2.M4e
def job_depth():
    from precompute_proxymag import build_lookup
    _, lookup = build_lookup()
    df = pd.read_csv(os.path.join(R2, "r2_b2_dye_depth_sites.csv"))
    df = df[df.dye.isin(DYES)].copy()
    df["d18O"] = [v * lookup[s][d] for v, s, d in zip(df.value, df.scenario, df.dye)]
    tot = df.groupby(["mode", "scenario", "site", "depth_range"]).d18O.sum().unstack("depth_range")
    tot["ratio_0-50"] = tot["0-50m"] / tot["0-10m"]
    tot["ratio_0-100"] = tot["0-100m"] / tot["0-10m"]
    tot.round(3).to_csv("figures/r2_depth_sites.csv")
    print(tot.round(3).to_string())
    # SI table: per site and mode, 0-50 m and 0-100 m mean as % of 0-10 m, mean over the scenarios
    t = tot.dropna(subset=["ratio_0-50"]).reset_index()
    g = t.groupby(["site", "mode"])[["ratio_0-50", "ratio_0-100"]].mean().mul(100).round(0).astype(int)
    cell = (g["ratio_0-50"].astype(str) + " / " + g["ratio_0-100"].astype(str)).unstack("mode")[["cold", "zonal", "merid"]]
    cell.to_csv("figures/r2_depth_sites_SI.csv")
    with open("figures/r2_depth_sites_SI.tex", "w") as f:
        f.write("\\begin{tabular}{@{}lccc@{}}\n\\toprule\n"
                "Site & \\textit{cold} & \\textit{zonal} & \\textit{meridional} \\\\ \\midrule\n")
        for site, r in cell.iterrows():
            f.write(site + " & " + " & ".join(r.values) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    print(cell.to_string())
    print("\nratio to 0-10 m, range over sites and scenarios, per mode:")
    print(tot.groupby("mode")[["ratio_0-50", "ratio_0-100"]].agg(["min", "max"]).round(2).to_string())


# ----------------------------------------------------------------------------- R2.O8
def job_budget():
    """SI table: share of each regional dye inventory (NA box) in the upper 100 m and in the top layer, per AMOC mode
    (mean over the scenarios, min-max in brackets). Region names as in the paper (myconfig.DYES.DYE_TABLE)."""
    from myconfig.DYES import DYE_TABLE
    names = dict(zip(DYE_TABLE.dye, DYE_TABLE.region))
    df = pd.read_csv(os.path.join(R2, "r2_b2_dye_vertical_budget.csv"))
    df = df[df.dye.isin(DYES)].dropna(subset=["frac_to_100m"])  # 18.2k merid has no years 450-500
    # server columns: frac_top_layer = level 1; frac_to_100m = levels 2.. with level top < 100 m (EXCLUDES level 1);
    # with HadCM3 L20 the last such level is ~81-117 m -> "upper 100 m" here = levels 1-7, i.e. ~0-117 m
    df["frac_to_100m"] = df.frac_top_layer + df.frac_to_100m
    df.round(4).to_csv("figures/r2_dye_vertical_budget.csv", index=False)
    g = df.groupby(["dye", "mode"])
    stats = pd.DataFrame({"mean100": 100 * g.frac_to_100m.mean(), "min100": 100 * g.frac_to_100m.min(),
                          "max100": 100 * g.frac_to_100m.max(), "top": 100 * g.frac_top_layer.mean(),
                          "n": g.size()}).reset_index()
    modes = ["cold", "zonal", "merid"]
    cell = lambda r: f"{r.mean100:.1f} ({r.min100:.1f}--{r.max100:.1f})"
    out = stats.assign(cell=stats.apply(cell, axis=1)).pivot(index="dye", columns="mode", values="cell")[modes]
    top = stats.pivot(index="dye", columns="mode", values="top")[modes]
    out.index = [names[d] for d in out.index]; top.index = out.index
    out.to_csv("figures/r2_dye_vertical_budget_SI.csv")
    print("share of the dye inventory in the NA box (20-65N, 80W-0) in the upper 100 m, %: mean (min-max) over scenarios")
    print(out.to_string())
    print("\ntop layer (0-10 m), mean, %"); print(top.round(2).to_string())
    print("scenarios per mode:", stats.groupby("mode").n.max().to_dict())
    with open("figures/r2_dye_vertical_budget_SI.tex", "w") as f:
        f.write("\\begin{tabular}{@{}lccc@{}}\n\\toprule\n"
                "Input region & \\textit{cold} & \\textit{zonal} & \\textit{meridional} \\\\ \\midrule\n")
        for reg, r in out.iterrows():
            f.write(reg.replace("_", "\\_") + " & " + " & ".join(r.values) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    print("-> figures/r2_dye_vertical_budget_SI.csv / .tex (SI table)")


def job_velocity():
    ds = xr.open_dataset(os.path.join(R2, "r2_b3_surface_velocity_17.8k.nc"))
    la = [c for c in ds.dims if "lat" in c][0]
    lo = [c for c in ds.dims if "lon" in c][0]
    ds = ds.assign_coords({lo: ((ds[lo] + 180) % 360) - 180}).sortby(lo)
    sp = {m: np.hypot(ds[f"u_{m}"], ds[f"v_{m}"]) for m in ("cold", "zonal")}
    dsp = sp["cold"] - sp["zonal"]
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    lim = float(np.nanpercentile(np.abs(dsp), 98))
    pc = ax.pcolormesh(ds[lo], ds[la], dsp, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
    s = (slice(None, None, 3), slice(None, None, 3))
    ax.quiver(ds[lo][s[1]], ds[la][s[0]], ds.u_diff.values[s], ds.v_diff.values[s], scale_units="xy", angles="xy")
    ax.set_xlim(-40, 15); ax.set_ylim(30, 75)
    fig.colorbar(pc, ax=ax, shrink=0.85, label="surface speed difference, cold minus zonal (cm s$^{-1}$)")
    ax.set_title("17.8k, years 450-500: cold minus zonal\n(arrows: velocity difference)", fontsize=10)
    ax.set_xlabel("longitude (°E)"); ax.set_ylabel("latitude (°N)"); ax.set_aspect(1.5)
    fig.savefig("figures/r2_surface_velocity_17.8k.pdf")
    box = dsp.sel({la: slice(36, 60)}).where((ds[lo] >= -15) & (ds[lo] <= 0))
    print(f"eastern margin box (36-60N, 15W-0): mean speed difference {float(box.mean()):.4g}, "
          f"cold {float(sp['cold'].sel({la: slice(36, 60)}).where((ds[lo] >= -15) & (ds[lo] <= 0)).mean()):.4g}, "
          f"zonal {float(sp['zonal'].sel({la: slice(36, 60)}).where((ds[lo] >= -15) & (ds[lo] <= 0)).mean()):.4g}")
    print("-> figures/r2_surface_velocity_17.8k.pdf (draft SI figure)")


def job_intvar():
    """R2.M5a SI table: interannual std (years 450-500) of the d18O composite at the marine sites, per mode, as the range
    over the scenarios. Input figures/r2_internal_variability.csv (r2_local_analyses.py intvar); upper bound = dye
    contributions fully correlated (sum of the regional std), the conservative choice."""
    d = pd.read_csv("figures/r2_internal_variability.csv")
    g = d.groupby(["site", "mode"])
    lo, hi = g.std_fully_correlated.min(), g.std_fully_correlated.max()
    mean = g["mean"].mean()
    cell = (lo.map("{:.2f}".format) + "--" + hi.map("{:.2f}".format)).unstack("mode")[["cold", "zonal", "merid"]]
    mcell = mean.map("{:.2f}".format).unstack("mode")[["cold", "zonal", "merid"]]
    order = ["PS2644-5", "MD95-2010", "MD03-2664", "ODP980", "MD95-2042", "MD02-2552"]
    cell, mcell = cell.loc[order], mcell.loc[order]
    cell.to_csv("figures/r2_internal_variability_SI.csv")
    with open("figures/r2_internal_variability_SI.tex", "w") as f:
        f.write("\\begin{tabular}{@{}lccc@{}}\n\\toprule\n"
                "Site & \\textit{cold} & \\textit{zonal} & \\textit{meridional} \\\\ \\midrule\n")
        for site in order:
            f.write(site + " & " + " & ".join(f"{a} ({m})" for a, m in zip(cell.loc[site].values, mcell.loc[site].values))
                    + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    print("std range over scenarios (permil), mean anomaly in brackets"); print(cell.to_string()); print(mcell.to_string())
    print("-> figures/r2_internal_variability_SI.csv / .tex")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root for myconfig
    jobs = {"steady": job_steady, "untagged": job_untagged, "depth": job_depth,
            "budget": job_budget, "velocity": job_velocity, "intvar": job_intvar}
    if len(sys.argv) < 2 or sys.argv[1] not in jobs:
        sys.exit(__doc__)
    jobs[sys.argv[1]]()
