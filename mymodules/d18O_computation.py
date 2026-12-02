from pathlib import Path
import numpy as np
import xarray as xr
from tqdm import tqdm


def area_weighted_mean(
    field,
    lon_min, lon_max,
    lat_min, lat_max,
    lsm=None,
    return_unweighted=False,
):
    """
    Cosine-latitude area-weighted mean of a 2-D field over a lon/lat box.

    Factors the regional-averaging logic used by ``build_d18O_mean_lookup``
    into a standalone, importable function.

    Parameters
    ----------
    field : xarray.DataArray
        2-D field with latitude/longitude coordinates (named either
        ``latitude``/``longitude`` or ``lat``/``lon``).
    lon_min, lon_max, lat_min, lat_max : float
        Bounding box in degrees. Longitudes may be given in either the
        -180..180 or 0..360 convention; the box is matched to whichever
        convention ``field`` uses, and boxes that wrap the 0/360 meridian
        are handled by concatenation.
    lsm : xarray.DataArray, optional
        Land-sea mask aligned to ``field``. Where ``lsm == 0`` the field is
        kept; elsewhere it is set to NaN (i.e. ``lsm == 0`` marks ocean).
    return_unweighted : bool, default False
        If True, also return the plain (unweighted) box mean.

    Returns
    -------
    float, or (float, float)
        Area-weighted mean, or ``(weighted, unweighted)`` when
        ``return_unweighted`` is True.
    """
    # --- optional land-sea mask ---
    if lsm is not None:
        field = xr.where(lsm == 0, field, np.nan)

    # --- detect coordinate names ---
    lat_name = "latitude" if "latitude" in field.coords else "lat"
    lon_name = "longitude" if "longitude" in field.coords else "lon"

    # --- match the box to the field's longitude convention ---
    lon_values = field[lon_name]
    if lon_values.max() > 180:          # field uses 0-360
        lon_min_sel = lon_min % 360
        lon_max_sel = lon_max % 360
    else:                               # field uses -180..180
        lon_min_sel = lon_min
        lon_max_sel = lon_max

    # --- select the region (handling 0/360 wrap) ---
    if lon_min_sel <= lon_max_sel:
        region = field.sel({
            lon_name: slice(lon_min_sel, lon_max_sel),
            lat_name: slice(lat_min, lat_max),
        })
    else:
        region = xr.concat(
            [
                field.sel({lon_name: slice(lon_min_sel, 360),
                           lat_name: slice(lat_min, lat_max)}),
                field.sel({lon_name: slice(0, lon_max_sel),
                           lat_name: slice(lat_min, lat_max)}),
            ],
            dim=lon_name,
        )

    # --- cosine-latitude area weighting ---
    weights = np.cos(np.deg2rad(region[lat_name]))
    mean_val = region.weighted(weights).mean().item()

    if return_unweighted:
        return mean_val, region.mean().item()
    return mean_val


def build_d18O_lookup(df, column, dye_index=None):
    """
    Build dye → d18O lookup dictionary from a pandas DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Your gdg dataframe

    column : str
        Column containing d18O values (or region/scenario column)

    dye_index : list or None
        Optional list of dye names (dye00...dye08).
        If None, assumes 9 dyes in order.
    """

    import numpy as np
    import xarray as xr

    if dye_index is None:
        dye_index = [f"dye{i:02d}" for i in range(9)]

    values = df[column].values

    if len(values) != len(dye_index):
        raise ValueError(
            f"Mismatch: {len(values)} values vs {len(dye_index)} dyes"
        )

    return dict(zip(dye_index, values))



def build_d18O_mean_lookup(
    experiments,
    d18O_results,
    lon_min,lon_max,
    lat_min,lat_max,
    lsm=None,
    scenarios=("17.8k", "18.2k", "19.4k", "20.7k"),
):
    """
    Precompute area-weighted mean d18O per mode & scenario.
    Skips missing experiments safely.
    """

    mean_lookup = {}
    mean_lookup_old = {}

    # cosine latitude weights (precompute once)
    #weights = np.cos(np.deg2rad(lat))
    #weights = xr.DataArray(weights, coords={lat.name: lat}, dims=[lat.name])

    for mode, scen_dict in tqdm(experiments.items(), desc="modes"):

        mean_lookup[mode] = {}
        mean_lookup_old[mode] = {}

        for scenario in scenarios:

            # -----------------------------------------
            # skip missing scenario (IMPORTANT)
            # -----------------------------------------
            if scenario not in scen_dict:
                continue

            exp = scen_dict[scenario]["exp"]

            # -----------------------------------------
            # skip missing computed results
            # -----------------------------------------
            #if exp not in d18O_results[mode]:
            #    continue


            # -----------------------------------------
            # handle both d18O simulated and predicted fields
            # -----------------------------------------

            field = None

            if exp in d18O_results[mode]:
                print("Using experiment format for", exp)
                field = d18O_results[mode][exp]["d18O"].isel(depth_1=0)
            
            else:
                pred_key = f"{scenario}_d18O_mean"
                print("Looking for", pred_key)
            
                if pred_key in d18O_results[mode]:
                    print("Found prediction")
                    field = d18O_results[mode][pred_key]
                else:
                    print("Not found!")
                    continue

            


            #field = d18O_results[mode][exp]["d18O"].isel(depth_1=0)

            # -----------------------------------------
            # area-weighted mean over the region box
            # (land-sea masking, longitude-convention and 0/360-wrap
            #  handling, and cos-lat weighting all live in
            #  area_weighted_mean)
            # -----------------------------------------
            mean_val, mean_val_old = area_weighted_mean(
                field,
                lon_min, lon_max,
                lat_min, lat_max,
                lsm=lsm,
                return_unweighted=True,
            )

            mean_lookup[mode][scenario] = mean_val
            mean_lookup_old[mode][scenario] = mean_val_old


    return mean_lookup, mean_lookup_old




def compute_d18O(ds, lookup, dyes=None, suffix=""):
    """
    Compute total d18O field from dye tracers.

    Parameters
    ----------
    ds : xarray.Dataset
        Must contain dye variables like:
        dye00, dye01 ... OR dye00_mean etc (via suffix)

    lookup : dict
        dye -> d18O value

    dyes : list or None
        list of dye names (default: inferred from lookup)

    suffix : str
        e.g. "", "_mean", "_std"
    """

    if dyes is None:
        dyes = list(lookup.keys())

    varnames = [f"{d}{suffix}" for d in dyes]

    missing = [v for v in varnames if v not in ds.data_vars]
    if missing:
        raise KeyError(
            f"Missing variables in dataset: {missing}\n"
            f"Available variables: {list(ds.data_vars)}"
        )

    dye_stack = xr.concat(
        [ds[v] for v in varnames],
        dim=xr.IndexVariable("dye", dyes)
    )

    weights = xr.DataArray(
        np.array([lookup[d] for d in dyes]),
        dims="dye",
        coords={"dye": dyes},
    )

    return (dye_stack * weights).sum("dye")




### Main Pipeline


def build_d18O_results(
    experiments,
    result_input,
    d18O_lookup,
    outdir,
    suffix="",
    keep_in_memory=True,
    save=True,
    overwrite=False,
    exclude=(),
):
    """
    Compute d18O fields from an existing results dictionary.

    Parameters
    ----------
    experiments : dict
        EXPERIMENTS configuration dictionary.

    result_input : dict
        Dictionary produced by run_pipeline():
            result_input[state][experiment] -> xarray.Dataset

    d18O_lookup : dict
        Dictionary:
            d18O_lookup[scenario][dye] = isotope value

    outdir : str or Path
        Directory where d18O NetCDF files are stored.

    keep_in_memory : bool
        If True, return xarray Datasets.
        If False, return filenames.

    save : bool
        Save NetCDF files.

    overwrite : bool
        Recompute existing files.

    exclude : iterable
        Experiment IDs to skip.

    Returns
    -------
    results_d18O : dict
        results_d18O[state][experiment]
    """

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    results_d18O = {}

    for state, scenarios in tqdm(experiments.items(), desc="Ocean states"):

        results_d18O[state] = {}

        for scenario, info in tqdm(
            scenarios.items(),
            desc=state,
            leave=False,
        ):

            exp = info["exp"]

            if exp in exclude:
                continue

            outfile = outdir / state / f"{scenario}_d18O.nc"
            outfile.parent.mkdir(parents=True, exist_ok=True)

            # -------------------------------
            # Existing file
            # -------------------------------
            if outfile.exists() and not overwrite:

                if keep_in_memory:
                    results_d18O[state][exp] = xr.open_dataset(outfile)
                else:
                    results_d18O[state][exp] = outfile

                continue

            # -------------------------------
            # Compute
            # -------------------------------
            ds = result_input[state][exp]

            d18O = compute_d18O(
                ds,
                d18O_lookup[scenario],suffix=suffix
            )

            ds_out = xr.Dataset({"d18O": d18O})

            # -------------------------------
            # Save
            # -------------------------------
            if save:
                ds_out.to_netcdf(outfile)

            if keep_in_memory:
                results_d18O[state][exp] = ds_out
            else:
                results_d18O[state][exp] = outfile

    return results_d18O

# =============================================================================
# Source-to-sink steps 1-2: regional melt volume, surface volume, local d18O
# (from DyeQuant_d18O_neu_sourcetosink.ipynb; used by
#  scripts/precompute_regional_d18O.py to rebuild regionalmeltdischarge_withd18O.pkl)
# =============================================================================
SV_TO_M3_PER_YR = 1e6 * 365 * 24 * 3600      # 1 Sv = 1e6 m^3/s; 3.1536e7 s/yr
D18O_MELT = {"max": -30.0, "mean": -35.0, "min": -40.0}   # permil, GLAC-1D ice
SCENARIO_COLS = ["17.8ka", "18.2 ka", "19.4 ka", "20.7 ka"]  # keys used in the pkl
REGION_VARS = ["Med", "Bri", "Fen", "EurArc", "AmeArc", "GIS", "NLau", "SLau", "GulofMex"]  # dye00..dye08


def surface_volume_grid(lon, lat, d_top=0.0, d_bottom=10.0):
    """Volume [m^3] of the top ocean layer (default 0-10 m = HadCM3 level 1) of each grid cell.

    Spherical-shell segment (Kelly & Savric 2020), identical to
    ``mymodules.myfunc.cell_volume`` but vectorised. Cell edges from
    ``grid_utils.create_coordinate_edges``.
    """
    from mymodules.grid_utils import create_coordinate_edges
    r = 6371000.0
    lon_b = np.deg2rad(np.asarray(create_coordinate_edges(np.asarray(lon, float))))
    lat_b = np.deg2rad(np.asarray(create_coordinate_edges(np.asarray(lat, float))))
    dlon = np.abs(np.diff(lon_b))                       # (nlon,)
    dsin = np.abs(np.diff(np.sin(lat_b)))               # (nlat,)
    shell = abs((r - d_bottom) ** 3 - (r - d_top) ** 3) / 3.0
    vol = shell * dsin[:, None] * dlon[None, :]
    return xr.DataArray(vol, coords={"latitude": lat, "longitude": lon},
                        dims=("latitude", "longitude"), name="surface_volume",
                        attrs={"units": "m^3", "layer": f"{d_top}-{d_bottom} m"})


def region_surface_volumes(ds_regions, surface_volume, region_vars=REGION_VARS):
    """Sum of the surface-layer volume over each (binary) dye source-region mask [m^3]."""
    out = []
    for v in region_vars:
        m = ds_regions[v]
        m = m.isel({d: 0 for d in ("t", "depth") if d in m.dims})
        out.append(float((surface_volume * m).sum()))
    return np.array(out)


def mixing_d18O(V_melt, V_region, d18O_melt, d18O_ocean=0.0):
    """Local d18O anomaly [permil] after mixing one year of melt into the region's surface volume."""
    return (V_region * d18O_ocean + V_melt * d18O_melt) / (V_region + V_melt)


def regional_d18O_table(gdf, V_region, scenarios=SCENARIO_COLS, d18O_melt=D18O_MELT):
    """Add surface volume, melt volume and local d18O columns (same names as the shipped pkl)."""
    t = gdf.copy()
    t["surface volume (m^3)"] = V_region
    for sce in scenarios:
        V_melt = t[f"Region Melt {sce} (Sv)"] * SV_TO_M3_PER_YR
        for k in ("max", "min", "mean"):
            dm = d18O_melt[k]
            t[f"{k} ({dm}) region d18O anomaly {sce}"] = mixing_d18O(V_melt, t["surface volume (m^3)"], dm)
        t[f"error region d18O anomaly {sce}"] = (
            t[f"max ({d18O_melt['max']}) region d18O anomaly {sce}"]
            - t[f"min ({d18O_melt['min']}) region d18O anomaly {sce}"]) / 2
        t[f"Region melt volume {sce}"] = V_melt
    return t


def region_flux_sv(field, gdf, lon, lat):
    """Sum a freshwater-flux field [kg m^-2 s^-1] inside each region polygon -> [Sv].

    As in CreateDyemaps_v2_RegionDischarge.ipynb: polygons -> grid mask with
    ``regionmask.mask_geopandas(..., wrap_lon=180)``, flux x full cell area
    (``myfunc.surface_matrix``), / 1e9 (kg/s -> m^3/s with 1000 kg/m^3 -> Sv).
    """
    import regionmask
    from mymodules.myfunc import surface_matrix
    mask = regionmask.mask_geopandas(gdf, lon, lat, wrap_lon=180).values
    flux = np.nan_to_num(np.asarray(field, float)) * surface_matrix(lon, lat)
    return np.array([flux[mask == i].sum() / 1e9 for i in range(len(gdf))])


def subtract_background(gdf, background_sv, scenarios=SCENARIO_COLS):
    """Meltwater-only regional flux: scenario forcing minus the background waterfix (clipped at 0)."""
    t = gdf.copy()
    t["Region Waterfix (Sv)"] = background_sv
    for sce in scenarios:
        col = f"Region Melt {sce} (Sv)"
        net = t[col] - background_sv
        if (net < 0).any():
            print(f"  warning: {sce}: negative melt after subtraction in {list(t.loc[net < 0, 'Name'])}, set to 0")
        t[col] = net.clip(lower=0)
    return t
