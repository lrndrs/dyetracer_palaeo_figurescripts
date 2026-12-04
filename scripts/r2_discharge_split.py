"""R2.M4d: is Fig. 1a (discharge_ts.csv) with or without the background waterfix, and where is the untagged melt?

discharge_ts.csv comes from mw_protocol.plotting.create_discharge_ts(xoup.wfix.glac_ts.nc, omask, qrparm.waterfix,
unit="kg/m2/s") (Rome et al. 2022 notebook). With unit kg/m2/s, convert_discharge_values SUBTRACTS the waterfix
field672, so 'tot' is meltwater only, summed over all collection regions (NA, GIN, Arctic, Med, Southern Ocean, Pacific).
Check: the global background waterfix is 0.112 Sv, larger than the minimum of 'tot' (0.040 Sv), so 'tot' cannot contain it.

Run: conda run -n dyetracer python scripts/r2_discharge_split.py   -> figures/r2_discharge_split.csv
"""
import sys
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, ".")
from mymodules.myfunc import surface_matrix  # noqa: E402

wf = xr.open_dataset("data/inputs/qrparm.waterfix.hadcm3.nc").field672.squeeze().isel(longitude=slice(0, 288))
wf_sv = float((np.nan_to_num(wf.values) * surface_matrix(wf.longitude.values, wf.latitude.values)).sum() / 1e9)

df = pd.read_csv("data/inputs/discharge_ts.csv")
nowfix = pd.read_pickle("data/intermediates/regionalmeltdischarge_withd18O_nowaterfix.pkl")
cols = {-17800: "Region Melt 17.8ka (Sv)", -18200: "Region Melt 18.2 ka (Sv)",
        -19400: "Region Melt 19.4 ka (Sv)", -20700: "Region Melt 20.7 ka (Sv)"}
rows = []
for t, c in cols.items():
    v = {k: 1e3 * float(np.interp(t, df.t, df[k])) for k in ["elwg", "gin", "arc", "tot"]}
    na = v["elwg"] + v["gin"] + v["arc"]
    tagged = 1e3 * nowfix[c].sum()
    rows.append({"scenario": f"{-t/1000:.1f}k", "tot_mSv": v["tot"], "NA_GIN_Arctic_mSv": na,
                 "Med_SO_Pac_mSv": v["tot"] - na, "tagged_9regions_mSv": tagged,
                 "untagged_NA_Arctic_mSv": na - tagged, "global_waterfix_mSv": 1e3 * wf_sv})
out = pd.DataFrame(rows).round(1)
print(out.to_string(index=False))
print(f"min of tot = {1e3*df.tot.min():.1f} mSv < global waterfix {1e3*wf_sv:.1f} mSv -> tot is meltwater only")
out.to_csv("figures/r2_discharge_split.csv", index=False)
