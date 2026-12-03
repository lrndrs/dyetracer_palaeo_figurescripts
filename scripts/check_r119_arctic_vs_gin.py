"""R1.19: same meltwater, different entry point -> how much reaches the North Atlantic?
Composite (ensemble-mean) normalised dye of EIS_Arctic vs EIS_NorwegianSea in the Fig. 4/5 boxes.
Values are per 1 ndi of injected dye, i.e. independent of the flux. Run from repo root (dyetracer env)."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from composite_numbers import load, box_mean
from myconfig.DYES import DYE_TABLE

BOXES = {"NA basin (20-65N,80W-0)": (20, 65, -80, 0),
         "IRD belt (40-48N,45-15W)": (40, 48, -45, -15),
         "GIN (67-73N,8W-5E)": (67, 73, -8, 5)}
name = dict(zip(DYE_TABLE["dye"], DYE_TABLE["region"]))
pick = [d for d, r in name.items() if r in ("EIS_Arctic", "EIS_NorwegianSea")]
for mode in ["cold", "zonal", "merid"]:
    ds = load(mode)
    for d in pick:
        vals = "  ".join(f"{b}: {box_mean(ds[d], bb):.4f}" for b, bb in BOXES.items())
        print(f"{mode:5s} {name[d]:17s} {vals}")
