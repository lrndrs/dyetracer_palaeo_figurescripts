"""Which regional meltwater table the d18O figures use.

  nowaterfix (default, revision): regional forcing minus the HadCM3 background waterfix,
                                  i.e. deglacial meltwater only
  published  (submitted version): regional forcing incl. the waterfix

Switch with the environment variable D18O_VARIANT, e.g.
    D18O_VARIANT=published python scripts/fig7_proxy_summary.py
Each variant keeps its own d18O / proxymag caches, so switching never reuses stale files.
"""
import os

VARIANT = os.environ.get("D18O_VARIANT", "nowaterfix")
if VARIANT not in ("nowaterfix", "published"):
    raise ValueError(f"D18O_VARIANT must be 'nowaterfix' or 'published', not {VARIANT!r}")

_I = "data/intermediates"
_D = f"{_I}/dyestuff_modelpaper"
if VARIANT == "published":
    REGION_TABLE = f"{_I}/regionalmeltdischarge_withd18O.pkl"
    D18O_DIR = f"{_D}/"
    PROXYMAG = f"{_D}/proxymag.pkl"
else:
    REGION_TABLE = f"{_I}/regionalmeltdischarge_withd18O_nowaterfix.pkl"
    D18O_DIR = f"{_D}/d18O_nowaterfix/"
    PROXYMAG = f"{_D}/proxymag_nowaterfix.pkl"
