"""Occupation du sol par commune depuis Google Earth Engine (ESA WorldCover 2021, 10 m).

Usage :  uv run python scripts/gee_export_landcover.py --project clarity-tta
Produit data/external/landcover.csv : code, surface (km²) par classe, part de chaque classe, cropland_ha.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from clarity import communes as C
from clarity.config import PATHS

CLASSES = {10: "arbres", 20: "arbustes", 30: "prairie", 40: "cultures", 50: "bati", 60: "sol_nu",
           70: "neige", 80: "eau", 90: "zones_humides", 95: "mangrove", 100: "mousses"}
SCALE = 20  # m ; suffisant pour des surfaces communales, 4x plus rapide que 10 m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    args = ap.parse_args()
    import ee
    from clarity.gee_auth import init_ee
    init_ee(args.project)

    gdf = C.load_real(PATHS["boundaries"])
    geoms = gdf.geometry.simplify(0.0005, preserve_topology=True)
    img = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    rows = []
    codes = list(gdf["code"])
    for i in range(0, len(codes), 25):
        sub = [ee.Feature(ee.Geometry(g.__geo_interface__), {"code": c})
               for c, g in zip(codes[i:i + 25], geoms.iloc[i:i + 25])]
        res = img.reduceRegions(collection=ee.FeatureCollection(sub), reducer=ee.Reducer.frequencyHistogram(),
                                scale=SCALE, tileScale=4).getInfo()["features"]
        for f in res:
            h = f["properties"].get("histogram") or {}
            row = {"code": f["properties"]["code"]}
            for k, name in CLASSES.items():
                row[f"{name}_km2"] = float(h.get(str(k), 0)) * SCALE ** 2 / 1e6
            rows.append(row)
        print(f"{min(i + 25, len(codes))}/{len(codes)} communes")
    out = pd.DataFrame(rows)
    km2 = [c for c in out.columns if c.endswith("_km2")]
    out["total_km2"] = out[km2].sum(axis=1)
    for c in km2:
        out[c.replace("_km2", "_pct")] = (100 * out[c] / out["total_km2"]).round(1)
    out["cropland_ha"] = (out["cultures_km2"] * 100).round(0)
    dst = Path(PATHS["ndvi"]).parent / "landcover.csv"
    out.round(3).to_csv(dst, index=False)
    print(f"\nÉcrit : {dst}  ({len(out)} communes)")
    print(out[["cultures_pct", "arbres_pct", "bati_pct", "sol_nu_pct", "cropland_ha"]].describe().loc[["min", "mean", "max"]].round(1))


if __name__ == "__main__":
    main()
