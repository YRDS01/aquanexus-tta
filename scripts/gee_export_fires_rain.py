"""Feux actifs (NASA FIRMS) et pluie (CHIRPS) par commune et par mois, depuis Google Earth Engine.

Usage :  uv run python scripts/gee_export_fires_rain.py --project clarity-tta --start 2001 --end 2025
Produit data/external/fires_monthly.csv (code, date, fire_count)  et  data/external/chirps_monthly.csv (code, date, chirps_mm).
Incrémental : une année déjà calculée n'est pas recalculée (cache dans data/cache/gee/), sauf l'année en cours et la précédente.

FIRMS (MODIS, 1 km, depuis nov. 2000) : fire_count = nombre de détections (pixel-jours) de confiance >= 30 %.
CHIRPS (5 km, depuis 1981) : somme mensuelle en mm, moyenne sur la commune (source de pluie indépendante d'ERA5).
"""
import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from clarity import communes as C
from clarity.config import PATHS
from clarity.gee_dates import last_complete_month

OUT_DIR = Path(PATHS["ndvi"]).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--start", type=int, default=2001)
    ap.add_argument("--end", type=int, default=None, help="année de fin (défaut : dernier mois complet disponible)")
    args = ap.parse_args()
    import ee
    from clarity.gee_auth import init_ee
    init_ee(args.project)

    gdf = C.load_real(PATHS["boundaries"])
    geoms = gdf.geometry.simplify(0.001, preserve_topology=True)
    codes = list(gdf["code"])
    pts = {c: p for c, p in zip(codes, gdf.geometry.representative_point())}
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry(g.__geo_interface__), {"code": c}) for c, g in zip(codes, geoms)])
    cache = Path(PATHS["cache"]).parent / "gee"
    cache.mkdir(parents=True, exist_ok=True)

    firms = ee.ImageCollection("FIRMS")
    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")

    def fires_img(start):
        col = (firms.filterDate(start, start.advance(1, "month"))
               .map(lambda i: i.select("confidence").gte(30).unmask(0).rename("v")))
        return ee.Image(ee.Algorithms.If(col.size().gt(0), col.sum(), ee.Image(0).rename("v")))

    def rain_img(start):
        return chirps.filterDate(start, start.advance(1, "month")).select("precipitation").sum().rename("v")

    SPEC = {"fires": dict(img=fires_img, red=ee.Reducer.sum(), scale=1000, col="fire_count"),
            "chirps": dict(img=rain_img, red=ee.Reducer.mean(), scale=5566, col="chirps_mm")}

    def query(kind, year, fcol):
        s = SPEC[kind]

        def f(m):
            start = ee.Date.fromYMD(year, m, 1)
            out = s["img"](start).reduceRegions(collection=fcol, reducer=s["red"].setOutputs(["v"]),
                                                scale=s["scale"], tileScale=4)
            return out.map(lambda x: x.set("month", m))
        res = ee.FeatureCollection(ee.List.sequence(1, until.month if year == until.year else 12).map(f)).flatten().getInfo()["features"]
        rows = [{"code": x["properties"]["code"], "date": pd.Timestamp(year=year, month=int(x["properties"]["month"]), day=1),
                 s["col"]: x["properties"].get("v")} for x in res]
        return pd.DataFrame(rows, columns=["code", "date", s["col"]])

    def fallback_fc(c_list, km):   # communes plus petites qu'un pixel : moyenne dans un rayon
        return ee.FeatureCollection([ee.Feature(ee.Geometry.Point([pts[c].x, pts[c].y]).buffer(km * 1000), {"code": c})
                                     for c in c_list])

    today = date.today()
    for kind in ("fires", "chirps"):
        col = SPEC[kind]["col"]
        until = last_complete_month(firms if kind == "fires" else chirps)
        end_year = args.end or until.year
        print(f"{kind} : dernier mois complet disponible {until:%m/%Y}", flush=True)
        frames = []
        for y in range(args.start, end_year + 1):
            f = cache / (f"{kind}_{y}.csv" if y < until.year else f"{kind}_{y}_to{until.month:02d}.csv")
            stale = y >= today.year - 1          # années récentes : toujours recalculées (données encore complétées)
            if f.exists() and not stale:
                df = pd.read_csv(f, parse_dates=["date"], dtype={"code": str})
            else:
                df = query(kind, y, fc)
                miss = sorted(set(codes) - set(df.dropna(subset=[col])["code"]))
                if miss:
                    add = query(kind, y, fallback_fc(miss, 6 if kind == "chirps" else 3))
                    df = pd.concat([df[~df["code"].isin(miss)], add], ignore_index=True)
                df = df[df["date"] <= until]
                df.to_csv(f, index=False)
                print(f"{kind} {y} ok : {len(df)} lignes", flush=True)
            frames.append(df)
        out = pd.concat(frames, ignore_index=True).sort_values(["code", "date"])
        dst = OUT_DIR / ("fires_monthly.csv" if kind == "fires" else "chirps_monthly.csv")
        out.to_csv(dst, index=False)
        print(f"\nÉcrit : {dst}  ({len(out)} lignes, {out['code'].nunique()} communes)")
        print(out[col].describe().round(2).to_string(), "\n")


if __name__ == "__main__":
    main()
