"""NDVI mensuel par commune depuis Google Earth Engine (satellite MODIS MOD13Q1, 250 m, 2000-2025).

Usage :  uv run python scripts/gee_export_ndvi_modis.py --project clarity-tta --start 2000 --end 2025
Produit data/external/ndvi_monthly.csv (code, date, ndvi), lu automatiquement par le pipeline.
Reprend là où il s'est arrêté (cache par année dans data/cache/gee/).

Choix : MODIS donne une série continue depuis 2000, alignée sur notre climat (indispensable pour entraîner l'IA).
Sentinel-2 (10-20 m, depuis 2017) sert, lui, aux indices fins (NDWI, NDBI, occupation du sol) : étape suivante.
Filtre qualité : on garde les pixels « bons » ou « marginaux » (SummaryQA <= 1) ; moyenne mensuelle des composites 16 jours.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from clarity import communes as C
from clarity.config import PATHS

COLL = "MODIS/061/MOD13Q1"


def rows_to_frame(features, year: int) -> pd.DataFrame:
    rows = []
    for f in features:
        p = f["properties"]
        if p.get("ndvi") is None:
            continue
        rows.append({"code": p["code"], "date": pd.Timestamp(year=year, month=int(p["month"]), day=1),
                     "ndvi": p["ndvi"] * 0.0001})          # facteur d'échelle MODIS
    return pd.DataFrame(rows, columns=["code", "date", "ndvi"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--start", type=int, default=2000)
    ap.add_argument("--end", type=int, default=None, help="année de fin (défaut : dernier mois complet disponible)")
    args = ap.parse_args()
    import ee
    from clarity.gee_auth import init_ee
    init_ee(args.project)

    gdf = C.load_real(PATHS["boundaries"])
    geoms = gdf.geometry.simplify(0.001, preserve_topology=True)
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry(g.__geo_interface__), {"code": c}) for c, g in zip(gdf["code"], geoms)])
    pts = {c: p for c, p in zip(gdf["code"], gdf.geometry.representative_point())}
    cache = Path(PATHS["cache"]).parent / "gee"
    cache.mkdir(parents=True, exist_ok=True)
    modis = ee.ImageCollection(COLL)
    from clarity.gee_dates import last_complete_month
    until = last_complete_month(modis, slack_days=16)
    end_year = args.end or until.year
    print(f"Dernier mois complet disponible : {until:%m/%Y}", flush=True)

    def query(year, fcol):
        def f(m):
            start = ee.Date.fromYMD(year, m, 1)
            col = (modis.filterDate(start, start.advance(1, "month"))
                   .map(lambda i: i.select("NDVI").updateMask(i.select("SummaryQA").lte(1)).rename("ndvi")))
            # mois sans aucune image (ex. janvier 2000 : MODIS démarre le 18/02/2000) -> image vide, résultat ignoré
            img = ee.Image(ee.Algorithms.If(col.size().gt(0), col.mean(), ee.Image(0).rename("ndvi").selfMask()))
            out = img.reduceRegions(collection=fcol, reducer=ee.Reducer.mean().setOutputs(["ndvi"]), scale=250, tileScale=4)
            return out.map(lambda x: x.set("month", m))
        res = ee.FeatureCollection(ee.List.sequence(1, until.month if year == until.year else 12).map(f)).flatten().getInfo()
        return rows_to_frame(res["features"], year)

    def fallback_fc(codes):   # communes très petites ou entièrement masquées : moyenne dans un rayon de 3 km
        return ee.FeatureCollection([ee.Feature(ee.Geometry.Point([pts[c].x, pts[c].y]).buffer(3000), {"code": c})
                                     for c in codes])

    frames = []
    for y in range(args.start, end_year + 1):
        f = cache / (f"ndvi_modis_v2_{y}.csv" if y < until.year else f"ndvi_modis_v2_{y}_to{until.month:02d}.csv")
        if f.exists():
            df = pd.read_csv(f, parse_dates=["date"])
            missing = sorted(set(gdf["code"]) - set(df["code"]))
            if missing:                      # communes ajoutées depuis : on ne calcule que celles-là
                sub = [c for c in missing]
                fsub = ee.FeatureCollection([ee.Feature(ee.Geometry(g.__geo_interface__), {"code": c})
                                             for c, g in zip(gdf["code"], geoms) if c in sub])
                add = query(y, fsub)
                still = sorted(set(sub) - set(add["code"]))
                if still:
                    add = pd.concat([add, query(y, fallback_fc(still))], ignore_index=True)
                df = pd.concat([df, add], ignore_index=True)
                df.to_csv(f, index=False)
                print(f"{y} complété ({len(missing)} communes ajoutées)", flush=True)
            frames.append(df)
            continue
        df = query(y, fc)
        if df.empty:
            sys.exit(f"Aucune valeur NDVI reçue pour {y} : arrêt (rien n'a été mis en cache pour cette année).")
        missing = sorted(set(gdf["code"]) - set(df["code"]))
        if missing:
            df = pd.concat([df, query(y, fallback_fc(missing))], ignore_index=True)
        df = df[df["date"] <= until]
        df.to_csv(f, index=False)
        frames.append(df)
        print(f"{y} ok : {len(df)} lignes", flush=True)

    out = pd.concat(frames, ignore_index=True).sort_values(["code", "date"])
    PATHS["ndvi"].parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(PATHS["ndvi"], index=False)
    print(f"\nÉcrit : {PATHS['ndvi']}  ({len(out)} lignes, {out['code'].nunique()} communes)")
    print(out["ndvi"].describe().round(3).to_string())
    manquantes = sorted(set(gdf["code"]) - set(out["code"]))
    if manquantes:
        print("ATTENTION communes sans NDVI :", manquantes)


if __name__ == "__main__":
    main()
