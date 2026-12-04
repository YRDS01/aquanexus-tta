"""Climat mensuel par commune depuis Google Earth Engine (ERA5-Land journalier, 2000-2025). Sans quota Open-Meteo.

Usage :  uv run python scripts/gee_export_climate.py --project clarity-tta --start 2000 --end 2025
Reprend là où il s'est arrêté (un fichier cache par année dans data/cache/gee/).
Produit data/processed/climate_monthly.csv (l'ancien fichier est sauvegardé en .bak.csv).

Variables (ERA5-Land, ~9 km) :
  tmean, tmax      température de l'air à 2 m (°C)
  precip           précipitations (mm/mois) ; rx1day = pluie maximale d'un jour
  et0              ET0 de Hargreaves-Samani (FAO-56, éq. 52) calculée avec tmean, tmax, tmin et la latitude (mm/mois).
                   (L'évaporation potentielle brute d'ERA5-Land est trop surestimée en climat sec : écartée.)
  rad_mj           rayonnement solaire descendant (MJ/m²/jour)
  soil_moist       humidité du sol 0-7 cm (m³/m³)
  wind100          vent à 100 m (m/s) ESTIMÉ : ERA5-Land ne fournit que 10 m ; extrapolation en loi de puissance (exposant 0,143)
  wind100_v3       moyenne du cube de ce vent (pour le potentiel éolien)
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from clarity import communes as C
from clarity.config import PATHS

COLL = "ECMWF/ERA5_LAND/DAILY_AGGR"
SHEAR = 10 ** 0.143          # (100 m / 10 m) ** 0.143
OUT_COLS = ["code", "date", "tmean", "tmax", "tmin", "precip", "et0", "rad_mj", "soil_moist",
            "wind100", "wind100_v3", "rx1day", "hot_days", "dry_days"]


def hargreaves_et0(tmean, tmax, tmin, lat_deg, month, year=2001):
    """ET0 mensuelle (mm) de Hargreaves-Samani : 0,0023 * Ra * (Tmoy + 17,8) * sqrt(Tmax - Tmin) * nb de jours."""
    d15 = pd.to_datetime({"year": year, "month": month, "day": 15}).dt.day_of_year.to_numpy() if hasattr(month, "__len__") \
        else pd.Timestamp(year=year, month=int(month), day=15).dayofyear
    phi = np.radians(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * d15 / 365)
    dec = 0.409 * np.sin(2 * np.pi * d15 / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1, 1))
    ra = 24 * 60 / np.pi * 0.0820 * dr * (ws * np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.sin(ws))
    ra_mm = 0.408 * ra
    ndays = pd.to_datetime({"year": year, "month": month, "day": 1}).dt.days_in_month.to_numpy() \
        if hasattr(month, "__len__") else pd.Timestamp(year=year, month=int(month), day=1).days_in_month
    return 0.0023 * ra_mm * (np.asarray(tmean) + 17.8) * np.sqrt(np.clip(np.asarray(tmax) - np.asarray(tmin), 0, None)) * ndays


def rows_to_frame(features, year: int, lat_by_code: dict) -> pd.DataFrame:
    """Transforme les entités renvoyées par Earth Engine en table mensuelle (fonction pure, testable)."""
    rows = []
    for f in features:
        p = f["properties"]
        if p.get("tmean") is None:
            continue
        rows.append({
            "code": p["code"], "date": pd.Timestamp(year=year, month=int(p["month"]), day=1),
            "tmean": p["tmean"] - 273.15, "tmax": p["tmax"] - 273.15, "tmin": p["tmin"] - 273.15,
            "precip": p["precip"] * 1000.0, "et0": np.nan,
            "rad_mj": p["rad"] / 1e6, "soil_moist": p["sm"],
            "wind100": p["ws"] * SHEAR, "wind100_v3": p["ws3"] * SHEAR ** 3,
            "rx1day": p["rx1"] * 1000.0, "hot_days": p["hot"], "dry_days": p["dry"],
        })
    df = pd.DataFrame(rows, columns=OUT_COLS)
    if len(df):
        df["et0"] = hargreaves_et0(df["tmean"], df["tmax"], df["tmin"],
                                   df["code"].map(lat_by_code).to_numpy(float), df["date"].dt.month)
    return df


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
    geoms = gdf.geometry.simplify(0.002, preserve_topology=True)
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry(g.__geo_interface__), {"code": c})
                               for c, g in zip(gdf["code"], geoms)])
    cache = Path(PATHS["cache"]).parent / "gee"
    cache.mkdir(parents=True, exist_ok=True)
    era = ee.ImageCollection(COLL)
    from clarity.gee_dates import last_complete_month
    until = last_complete_month(era)
    end_year = args.end or until.year
    print(f"Dernier mois complet disponible : {until:%m/%Y}", flush=True)

    def daily(img):
        ws = img.select("u_component_of_wind_10m").hypot(img.select("v_component_of_wind_10m")).rename("ws")
        tmax = img.select("temperature_2m_max")
        pr = img.select("total_precipitation_sum")
        return (ws.addBands(ws.pow(3).rename("ws3"))
                .addBands(img.select("temperature_2m").rename("tmean")).addBands(tmax.rename("tmax")).addBands(img.select("temperature_2m_min").rename("tmin"))
                .addBands(pr.rename("precip"))
                .addBands(img.select("surface_solar_radiation_downwards_sum").rename("rad"))
                .addBands(img.select("volumetric_soil_water_layer_1").rename("sm"))
                .addBands(pr.rename("rx1"))
                .addBands(tmax.gt(273.15 + 35).rename("hot")).addBands(pr.lt(0.001).rename("dry")))

    def one_month(year, fc):
        def f(m):
            start = ee.Date.fromYMD(year, m, 1)
            col = era.filterDate(start, start.advance(1, "month")).map(daily)
            mean = col.select(["ws", "ws3", "tmean", "tmax", "tmin", "rad", "sm"]).mean()
            tot = col.select(["precip", "hot", "dry"]).sum()
            mx = col.select(["rx1"]).max()
            img = mean.addBands(tot).addBands(mx)
            out = img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=11132, tileScale=4)
            return out.map(lambda x: x.set("month", m))
        return f

    lat_by_code = dict(zip(gdf["code"], gdf["lat"]))
    pts = {c: p for c, p in zip(gdf["code"], gdf.geometry.representative_point())}

    def query(year, fcol):
        res = ee.FeatureCollection(ee.List.sequence(1, until.month if year == until.year else 12).map(one_month(year, fcol))).flatten().getInfo()
        return rows_to_frame(res["features"], year, lat_by_code)

    def fallback_fc(codes):
        """Communes plus petites qu'une cellule ou côtières (point en mer, masqué dans ERA5-Land) :
        moyenne des cellules TERRESTRES dans un rayon de 15 km autour du point intérieur."""
        return ee.FeatureCollection([ee.Feature(ee.Geometry.Point([pts[c].x, pts[c].y]).buffer(15000), {"code": c})
                                     for c in codes])

    frames = []
    for y in range(args.start, end_year + 1):
        f = cache / (f"climate_v2_{y}.csv" if y < until.year else f"climate_v2_{y}_to{until.month:02d}.csv")
        if f.exists():
            df = pd.read_csv(f, parse_dates=["date"])
            missing = sorted(set(gdf["code"]) - set(df["code"]))
            if missing:
                df = pd.concat([df, query(y, fallback_fc(missing))], ignore_index=True)
                df.to_csv(f, index=False)
                print(f"{y} complété ({len(missing)} communes ajoutées)", flush=True)
            frames.append(df)
            continue
        df = query(y, fc)
        missing = sorted(set(gdf["code"]) - set(df["code"]))
        if missing:   # communes plus petites qu'une cellule : on lit la cellule de leur point intérieur
            df = pd.concat([df, query(y, fallback_fc(missing))], ignore_index=True)
            print(f"  {len(missing)} communes côtières/petites lues dans un rayon de 15 km")
        df = df[df["date"] <= until]
        df.to_csv(f, index=False)
        frames.append(df)
        print(f"{y} ok : {len(df)} lignes", flush=True)

    out = pd.concat(frames, ignore_index=True).sort_values(["code", "date"])
    p = Path(PATHS["climate"])
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        shutil.copy(p, p.with_suffix(".bak.csv"))
    out.to_csv(p, index=False)
    print(f"\nÉcrit : {p}  ({len(out)} lignes, {out['code'].nunique()} communes)")
    print(out.drop(columns=["code", "date"]).agg(["min", "mean", "max"]).T.round(2).to_string())
    manquantes = sorted(set(gdf["code"]) - set(out["code"]))
    if manquantes:
        print("ATTENTION communes sans donnée climatique :", manquantes)


if __name__ == "__main__":
    main()
