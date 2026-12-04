"""Infrastructures d'OpenStreetMap par commune : barrages et retenues, rivières, routes principales.

Usage :  uv run python scripts/fetch_osm_features.py
Produit data/external/osm_features.csv (une ligne par commune) :
  n_dams, reservoir_km2, river_km, main_road_km, road_km_per_km2, dist_water_storage_km
(dist_water_storage_km = distance du centre de la commune au barrage ou à la retenue le plus proche.)
Les requêtes Overpass sont découpées en 4 zones et mises en cache : une relance reprend là où elle s'est arrêtée.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import numpy as np
import pandas as pd

from clarity import communes as C
from clarity.config import PATHS

BBOX = (-6.3, 34.5, -3.8, 36.0)          # ouest, sud, est, nord
ROADS = ["motorway", "trunk", "primary", "secondary"]
LAYERS = {
    "dams": {"waterway": "dam"},
    "reservoirs": {"natural": "water", "water": "reservoir"},
    "rivers": {"waterway": "river"},
    "roads": {"highway": ROADS},
}
UTM = 32629


def tiles(bbox, n=2):
    w, s, e, nn = bbox
    xs, ys = np.linspace(w, e, n + 1), np.linspace(s, nn, n + 1)
    return [(xs[i], ys[j], xs[i + 1], ys[j + 1]) for i in range(n) for j in range(n)]


def fetch_layer(name, tags, cache: Path):
    import osmnx as ox
    ox.settings.requests_timeout = 300
    parts = []
    for k, bb in enumerate(tiles(BBOX)):
        f = cache / f"osm_{name}_{k}.geojson"
        if f.exists():
            g = gpd.read_file(f) if f.stat().st_size > 50 else gpd.GeoDataFrame(geometry=[], crs=4326)
        else:
            try:
                g = ox.features_from_bbox(bbox=bb, tags=tags)
                g = g[["geometry"]].reset_index(drop=True)
            except Exception as e:     # zone sans objet : Overpass renvoie une erreur « aucun résultat »
                msg = str(e).lower()
                if "no matching features" in msg or "insufficienterror" in msg.replace(" ", ""):
                    g = gpd.GeoDataFrame(geometry=[], crs=4326)
                else:
                    raise
            g.to_file(f, driver="GeoJSON") if len(g) else f.write_text("")
        parts.append(g)
        print(f"  {name} zone {k + 1}/4 : {len(g)} objets", flush=True)
    out = pd.concat(parts, ignore_index=True) if parts else gpd.GeoDataFrame(geometry=[], crs=4326)
    return gpd.GeoDataFrame(out, geometry="geometry", crs=4326)


def metrics(communes: gpd.GeoDataFrame, layers: dict) -> pd.DataFrame:
    """Calcul par commune (fonction pure, testable). Toutes les couches en EPSG:4326."""
    com = communes.to_crs(UTM)[["code", "geometry"]].reset_index(drop=True)
    area = com.geometry.area / 1e6
    out = pd.DataFrame({"code": com["code"], "area_km2": area})

    def line_km(g):
        if g.empty:
            return pd.Series(0.0, index=com.index)
        g = g.to_crs(UTM)
        g = g[g.geometry.geom_type.isin(["LineString", "MultiLineString"])]
        inter = gpd.overlay(g[["geometry"]], com.reset_index().rename(columns={"index": "i"})[["i", "geometry"]],
                            how="intersection", keep_geom_type=True)
        return (inter.geometry.length / 1000).groupby(inter["i"]).sum().reindex(com.index).fillna(0.0)

    out["river_km"] = line_km(layers["rivers"]).to_numpy()
    out["main_road_km"] = line_km(layers["roads"]).to_numpy()
    out["road_km_per_km2"] = out["main_road_km"] / out["area_km2"]

    res = layers["reservoirs"]
    res = res.to_crs(UTM) if not res.empty else res
    if len(res):
        res = res[res.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
        inter = gpd.overlay(res[["geometry"]], com.reset_index().rename(columns={"index": "i"})[["i", "geometry"]],
                            how="intersection", keep_geom_type=True)
        out["reservoir_km2"] = (inter.geometry.area / 1e6).groupby(inter["i"]).sum().reindex(com.index).fillna(0.0).to_numpy()
    else:
        out["reservoir_km2"] = 0.0

    dams = layers["dams"].to_crs(UTM) if not layers["dams"].empty else layers["dams"]
    pts = dams.geometry.centroid if len(dams) else gpd.GeoSeries([], crs=UTM)
    if len(pts):
        j = gpd.sjoin(gpd.GeoDataFrame(geometry=pts, crs=UTM), com.reset_index().rename(columns={"index": "i"})[["i", "geometry"]],
                      how="inner", predicate="within")
        out["n_dams"] = j.groupby("i").size().reindex(com.index).fillna(0).astype(int).to_numpy()
    else:
        out["n_dams"] = 0

    storage = [g for g in ([pts.unary_union] if len(pts) else []) + ([res.geometry.unary_union] if len(res) else [])]
    centers = com.geometry.representative_point()
    if storage:
        from shapely.ops import unary_union
        target = unary_union(storage)
        out["dist_water_storage_km"] = [round(p.distance(target) / 1000, 2) for p in centers]
    else:
        out["dist_water_storage_km"] = np.nan
    return out.drop(columns="area_km2").round(3)


def main():
    gdf = C.load_real(PATHS["boundaries"])
    cache = Path(PATHS["cache"]).parent / "osm"
    cache.mkdir(parents=True, exist_ok=True)
    layers = {}
    for name, tags in LAYERS.items():
        print(f"{name}…", flush=True)
        layers[name] = fetch_layer(name, tags, cache)
    out = metrics(gdf, layers)
    dst = Path(PATHS["ndvi"]).parent / "osm_features.csv"
    out.to_csv(dst, index=False)
    print(f"\nÉcrit : {dst}  ({len(out)} communes)")
    print(out.drop(columns="code").describe().loc[["min", "mean", "max"]].round(2).to_string())


if __name__ == "__main__":
    main()
