"""Réintègre les communes retirées à tort par clean_boundaries.py (Assilah, Jbel Lahbib).

Dans OpenStreetMap, ces deux polygones englobent des communes voisines (ce sont des circonscriptions). La commune
elle-même est reconstituée comme : polygone englobant MOINS les communes voisines qu'il contient.
Le résultat est une approximation : à contrôler sur la carte. Source : data/boundaries/tta_communes_osm.bak.geojson.
Usage :  uv run python scripts/add_missing_communes.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import pandas as pd

from clarity.config import PATHS

WANTED = {"assilah": "Assilah", "jbel lahbib": "Jbel Lahbib"}
MIN_KM2 = 2.0


def geocode_polygon(name):
    """Contour de la ville demandé directement à OpenStreetMap (Nominatim). None si absent ou invraisemblable."""
    try:
        import osmnx as ox
        g = ox.geocode_to_gdf(f"{name}, Maroc")
    except Exception as e:
        print(f"{name} : recherche OpenStreetMap impossible ({str(e)[:80]})")
        return None
    geom = g.geometry.iloc[0]
    if geom.geom_type not in ("Polygon", "MultiPolygon"):
        print(f"{name} : OpenStreetMap ne renvoie qu'un point, pas un contour")
        return None
    km2 = gpd.GeoSeries([geom], crs=4326).to_crs(32629).area.iloc[0] / 1e6
    if not 2 <= km2 <= 800:
        print(f"{name} : contour OpenStreetMap de {km2:.0f} km² jugé invraisemblable : écarté")
        return None
    return geom


def norm(s):
    return str(s).strip().lower()


def rebuild(current: gpd.GeoDataFrame, backup: gpd.GeoDataFrame):
    cur = current.to_crs(32629)
    bak = backup.to_crs(32629)
    new = []
    for _, r in bak.iterrows():
        key = norm(r["name_fr"])
        if key not in WANTED or any(norm(n) == key for n in cur["name_fr"]):
            continue
        inside = cur[cur.geometry.intersects(r.geometry)]
        inside = inside[inside.geometry.map(lambda g: g.intersection(r.geometry).area / g.area > 0.5)]
        rest = r.geometry.difference(inside.geometry.union_all()) if len(inside) else r.geometry
        rest = rest.buffer(-60).buffer(60)                 # supprime les filets le long des frontières
        parts = [g for g in getattr(rest, "geoms", [rest]) if g.area / 1e6 >= 0.5]
        how = "polygone OSM moins communes voisines"
        if not parts:
            print(f"{WANTED[key]} : rien ne reste après retrait des voisines : recherche directe du contour de la ville…")
            g4326 = geocode_polygon(WANTED[key])
            if g4326 is None:
                print(f"{WANTED[key]} : commune non reconstituée")
                continue
            geom = gpd.GeoSeries([g4326], crs=4326).to_crs(32629).iloc[0]
            geom = geom.difference(cur.geometry.union_all()).buffer(-60).buffer(60)
            ps = [g for g in getattr(geom, "geoms", [geom]) if g.area / 1e6 >= 0.5]
            if not ps:
                print("Assilah : rien de net apr?s retrait des voisines : non reconstitu?e")
                continue
            geom = max(ps, key=lambda g: g.area)
            how = "contour de la ville (OpenStreetMap/Nominatim)"
        else:
            geom = max(parts, key=lambda g: g.area) if len(parts) == 1 else rest
        km2 = geom.area / 1e6
        if km2 < MIN_KM2:
            print(f"{WANTED[key]} : reste seulement {km2:.1f} km² : trop petit, vérifiez à la main")
        new.append({"code": str(r["code"]) + "_res", "name_fr": WANTED[key], "name_ar": r.get("name_ar"),
                    "type": f"Commune (reconstituée : {how})",
                    "province": r["province"], "geometry": geom, "_km2": km2, "_n": len(inside)})
    return gpd.GeoDataFrame(new, geometry="geometry", crs=32629).to_crs(4326) if new else None


def main():
    p = Path(PATHS["boundaries"])
    bak = p.with_suffix(".bak.geojson")
    if not bak.exists():
        sys.exit(f"Sauvegarde introuvable : {bak}")
    cur = gpd.read_file(p)
    add = rebuild(cur, gpd.read_file(bak))
    if add is None or add.empty:
        sys.exit("Rien à ajouter (communes déjà présentes ou non reconstituables).")
    for _, r in add.iterrows():
        print(f"{r['name_fr']:12s} {r['province']:32s} {r['_km2']:6.1f} km² (voisines retirées : {r['_n']})")
    out = pd.concat([cur, add.drop(columns=["_km2", "_n"])], ignore_index=True)
    out = out[[c for c in cur.columns if c in out.columns]]
    gpd.GeoDataFrame(out, geometry="geometry", crs=4326).to_file(p, driver="GeoJSON")
    print(f"\n{len(out)} entités écrites dans {p}")


if __name__ == "__main__":
    main()
