"""Télécharge les limites des COMMUNES (OpenStreetMap, admin_level=8) et ne garde que celles de la région TTA.

Pourquoi deux sources : le fichier HDX s'arrête aux provinces. OSM fournit les communes ; le fichier HDX
sert ensuite à rattacher chaque commune à sa province et à écarter les communes des régions voisines
(l'emprise rectangulaire déborde sur elles).

Usage :
    python scripts/fetch_boundaries.py --hdx "C:\\chemin\\mar_admin_boundaries.shp.zip"

Résultat : data/boundaries/tta_communes_osm.geojson (colonnes code, name_fr, name_ar, province, type, geometry).
Le code est « OSM<identifiant de la relation> » : ce n'est PAS le code officiel du HCP.
Le rapprochement avec les données HCP se fait ensuite par le nom (voir clarity/sources/hcp.py).
"""
import argparse
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

from clarity.config import PATHS

# Emprise de la région TTA (Nord, Sud, Est, Ouest) donnée par l'équipe
NORTH, SOUTH, EAST, WEST = 36.0, 34.5, -3.8, -6.3
MARGIN = 0.25          # on interroge un peu plus large pour ne pas tronquer les communes de bordure
TTA_REGION_PCODE = "MA010"
COMMUNE_LEVEL = "8"    # admin_level OSM des communes (urbaines et rurales) au Maroc


def fetch_osm(polygon) -> gpd.GeoDataFrame:
    import osmnx as ox
    ox.settings.use_cache = True
    ox.settings.timeout = 300
    return ox.features_from_polygon(polygon, tags={"boundary": "administrative", "admin_level": COMMUNE_LEVEL})


def read_hdx_provinces(path) -> gpd.GeoDataFrame:
    """Lit mar_admin2 (provinces et préfectures) depuis le zip, un dossier ou le .shp."""
    p = Path(path)
    if p.suffix.lower() == ".zip":
        tmp = Path(tempfile.mkdtemp(prefix="hdx_"))
        with zipfile.ZipFile(p) as z:
            z.extractall(tmp)
        found = list(tmp.rglob("mar_admin2.shp"))
    elif p.is_dir():
        found = list(p.rglob("mar_admin2.shp"))
    else:
        found = [p]
    if not found:
        raise FileNotFoundError("mar_admin2.shp introuvable dans le fichier HDX indiqué.")
    g = gpd.read_file(found[0]).to_crs(4326)
    for col in ("adm2_name", "adm1_pcode"):
        if col not in g.columns:
            raise ValueError(f"Colonne {col} absente du fichier HDX.")
    return g[["adm2_name", "adm1_pcode", "geometry"]]


def clean_osm(raw: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    g = raw.copy()
    if isinstance(g.index, pd.MultiIndex):
        g = g.reset_index()
    g = g[g["element"].eq("relation")] if "element" in g.columns else g
    g = g[g.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    g["geometry"] = g.geometry.make_valid()
    g = g[~g.geometry.is_empty].to_crs(4326)

    def col(name):
        return g[name] if name in g.columns else pd.Series([None] * len(g), index=g.index)

    name_fr = col("name:fr").fillna(col("name:en")).fillna(col("name"))
    out = gpd.GeoDataFrame({
        "code": ["OSM" + str(i) for i in g["id"]] if "id" in g.columns else ["OSM" + str(i) for i in range(len(g))],
        "name_fr": name_fr.values,
        "name_ar": col("name:ar").fillna(col("name")).values,
        "type": "Commune (OpenStreetMap, admin_level=8)",
    }, geometry=g.geometry.values, crs=4326)
    return out.drop_duplicates("code").reset_index(drop=True)


def assign_province(communes: gpd.GeoDataFrame, provinces: gpd.GeoDataFrame):
    """Province de chaque commune d'après un point intérieur ; garde uniquement la région TTA."""
    pts = communes.copy()
    pts["geometry"] = communes.geometry.representative_point()
    j = gpd.sjoin(pts, provinces, how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")]
    communes = communes.copy()
    communes["province"] = j["adm2_name"].reindex(communes.index).values
    communes["_region"] = j["adm1_pcode"].reindex(communes.index).values
    n_total = len(communes)
    n_unmatched = int(communes["province"].isna().sum())
    kept = communes[communes["_region"].eq(TTA_REGION_PCODE)].drop(columns="_region").copy()
    return kept.reset_index(drop=True), {"osm_communes": n_total, "sans_province": n_unmatched,
                                        "hors_tta_ecartees": n_total - n_unmatched - len(kept), "gardees": len(kept)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdx", required=True, help="chemin du zip HDX (mar_admin_boundaries.shp.zip)")
    ap.add_argument("--out", default=str(PATHS["boundaries"]))
    args = ap.parse_args()

    provinces = read_hdx_provinces(args.hdx)
    print("Téléchargement des communes OSM (quelques minutes)…")
    raw = fetch_osm(box(WEST - MARGIN, SOUTH - MARGIN, EAST + MARGIN, NORTH + MARGIN))
    communes = clean_osm(raw)
    kept, rep = assign_province(communes, provinces)
    print(rep)
    if kept.empty:
        sys.exit("Aucune commune TTA trouvée : vérifiez le fichier HDX et la connexion.")
    missing = int(kept["name_fr"].isna().sum())
    if missing:
        print(f"ATTENTION : {missing} communes sans nom ; elles seront appelées « Commune non renseignée ».")
        kept["name_fr"] = kept["name_fr"].fillna("Commune non renseignée")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    kept.to_file(out, driver="GeoJSON")
    print(f"\n{len(kept)} communes écrites dans {out}\nPar province :")
    print(kept["province"].value_counts().to_string())


if __name__ == "__main__":
    main()