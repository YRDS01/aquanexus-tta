"""Chargement des limites communales (réelles ou schématiques de démonstration)."""
import re
import unicodedata

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.ops import voronoi_diagram

def display_name(name: str) -> str:
    """Nom lisible : les arrondissements de Tanger sont regroupés sous « Tanger · … » (rapprochement HCP fait par code)."""
    n = str(name).strip()
    low = n.lower()
    if low.startswith("arrondissement de "):
        n = n[len("arrondissement de "):].strip()
        n = n.replace("Tanger-Medina", "Médina").replace("Tanger-Médina", "Médina").replace("Bni Makada", "Beni Makada")
        return f"Tanger · {n}"
    return n


def display_province(name: str) -> str:
    """Nom de province lisible en français (affichage uniquement ; les rapprochements HCP utilisent le nom brut du fichier)."""
    n = str(name).replace("Prefecture of ", "Préfecture de ").replace("Prefecture de ", "Préfecture de ")
    n = n.replace(" Province", "").replace("Province d ", "Province d'").replace("Tangier Assilah", "Tanger-Assilah")
    n = n.replace("Tetouan", "Tétouan").replace("Chefchaouen", "Chefchaouen").replace("M diq Fnideq", "M'diq-Fnideq")
    n = n.replace("Fahs Anjra", "Fahs-Anjra").replace("Al Hoceima", "Al Hoceïma")
    return n if n.startswith(("Préfecture", "Province")) else (f"Province d'{n}" if n[:1] in "AEIOUÉ" else f"Province de {n}") if n != "Non renseignée" else n


PROVINCE_COLUMNS = ["province", "province_name", "province_fr", "prefecture"]

# Contour schématique de la région (démonstration uniquement)
REGION_OUTLINE = Polygon([
    (-6.05, 35.82), (-5.90, 35.80), (-5.40, 35.93), (-5.28, 35.82), (-5.05, 35.45),
    (-4.45, 35.22), (-3.90, 35.30), (-3.68, 35.22), (-3.68, 35.00), (-4.20, 34.80),
    (-4.80, 34.62), (-5.40, 34.58), (-5.95, 34.68), (-6.28, 34.95), (-6.28, 35.35),
    (-6.10, 35.62),
])

# (code, nom, province, lat, lon, population approx., part agricole 0-100, éloignement 0-100)
# Valeurs APPROXIMATIVES, utilisées uniquement pour le jeu de démonstration.
DEMO_SEEDS = [
    ("D01", "Tanger", "Tanger-Assilah", 35.7595, -5.8340, 1065000, 5, 10),
    ("D02", "Assilah", "Tanger-Assilah", 35.4650, -6.0340, 31000, 25, 20),
    ("D03", "Fahs-Anjra", "Fahs-Anjra", 35.7600, -5.5700, 80000, 45, 30),
    ("D04", "Ksar Sghir", "Fahs-Anjra", 35.8400, -5.5600, 25000, 40, 30),
    ("D05", "M'diq", "M'diq-Fnideq", 35.6850, -5.3250, 60000, 8, 15),
    ("D06", "Fnideq", "M'diq-Fnideq", 35.8490, -5.3570, 80000, 5, 15),
    ("D07", "Tétouan", "Tétouan", 35.5785, -5.3684, 380000, 10, 15),
    ("D08", "Martil", "Tétouan", 35.6150, -5.2750, 70000, 15, 20),
    ("D09", "Oued Laou", "Tétouan", 35.4500, -5.0900, 18000, 50, 50),
    ("D10", "Larache", "Larache", 35.1932, -6.1557, 125000, 30, 25),
    ("D11", "Ksar El Kebir", "Larache", 35.0017, -5.9000, 120000, 45, 30),
    ("D12", "Chefchaouen", "Chefchaouen", 35.1688, -5.2636, 42000, 40, 45),
    ("D13", "Bab Taza", "Chefchaouen", 35.0700, -5.1500, 15000, 65, 70),
    ("D14", "Bab Berred", "Chefchaouen", 34.9200, -4.9700, 12000, 70, 80),
    ("D15", "Ouezzane", "Ouezzane", 34.7960, -5.5870, 60000, 55, 40),
    ("D16", "Al Hoceïma", "Al Hoceïma", 35.2517, -3.9372, 56000, 15, 30),
    ("D17", "Imzouren", "Al Hoceïma", 35.1450, -3.8500, 35000, 40, 35),
    ("D18", "Bni Bouayach", "Al Hoceïma", 35.1800, -3.9900, 33000, 45, 40),
    ("D19", "Targuist", "Al Hoceïma", 34.9500, -4.3200, 22000, 60, 65),
    ("D20", "Ketama", "Al Hoceïma", 34.9300, -4.5600, 20000, 75, 85),
]


def norm_name(s) -> str:
    """Normalise un nom (sans accents, minuscules, alphanumérique) pour rapprocher des référentiels."""
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _add_centroids(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    c = gdf.to_crs(3857).geometry.centroid.to_crs(4326)
    gdf["lat"] = c.y.values
    gdf["lon"] = c.x.values
    return gdf


def load_real(path) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path)
    if gdf.empty:
        raise ValueError("Le fichier territorial ne contient aucune entité.")
    for col in ("code", "name_fr", "geometry"):
        if col not in gdf.columns:
            raise ValueError(f"Colonne obligatoire absente du fichier des limites : {col}")
    gdf["code"] = gdf["code"].astype(str)
    gdf["name_fr"] = gdf["name_fr"].fillna("Commune non renseignée").astype(str).map(display_name)
    if "type" not in gdf.columns:
        gdf["type"] = "Non renseigné"
    prov = next((c for c in PROVINCE_COLUMNS if c in gdf.columns), None)
    gdf["province"] = gdf[prov].fillna("Non renseignée").astype(str).map(display_province) if prov else "Non renseignée"
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf["geometry"] = gdf.geometry.make_valid()
    gdf = gdf[~gdf.geometry.is_empty].drop_duplicates(subset="code").copy()
    gdf = gdf.to_crs(4326)
    gdf = _add_centroids(gdf)
    return gdf[["code", "name_fr", "province", "type", "lat", "lon", "geometry"]].reset_index(drop=True)


def demo_communes() -> gpd.GeoDataFrame:
    """Cellules de Voronoï autour de 20 localités, découpées dans un contour schématique."""
    pts = [Point(s[4], s[3]) for s in DEMO_SEEDS]
    cells = voronoi_diagram(MultiPoint(pts), envelope=REGION_OUTLINE.buffer(1.0))
    geoms = []
    for p in pts:
        cell = next(c for c in cells.geoms if c.contains(p))
        geoms.append(cell.intersection(REGION_OUTLINE))
    gdf = gpd.GeoDataFrame(
        {
            "code": [s[0] for s in DEMO_SEEDS],
            "name_fr": [s[1] for s in DEMO_SEEDS],
            "province": [s[2] for s in DEMO_SEEDS],
            "type": "Démo (cellule schématique)",
            "lat": [s[3] for s in DEMO_SEEDS],
            "lon": [s[4] for s in DEMO_SEEDS],
        },
        geometry=geoms,
        crs=4326,
    )
    return gdf


def demo_seed_table() -> pd.DataFrame:
    return pd.DataFrame(
        DEMO_SEEDS,
        columns=["code", "name_fr", "province", "lat", "lon", "pop", "agri", "acc"],
    )
