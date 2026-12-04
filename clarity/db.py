"""Entrepôt SQLite de la plateforme : données d'entrée, résultats et catalogue des sources.

Les fichiers CSV (data/external, data/processed, data/hcp) restent la zone d'arrivée des téléchargements ;
`sync_inputs` et `sync_outputs` les copient dans data/clarity.db, qui devient le point unique de consultation
(autres outils, SIG, tableaux de bord). `catalog` répond à la question « d'où vient chaque donnée, de quand date-t-elle ? ».
"""
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

from clarity.config import PATHS

DB_PATH = Path(PATHS["hcp"]).parents[1] / "clarity.db"
# Moteur interchangeable : SQLite par défaut (aucune installation), ou MariaDB/MySQL (WAMP), PostgreSQL... via la variable
# d'environnement CLARITY_DB_URL, par exemple :
#   mysql+pymysql://root:@127.0.0.1:3306/clarity        (WAMP)
#   postgresql+psycopg2://user:mdp@serveur:5432/clarity
DB_URL = os.environ.get("CLARITY_DB_URL")

# métadonnées fixes des sources (licences : à vérifier avant diffusion publique)
SOURCES = {
    "climate": dict(label="Climat mensuel (température, pluie, rayonnement, vent, humidité du sol)",
                    provider="ECMWF / Copernicus : ERA5-Land, via Google Earth Engine", resolution="≈ 9 km, mensuel",
                    licence="Licence Copernicus (libre, citer la source)", refresh="mensuelle (≈ 5 jours de retard)"),
    "ndvi": dict(label="Végétation (NDVI)", provider="NASA : MODIS MOD13Q1, via Google Earth Engine",
                 resolution="250 m, composites 16 jours -> mensuel", licence="Données ouvertes NASA",
                 refresh="mensuelle (≈ 2 à 4 semaines de retard)"),
    "chirps": dict(label="Pluie (contrôle indépendant d'ERA5-Land)", provider="UCSB Climate Hazards Center : CHIRPS, via Google Earth Engine",
                   resolution="≈ 5 km, quotidien -> mensuel", licence="Libre d'usage, citer Funk et al. (2015)",
                   refresh="mensuelle"),
    "fires": dict(label="Feux actifs", provider="NASA FIRMS (MODIS), via Google Earth Engine", resolution="1 km, quotidien -> mensuel",
                  licence="Données ouvertes NASA", refresh="mensuelle (quasi temps réel disponible)"),
    "landcover": dict(label="Occupation du sol", provider="ESA WorldCover 2021, via Google Earth Engine", resolution="10 m, annuel (2021)",
                      licence="CC BY 4.0", refresh="annuelle ou moins (nouvelle édition à intégrer)"),
    "hcp": dict(label="Population légale, ménages, superficie par commune", provider="HCP : RGPH 2024 (population légale)",
                resolution="commune", licence="Publication officielle HCP (citer la source)", refresh="recensement (tous les 10 ans) ou publications HCP"),
    "hcp_detail": dict(label="Urbain/rural, activité, chômage, analphabétisme, statut professionnel par commune",
                       provider="HCP : indicateurs démographiques et socioéconomiques de la région TTA, RGPH 2024",
                       resolution="commune", licence="Publication officielle HCP (citer la source)",
                       refresh="recensement ou publications HCP (scripts/build_hcp_detail.py)"),
    "osm": dict(label="Barrages, retenues, rivières, routes principales (par commune)", provider="OpenStreetMap, via Overpass",
                resolution="objets vectoriels agrégés par commune", licence="ODbL (© contributeurs OpenStreetMap)",
                refresh="à relancer chaque année (scripts/fetch_osm_features.py)"),
    "boundaries": dict(label="Limites des communes", provider="OpenStreetMap (OSM), rattachées aux provinces (HDX)",
                       resolution="commune", licence="ODbL (© contributeurs OpenStreetMap)", refresh="à reprendre si le découpage change"),
}
INPUT_FILES = {"climate": "climate", "ndvi": "ndvi", "chirps": "chirps", "fires": "fires", "landcover": "landcover", "hcp": "hcp"}


_ENGINES = {}


def get_engine(path=None):
    """Moteur SQLAlchemy. `path` (fichier SQLite) sert aux tests ; sinon CLARITY_DB_URL, sinon data/clarity.db."""
    if path is None and DB_URL:
        url = DB_URL
    else:
        p = Path(path or DB_PATH)
        p.parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{p.as_posix()}"
    if url not in _ENGINES:
        _ENGINES[url] = create_engine(url, pool_pre_ping=True)
    return _ENGINES[url]


def backend_name(path=None) -> str:
    return get_engine(path).dialect.name


def _to_sql(df, name, con):
    df.to_sql(name, con, if_exists="replace", index=False, chunksize=2000)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if str(df[c].dtype).startswith("datetime"):
            df[c] = df[c].dt.strftime("%Y-%m-%d")
        elif df[c].dtype == object:
            df[c] = df[c].astype(str).where(df[c].notna(), None)
    return df


def sync_inputs(paths=None, db_path=None) -> pd.DataFrame:
    """Copie chaque fichier d'entrée dans une table SQLite et reconstruit le catalogue (une ligne par source)."""
    paths = paths or PATHS
    rows = []
    with get_engine(db_path).begin() as con:
        for key, meta in SOURCES.items():
            f = Path(paths[key]) if key in paths else None
            row = dict(source=key, **meta, file=str(f) if f else None, rows=None, date_min=None, date_max=None, file_updated=None)
            if f is not None and f.exists() and f.suffix == ".csv":
                df = pd.read_csv(f, dtype={"code": str})
                if "date" in df.columns:
                    df["date"] = pd.to_datetime(df["date"])
                    row["date_min"], row["date_max"] = f"{df['date'].min():%Y-%m}", f"{df['date'].max():%Y-%m}"
                _to_sql(_clean(df), key, con)
                row["rows"] = len(df)
                row["file_updated"] = datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            elif f is not None and f.exists():
                row["file_updated"] = datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            rows.append(row)
        cat = pd.DataFrame(rows)
        cat["synced_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        _to_sql(cat, "catalog", con)
    return cat


def sync_outputs(out: dict, db_path=None):
    """Enregistre les résultats du calcul : indicateurs par commune, prévisions, évaluation, actions, rangs."""
    with get_engine(db_path).begin() as con:
        for name, key in (("commune_indicators", "table"), ("forecast", "forecast"), ("model_metrics", "metrics"),
                          ("actions", "actions"), ("priority_rank", "rank"), ("indicators_monthly", "panel")):
            df = out.get(key)
            if isinstance(df, pd.DataFrame) and len(df):
                df = df.drop(columns=[c for c in df.columns if c == "geometry"], errors="ignore")
                _to_sql(_clean(df), name, con)


def sync_geometries(communes, db_path=None):
    """Contours des communes en WKT (texte) : convertibles en géométrie PostGIS (ST_GeomFromText) sur un serveur PostgreSQL."""
    df = pd.DataFrame(communes.drop(columns="geometry"))
    df["geometry_wkt"] = communes.geometry.to_wkt()
    with get_engine(db_path).begin() as con:
        _to_sql(_clean(df), "communes_geom", con)


def log_update(status: str, last_date=None, seconds=None, details="", db_path=None):
    with get_engine(db_path).begin() as con:
        con.execute(text("CREATE TABLE IF NOT EXISTS update_log (run_at VARCHAR(20), status VARCHAR(80), "
                         "last_data_month VARCHAR(10), seconds DOUBLE PRECISION, details TEXT)"))
        con.execute(text("INSERT INTO update_log VALUES (:a,:b,:c,:d,:e)"),
                    dict(a=datetime.now().strftime("%Y-%m-%d %H:%M"), b=status[:80],
                         c=None if last_date is None else f"{pd.Timestamp(last_date):%Y-%m}", d=seconds, e=details))


def read_table(name: str, db_path=None):
    if db_path is None and not DB_URL and not DB_PATH.exists():
        return None
    try:
        with get_engine(db_path).connect() as con:
            return pd.read_sql(text(f"SELECT * FROM {name}"), con)
    except Exception:
        return None
