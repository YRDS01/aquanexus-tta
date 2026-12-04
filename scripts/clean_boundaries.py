"""Nettoie data/boundaries/tta_communes_osm.geojson : retire pachalik/caïdat/cercle (circonscriptions, pas des communes)
et les doublons (même nom dans la même province, ou même géométrie). Sauvegarde l'original en .bak.geojson."""
import re
import shutil
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd

from clarity.config import PATHS

NOT_COMMUNE = re.compile(r"^(pachalik|caidat|cercle|annexe|district|province|prefecture)\b")


def _n(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]", " ", s).strip()


def drop_containers(g: gpd.GeoDataFrame, thr: float = 0.9, min_inside: int = 2):
    """Retire les entités qui CONTIENNENT d'autres entités (région, cercle…) : une commune n'en contient pas."""
    m = g.to_crs(32629).reset_index(drop=True)
    area = m.geometry.area
    sidx = m.sindex
    bad = []
    for i, geom in enumerate(m.geometry):
        inside = 0
        for j in sidx.query(geom, predicate="intersects"):
            if j != i and area[j] < area[i] and geom.intersection(m.geometry[j]).area / area[j] > thr:
                inside += 1
        if inside >= min_inside:
            bad.append(i)
    return g.reset_index(drop=True).drop(index=bad), g.reset_index(drop=True).loc[bad, "name_fr"].tolist()


def clean(g: gpd.GeoDataFrame):
    n0 = len(g)
    key = g["name_fr"].map(_n)
    g = g[~key.str.match(NOT_COMMUNE) & ~key.str.contains("tanger tetouan al hoceima")].copy()
    n1 = len(g)
    g["_k"] = g["name_fr"].map(_n) + "|" + g["province"].astype(str)
    g["_a"] = g.to_crs(32629).area
    g = g.sort_values("_a", ascending=False).drop_duplicates("_k")           # même nom + province
    g["_w"] = g.geometry.map(lambda x: x.normalize().wkb_hex)
    g = g.drop_duplicates("_w")                                               # même géométrie
    g = g.drop(columns=["_k", "_a", "_w"])
    n2 = len(g)
    g, conteneurs = drop_containers(g)
    g = g.sort_values("name_fr").reset_index(drop=True)
    g["est_arrondissement"] = g["name_fr"].map(_n).str.startswith("arrondissement")
    return g, {"avant": n0, "circonscriptions_retirees": n0 - n1, "doublons_retires": n1 - n2, "conteneurs_retires": conteneurs, "apres": len(g),
               "dont_arrondissements": int(g["est_arrondissement"].sum())}


def main():
    p = Path(PATHS["boundaries"])
    shutil.copy(p, p.with_suffix(".bak.geojson"))
    g, rep = clean(gpd.read_file(p))
    g.to_file(p, driver="GeoJSON")
    print(rep)
    print(g["province"].value_counts().to_string())


if __name__ == "__main__":
    main()
