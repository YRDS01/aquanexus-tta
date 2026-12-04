"""Construit data/hcp/hcp_communes.csv à partir du fichier Excel HCP « Population légale … RGPH 2024 ».

Étapes : (1) extraire les communes de la région TTA (code à 8 chiffres débutant par un code de province TTA) ;
(2) les rattacher à nos communes OpenStreetMap, par province puis par nom (exact, puis proche) ;
(3) calculer la superficie et la densité (km² d'après nos limites).
Usage :  uv run python scripts/build_hcp.py            (cherche le .xlsx dans data/hcp/)
Écrit : data/hcp/hcp_communes.csv (lu par le pipeline) et data/hcp/hcp_rapprochement.csv (à relire).
"""
import argparse
import difflib
import glob
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import pandas as pd

from clarity.config import PATHS

# code province HCP -> nom de la province dans notre fichier de limites (HDX/OSM)
PROVINCES = {"1051": "Al Hoceima Province", "1151": "Chefchaouen Province", "1571": "Tetouan Province",
             "1331": "Larache Province", "1405": "Province d Ouezzane", "1511": "Prefecture of Tangier Assilah",
             "1227": "Fahs Anjra Province", "1573": "Prefecture de M diq Fnideq"}
# différences de nom connues (clé HCP normalisée -> clé OSM normalisée)
MANUAL = {"mghogha": "charfmghogha", "souani": "charfsouani", "medina": "tangermedina", "ainlahsan": "ainlahcen",
          "sahel": "khemissahel", "rissanachamalia": "rissananord", "rissanajanoubia": "rissanasud"}
ALIASES = [("beni", "bni"), ("ayt", "ait"), ("ouled", "oulad"), ("oued", "oued"), ("sidi", "sidi"), ("hoceima", "hoceima")]


def norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"^(commune|arrondissement)\s+(de|d'|du|des)?\s*", "", s.strip())
    s = re.sub(r"[^a-z0-9]", "", s)
    for a, b in ALIASES:
        s = s.replace(a, b)
    return s


def extract(xlsx) -> pd.DataFrame:
    raw = pd.read_excel(xlsx, header=None)
    d = raw.iloc[:, [0, 3, 4, 6]].copy()
    d.columns = ["nom", "population", "menages", "code_hcp"]
    start = d.index[d["nom"].astype(str).str.strip().eq("Ensemble du territoire national")].max()   # dernier bloc : détail complet
    d = d.loc[start:].copy()
    d["code_hcp"] = pd.to_numeric(d["code_hcp"], errors="coerce")
    d = d[d["code_hcp"].between(1e7, 1e8 - 1)]
    d["code_hcp"] = d["code_hcp"].astype("int64").astype(str)
    d = d[d["code_hcp"].str[:4].isin(PROVINCES)]
    nom = d["nom"].astype(str).str.strip()
    d = d[nom.str.match(r"^(Commune|Arrondissement)\b", case=False)].copy()
    d["type"] = d["nom"].astype(str).str.split().str[0].str.lower()
    d["name_hcp"] = d["nom"].astype(str).str.strip()
    d["province"] = d["code_hcp"].str[:4].map(PROVINCES)
    for c in ("population", "menages"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    # Tanger : si les arrondissements sont listés, on retire la ligne « Commune de Tanger » (double compte)
    arr = d[(d["type"] == "arrondissement") & (d["province"] == PROVINCES["1511"])]
    if len(arr):
        d = d[~((d["type"] == "commune") & d["name_hcp"].map(norm).eq("tanger"))]
    return d.drop(columns="nom").reset_index(drop=True)


def match(hcp: pd.DataFrame, osm: gpd.GeoDataFrame):
    hcp = hcp.copy()
    hcp["k"] = hcp["name_hcp"].map(norm).map(lambda k: MANUAL.get(k, k))
    osm = osm.copy()
    osm["k"] = osm["name_fr"].map(norm)
    pairs = []                                 # (index hcp, index osm, score, méthode)
    used_h, used_o = set(), set()

    def run(pool_h, pool_o, thr, how):
        cand = []
        for i in pool_h:
            for j in pool_o:
                s = 1.0 if hcp.at[i, "k"] == osm.at[j, "k"] else difflib.SequenceMatcher(None, hcp.at[i, "k"], osm.at[j, "k"]).ratio()
                if s >= thr:
                    cand.append((s, i, j))
        for s, i, j in sorted(cand, reverse=True):
            if i not in used_h and j not in used_o:
                used_h.add(i), used_o.add(j)
                pairs.append((i, j, round(s, 3), how))

    for prov in PROVINCES.values():           # 1) dans la même province
        hi, oj = hcp.index[hcp["province"] == prov], osm.index[osm["province"] == prov]
        run(hi, oj, 0.999, "exact (province)")
        run([i for i in hi if i not in used_h], [j for j in oj if j not in used_o], 0.78, "proche (province)")
    run([i for i in hcp.index if i not in used_h], [j for j in osm.index if j not in used_o], 0.90, "proche (hors province)")
    return pairs, hcp, osm, used_h, used_o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=None)
    args = ap.parse_args()
    xlsx = args.xlsx or (glob.glob(str(PATHS["hcp"].parent / "*.xls*")) or [None])[0]
    if not xlsx:
        sys.exit(f"Aucun fichier Excel dans {PATHS['hcp'].parent}")
    hcp = extract(xlsx)
    print(f"{len(hcp)} communes/arrondissements HCP dans la région TTA ; population totale {hcp['population'].sum():,.0f}")
    osm = gpd.read_file(PATHS["boundaries"])
    pairs, hcp, osm, used_h, used_o = match(hcp, osm)

    rows = []
    for i, j, s, how in pairs:
        rows.append({"code": osm.at[j, "code"], "name_fr": osm.at[j, "name_fr"], "province": osm.at[j, "province"],
                     "name_hcp": hcp.at[i, "name_hcp"], "code_hcp": hcp.at[i, "code_hcp"], "population": hcp.at[i, "population"],
                     "menages": hcp.at[i, "menages"], "score": s, "methode": how})
    out = pd.DataFrame(rows).sort_values("name_fr")
    area = osm.set_index("code").to_crs(32629).geometry.area / 1e6
    out["superficie_km2"] = out["code"].map(area).round(2)
    out["densite_hab_km2"] = (out["population"] / out["superficie_km2"]).round(1)
    PATHS["hcp"].parent.mkdir(parents=True, exist_ok=True)
    out.drop(columns=["score", "methode"]).to_csv(PATHS["hcp"], index=False)
    out.to_csv(PATHS["hcp"].parent / "hcp_rapprochement.csv", index=False)

    print(f"\nRapprochées : {len(out)} sur {len(osm)} communes OSM et {len(hcp)} lignes HCP")
    print(out["methode"].value_counts().to_string())
    low = out[out["methode"] != "exact (province)"]
    if len(low):
        print("\nÀ vérifier (rapprochement par proximité de nom) :")
        print(low[["name_fr", "name_hcp", "score"]].to_string(index=False))
    nh = hcp.loc[[i for i in hcp.index if i not in used_h], ["name_hcp", "province", "population"]]
    no = osm.loc[[j for j in osm.index if j not in used_o], ["name_fr", "province"]]
    print(f"\nHCP sans commune OSM ({len(nh)}), population perdue : {nh['population'].sum():,.0f}")
    print(nh.to_string(index=False))
    print(f"\nOSM sans ligne HCP ({len(no)}) :")
    print(no.to_string(index=False))
    print(f"\nÉcrit : {PATHS['hcp']}")


if __name__ == "__main__":
    main()
