"""Exporte la base CLARITY en fichiers CSV + dictionnaire des données, pour le livrable « jeu de données ».

Usage : uv run python scripts/export_dataset.py [--out livrable/jeu_de_donnees] [--zip]
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sqlalchemy import inspect

from clarity import db as DB

DESCRIPTIONS = {
    "climate": "Climat mensuel par commune (ERA5-Land via Google Earth Engine) : température, pluie, rayonnement, vent, humidité du sol, ET0.",
    "ndvi": "Indice de végétation mensuel par commune (MODIS MOD13Q1, NASA).",
    "chirps": "Pluie mensuelle indépendante par commune (CHIRPS, UCSB-CHC).",
    "fires": "Détections de feux actifs par commune et par mois (NASA FIRMS).",
    "landcover": "Occupation du sol par commune (ESA WorldCover 2021).",
    "hcp": "Population légale et ménages par commune (HCP, RGPH 2024).",
    "hcp_detail": "Urbain/rural, activité, chômage, analphabétisme, statut professionnel par commune (HCP, RGPH 2024).",
    "osm": "Barrages, retenues, rivières et routes principales agrégés par commune (OpenStreetMap).",
    "catalog": "Catalogue des sources : fournisseur, résolution, période, licence, fréquence de mise à jour.",
    "update_log": "Journal des mises à jour automatiques de la plateforme.",
    "commune_indicators": "RÉSULTAT : indicateurs, priorité, classe et critères par commune.",
    "forecast": "RÉSULTAT : prévision à 1, 2 et 3 mois (médiane et intervalle à 80 %) par commune.",
    "model_metrics": "RÉSULTAT : évaluation du modèle de prévision (erreurs, gains, couverture de l'intervalle).",
    "actions": "RÉSULTAT : actions candidates par commune (coût, eau économisée, énergie, CO2, rendement).",
    "priority_rank": "RÉSULTAT : stabilité du classement des communes sous 2000 pondérations aléatoires.",
    "indicators_monthly": "RÉSULTAT : indicateurs mensuels par commune (SPI, SPEI, humidité du sol standardisée, stress).",
    "communes_geom": "Liste des communes et contours en WKT (texte).",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="livrable/jeu_de_donnees")
    ap.add_argument("--zip", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    eng = DB.get_engine()
    tables = sorted(inspect(eng).get_table_names())
    if not tables:
        sys.exit("Base vide : lancez d'abord scripts/update_all.py.")
    lines = ["# Jeu de données CLARITY : Tanger-Tétouan-Al Hoceïma", "",
             f"Export de la base ({DB.backend_name()}) le {pd.Timestamp.now():%d/%m/%Y %H:%M}. "
             "Fichiers CSV en UTF-8, séparateur virgule, point décimal. Clé de jointure : `code` (commune).", "",
             "Les licences des sources figurent dans `catalog.csv` (Copernicus, NASA, UCSB, ESA : libres avec citation ; "
             "HCP : publication officielle, citer la source ; OpenStreetMap : ODbL).", "",
             "| Fichier | Lignes | Colonnes | Contenu |", "|---|---|---|---|"]
    for t in tables:
        df = pd.read_sql_table(t, eng)
        df.to_csv(out / f"{t}.csv", index=False, encoding="utf-8")
        lines.append(f"| {t}.csv | {len(df)} | {len(df.columns)} | {DESCRIPTIONS.get(t, '')} |")
        print(f"{t:22s} {len(df):8d} lignes")
    lines += ["", "## Colonnes par fichier", ""]
    for t in tables:
        cols = pd.read_csv(out / f"{t}.csv", nrows=0).columns
        lines.append(f"- **{t}** : " + ", ".join(f"`{c}`" for c in cols))
    (out / "LISEZMOI.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if a.zip:
        z = shutil.make_archive(str(out), "zip", out)
        print("Archive :", z)
    print(f"\nExport terminé : {out.resolve()}")


if __name__ == "__main__":
    main()
