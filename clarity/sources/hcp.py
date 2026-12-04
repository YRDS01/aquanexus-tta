"""Données officielles du HCP : gabarit, chargement, validation et rapprochement des codes communes."""
from pathlib import Path

import numpy as np
import pandas as pd

from clarity.communes import norm_name

HCP_COLUMNS = {
    "code": "Clé de jointure : identique à la colonne `code` du fichier des limites communales",
    "name_fr": "(facultatif) nom de la commune, pour rapprocher si les codes diffèrent",
    "population": "Population (habitants) : OBLIGATOIRE",
    "menages": "Nombre de ménages",
    "irrigated_ha": "Surface irriguée (hectares)",
    "agri_share": "Part de la population ou des ménages agricoles (0 à 1)",
    "piped_water_share": "Part des ménages raccordés à l'eau courante (0 à 1)",
    "poverty_rate": "Taux de pauvreté (0 à 1)",
}
SHARE_COLS = ["agri_share", "piped_water_share", "poverty_rate"]
NUM_COLS = ["population", "menages", "irrigated_ha"] + SHARE_COLS


def write_template(communes: pd.DataFrame, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = communes[["code", "name_fr"]].copy()
    for c in NUM_COLS:
        t[c] = np.nan
    t.to_csv(path, index=False)
    return path


def load_hcp(path):
    """Retourne le tableau HCP validé, ou None si le fichier est absent."""
    path = Path(path)
    if not path.exists():
        return None
    df = pd.read_csv(path, dtype={"code": str})
    if "code" not in df.columns or "population" not in df.columns:
        raise ValueError("Le fichier HCP doit contenir au minimum les colonnes `code` et `population`.")
    df["code"] = df["code"].astype(str).str.strip()
    for c in NUM_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in SHARE_COLS:
        if c in df.columns and df[c].dropna().max() > 1.0:  # exprimé en %
            df[c] = df[c] / 100.0
        if c in df.columns:
            df[c] = df[c].clip(0, 1)
    if df["population"].notna().sum() == 0:
        return None  # gabarit non rempli
    return df


def reconcile(communes: pd.DataFrame, hcp: pd.DataFrame):
    """Rapproche le tableau HCP des communes : par code, puis par nom normalisé en secours."""
    codes = set(communes["code"])
    hcp = hcp.copy()
    matched = hcp["code"].isin(codes)
    by_name = 0
    if (~matched).any() and "name_fr" in hcp.columns:
        lookup = {norm_name(n): c for n, c in zip(communes["name_fr"], communes["code"])}
        for i in hcp.index[~matched]:
            new = lookup.get(norm_name(hcp.at[i, "name_fr"]))
            if new is not None and new not in set(hcp.loc[matched, "code"]):
                hcp.at[i, "code"] = new
                matched.at[i] = True
                by_name += 1
    hcp = hcp[hcp["code"].isin(codes)].drop_duplicates("code")
    report = {
        "communes": len(codes),
        "hcp_rows": int(len(matched)),
        "matched": int(len(hcp)),
        "matched_by_name": by_name,
        "communes_without_hcp": sorted(codes - set(hcp["code"]))[:50],
    }
    return hcp, report
