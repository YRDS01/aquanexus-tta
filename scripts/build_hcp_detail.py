"""Indicateurs HCP détaillés par commune (RGPH 2024) : urbain/rural, activité, chômage, analphabétisme, statut professionnel.

Usage :  uv run python scripts/build_hcp_detail.py [chemin_du_fichier.xlsx]
Source : « Indicateurs démographiques et socioéconomiques de la région TTA selon le RGPH 2024 » (HCP, Excel).
Produit data/hcp/hcp_detail.csv (clé `code` = code des communes de l'application, via data/hcp/hcp_communes.csv)
et data/hcp/hcp_detail_colonnes.txt (liste complète des colonnes lues, pour contrôle).
"""
import glob
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from clarity.config import PATHS

HCP_DIR = Path(PATHS["hcp"]).parent


def _norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", s.replace("’", "'")).strip()


def read_block(xlsx, sheet):
    """Premier bloc de colonnes (« Sexe : Ensemble ») d'une feuille : table code_hcp, nom, colonnes nommées « libellé | sous-libellé »."""
    d = pd.read_excel(xlsx, sheet_name=sheet, header=None)
    stop = next((j for j in range(d.shape[1]) if "masculin" in _norm(d.iat[0, j]) and j > 2), d.shape[1])
    lab = d.iloc[1, :stop].ffill()
    sub = d.iloc[2, :stop]
    names = []
    for j in range(stop):
        if j == 0:
            names.append("code_hcp")
        elif j == 1:
            names.append("name_hcp")
        else:
            s = "" if pd.isna(sub.iloc[j]) else f" | {str(sub.iloc[j]).strip()}"
            names.append(f"{str(lab.iloc[j]).strip()}{s}")
    seen = {}
    for j, n in enumerate(names):                       # noms uniques : le fichier HCP répète certains libellés
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[j] = f"{n} ({seen[n]})"
    t = d.iloc[3:, :stop].copy()
    t.columns = names
    t["code_hcp"] = t["code_hcp"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    t = t[t["code_hcp"].str.fullmatch(r"\d{8}")]                      # communes et arrondissements (8 chiffres)
    num = [c for c in t.columns if c not in ("code_hcp", "name_hcp")]
    t[num] = t[num].apply(pd.to_numeric, errors="coerce")
    return t.reset_index(drop=True)


def pick(cols, *patterns, sub=None):
    """Première colonne dont le libellé correspond à tous les motifs (insensible aux accents/casse)."""
    for c in cols:
        n = _norm(c)
        if all(re.search(p, n) for p in patterns) and (sub is None or _norm(c).endswith(_norm(sub))):
            return c
    return None


def build(xlsx):
    tot = read_block(xlsx, "Population")
    urb = read_block(xlsx, "Population_Urbaine")
    rur = read_block(xlsx, "Population_Rurale")
    cols = list(tot.columns)
    pl = pick(cols, r"^population legale")
    out = pd.DataFrame({"code_hcp": tot["code_hcp"], "name_hcp": tot["name_hcp"], "pop_legale": tot[pl]})
    for key, df in (("pop_urbaine", urb), ("pop_rurale", rur)):
        c = pick(list(df.columns), r"^population legale")
        out = out.merge(df[["code_hcp", c]].rename(columns={c: key}), on="code_hcp", how="left")
    out[["pop_urbaine", "pop_rurale"]] = out[["pop_urbaine", "pop_rurale"]].fillna(0)
    out["rural_share"] = (out["pop_rurale"] / out["pop_legale"]).clip(0, 1)
    out["taux_urbanisation"] = 1 - out["rural_share"]
    wanted = {
        "taux_activite_15p": (r"taux d'activite",),
        "taux_chomage": (r"taux de chomage",),
        "analphabetisme_15p": (r"analphabetisme", r"15"),
        "analphabetisme_10p": (r"analphabetisme", r"10"),
        "pop_active_occupee": (r"active occup",),
        "aucun_niveau_pct": (r"niveau d'etudes", r"aucun niveau"),
        "independant_pct": (r"statut professionnel", r"independant$"),
        "aide_familial_pct": (r"statut professionnel", r"aide familial$"),
        "employeur_pct": (r"statut professionnel", r"employeur$"),
    }
    found = {}
    for key, pats in wanted.items():
        c = pick(cols, *pats)
        found[key] = c
        out[key] = tot[c].to_numpy() if c else np.nan
    return out, found, cols


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    xlsx = arg or (glob.glob(str(Path.home() / "Downloads" / "*indicateurs*tta*.xlsx")) or [None])[0]
    if not xlsx:
        sys.exit("Fichier Excel introuvable : indiquez son chemin en argument.")
    out, found, cols = build(xlsx)
    print(f"Fichier : {xlsx}\n{len(out)} communes/arrondissements HCP ; population totale {out['pop_legale'].sum():,.0f}")
    print("\nColonnes retenues (à contrôler) :")
    for k, v in found.items():
        print(f"  {k:20s} <- {v}")
    ref = pd.read_csv(HCP_DIR / "hcp_communes.csv", dtype=str)[["code", "code_hcp"]].dropna()
    res = ref.merge(out, on="code_hcp", how="left")
    miss = res["pop_legale"].isna().sum()
    res.drop(columns=["code_hcp", "name_hcp"]).to_csv(HCP_DIR / "hcp_detail.csv", index=False)
    (HCP_DIR / "hcp_detail_colonnes.txt").write_text("\n".join(cols), encoding="utf-8")
    print(f"\nÉcrit : {HCP_DIR / 'hcp_detail.csv'}  ({len(res)} communes de l'application, {miss} sans correspondance)")
    show = ["rural_share", "taux_activite_15p", "taux_chomage", "analphabetisme_15p", "aide_familial_pct", "independant_pct"]
    print(res[show].astype(float).describe().loc[["min", "mean", "max"]].round(2).to_string())
    tg = out[out["name_hcp"].astype(str).str.contains("Commune de Tanger", case=False)]
    if len(tg):
        print("\nContrôle, Commune de Tanger :", tg[["pop_legale", "pop_urbaine", "taux_activite_15p", "taux_chomage"]].iloc[0].to_dict())


if __name__ == "__main__":
    main()
