"""Calcule tous les résultats (indicateurs, prévisions, priorités, actions) et les met en cache.

Usage :  python scripts/build_all.py            (mode détecté automatiquement)
         CLARITY_MODE=demo python scripts/build_all.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clarity import pipeline as P
from clarity.config import detect_mode


def main():
    print("Mode :", detect_mode())
    try:
        out = P.get_outputs(force=True, progress=lambda m, f: print(f"{f:4.0%}  {m}"))
    except P.MissingData as e:
        sys.exit(f"\nDonnées manquantes :\n{e}")
    m = out["metrics"]
    print(f"\n{len(out['communes'])} communes, données jusqu'à {out['meta']['last_date']:%m/%Y}, "
          f"calcul en {out['meta']['seconds']:.1f} s")
    if len(m):
        print("\nÉvaluation du modèle (période de test) :")
        print(m[["horizon", "mae_modele", "mae_persistance", "mae_climatologie",
                 "gain_vs_persistance", "gain_vs_climatologie", "couverture_80", "poids_modele"]].round(3).to_string(index=False))
    for n in out["notes"]:
        print("NOTE :", n)


if __name__ == "__main__":
    main()
