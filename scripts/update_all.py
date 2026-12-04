"""Mise à jour complète de la plateforme : téléchargements incrémentaux -> calculs -> base de données.

Usage :  uv run python scripts/update_all.py --project clarity-tta
         uv run python scripts/update_all.py --project clarity-tta --skip-download   (recalcul seul)

Chaque export ne télécharge que les mois nouveaux (cache par année). À planifier chaque mois (voir README).
Les données HCP et OpenStreetMap ne sont pas mises à jour ici : elles changent rarement (publication HCP, nouveau découpage).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from clarity import db  # noqa: E402

EXPORTS = ["gee_export_climate.py", "gee_export_ndvi_modis.py", "gee_export_fires_rain.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="clarity-tta")
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    errors = []
    if not args.skip_download:
        for s in EXPORTS:
            print(f"\n=== {s} ===", flush=True)
            r = subprocess.run([sys.executable, str(ROOT / "scripts" / s), "--project", args.project], cwd=ROOT)
            if r.returncode != 0:
                errors.append(s)
    if errors:   # on ne recalcule pas sur des données incomplètes : l'ancienne version reste en service
        db.log_update("ECHEC téléchargement", details=", ".join(errors), seconds=time.time() - t0)
        sys.exit(f"\nÉchec du téléchargement ({', '.join(errors)}). Données et résultats précédents conservés.")

    print("\n=== Calculs ===", flush=True)
    from clarity import pipeline as P
    out = P.get_outputs(force=True)
    print("\n=== Base de données ===", flush=True)
    cat = db.sync_inputs()
    db.sync_outputs(out)
    db.sync_geometries(out["communes"])
    last = out["meta"]["last_date"]
    db.log_update("OK", last_date=last, seconds=time.time() - t0)
    print(cat[["source", "rows", "date_min", "date_max", "file_updated"]].to_string(index=False))
    print(f"\nTerminé en {time.time() - t0:.0f} s · données jusqu'à {last:%m/%Y} · base : {db.DB_PATH}")


if __name__ == "__main__":
    main()
