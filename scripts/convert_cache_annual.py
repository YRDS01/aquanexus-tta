import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import re

import pandas as pd
from clarity.config import PATHS


# =====================================================
# CONFIGURATION
# =====================================================

CACHE = Path(PATHS["cache"])

PATTERN = re.compile(
    r"^cell_(-?\d+(?:\.\d+)?)_(-?\d+(?:\.\d+)?)_(\d{4})_(\d{4})\.csv$"
)

created = 0
verified = 0


# =====================================================
# LECTURE ET REGROUPEMENT DES SOURCES
# =====================================================

groups = {}

for file in sorted(CACHE.glob("cell_*.csv")):
    match = PATTERN.match(file.name)

    if not match:
        raise RuntimeError(f"Nom inattendu : {file.name}")

    lat, lon, start, end = match.groups()

    df = pd.read_csv(file, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    groups.setdefault((lat, lon), []).append({
        "file": file,
        "start": int(start),
        "end": int(end),
        "data": df
    })


# =====================================================
# CONVERSION ANNUELLE
# =====================================================

for (lat, lon), sources in sorted(groups.items()):

    complete = [
        s for s in sources
        if s["start"] == 2000 and s["end"] == 2025
    ]

    recent = [
        s for s in sources
        if s["start"] == 2024 and s["end"] == 2025
    ]

    # La source complète est prioritaire.
    if complete:
        source = complete[0]

        # Vérifier que l'ancien cache récent correspond
        # bien à la partie 2024-2025 du cache complet.
        if recent:
            a = source["data"]
            a = a[
                (a["date"] >= "2024-01-01")
                & (a["date"] <= "2025-12-01")
            ].reset_index(drop=True)

            b = recent[0]["data"].reset_index(drop=True)

            pd.testing.assert_frame_equal(
                a, b,
                check_dtype=False,
                check_exact=False,
                rtol=1e-8,
                atol=1e-8
            )

    elif recent:
        source = recent[0]

    else:
        raise RuntimeError(f"Source absente pour {lat}, {lon}")

    data = source["data"]

    for year in range(source["start"], source["end"] + 1):

        annual = data[
            data["date"].dt.year == year
        ].copy()

        annual = annual.sort_values("date").reset_index(drop=True)

        expected_dates = pd.date_range(
            f"{year}-01-01",
            f"{year}-12-01",
            freq="MS"
        )

        if not annual["date"].equals(
            pd.Series(expected_dates, name="date")
        ):
            raise RuntimeError(
                f"Année {year} incomplète pour {lat}, {lon}"
            )

        # Même convention de nommage que fetch_all().
        target_lat = str(float(lat))
        target_lon = str(float(lon))

        target = CACHE / (
            f"cell_{target_lat}_{target_lon}_{year}_r0.1.csv"
        )

        # Si le fichier existe déjà, on le vérifie.
        # Il n'est jamais écrasé.
        if target.exists():
            existing = pd.read_csv(target, parse_dates=["date"])
            existing = existing.sort_values("date").reset_index(drop=True)

            pd.testing.assert_frame_equal(
                annual, existing,
                check_dtype=False,
                check_exact=False,
                rtol=1e-8,
                atol=1e-8
            )

            verified += 1
            continue

        # Écriture temporaire, puis renommage.
        temporary = target.with_suffix(".csv.tmp")

        if temporary.exists():
            temporary.unlink()

        annual.to_csv(temporary, index=False)
        temporary.rename(target)

        created += 1

    print(f"Cellule {lat}, {lon} : conversion vérifiée")


# =====================================================
# BILAN
# =====================================================

print("\n========== CONVERSION TERMINÉE ==========")
print("Cellules traitées :", len(groups))
print("Fichiers annuels créés :", created)
print("Fichiers annuels déjà vérifiés :", verified)
print("Total annuel disponible :", created + verified)
print("Répertoire :", CACHE.resolve())

