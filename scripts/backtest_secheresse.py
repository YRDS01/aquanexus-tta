"""Validation rétrospective : les indices de CLARITY détectent-ils les années sèches et humides de la région ?

Pour chaque année hydrologique (septembre-août), à l'échelle régionale (moyenne des communes) :
  - anomalie de pluie ERA5-Land et CHIRPS (indépendante), en % de la moyenne de la période ;
  - indice de stress CLARITY SANS le NDVI (ERA5 seul : SPEI-3 et humidité du sol) ;
  - anomalie de NDVI MODIS (indépendante de ce stress).
Contrôles : corrélations de rang (Spearman) entre le stress et les deux sources indépendantes.
Écrit data/processed/backtest_secheresse.csv et affiche un tableau à relire.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from clarity import pipeline as P
from clarity.config import PATHS


def main():
    out = P.get_outputs()
    d = out["panel"].copy()
    d["hy"] = np.where(d["date"].dt.month >= 9, d["date"].dt.year + 1, d["date"].dt.year)   # année hydrologique sept-août
    full = d.groupby("hy")["date"].nunique()
    full = full[full == 12].index
    d = d[d["hy"].isin(full)]
    d["stress_era5"] = norm.cdf(-d[["spei3", "sm_z"]].mean(axis=1).clip(-4, 4))
    rain = d.groupby(["code", "hy"])["precip"].sum().groupby("hy").mean()
    res = pd.DataFrame({"pluie_ERA5_mm": rain, "stress_sans_NDVI": d.groupby("hy")["stress_era5"].mean()})
    res["pluie_ERA5_anom_%"] = 100 * (rain / rain.mean() - 1)
    if PATHS["chirps"].exists():
        ch = pd.read_csv(PATHS["chirps"], dtype={"code": str}, parse_dates=["date"])
        ch["hy"] = np.where(ch["date"].dt.month >= 9, ch["date"].dt.year + 1, ch["date"].dt.year)
        n = ch.groupby("hy")["date"].nunique()
        ch = ch[ch["hy"].isin(n[n == 12].index)]
        c = ch.groupby(["code", "hy"])["chirps_mm"].sum().groupby("hy").mean()
        res["pluie_CHIRPS_anom_%"] = 100 * (c / c.mean() - 1)
    if "ndvi" in d.columns and d["ndvi"].notna().any():
        nd = d.groupby(["code", "hy"])["ndvi"].mean().groupby("hy").mean()
        res["NDVI_anom_%"] = 100 * (nd / nd.mean() - 1)
    res = res.dropna(how="all").round(2)
    res["rang_stress (1 = plus sec)"] = res["stress_sans_NDVI"].rank(ascending=False).astype(int)
    print("\n=== Années hydrologiques (sept-août), moyenne régionale ===")
    print(res.to_string())
    print("\n=== Corrélations de rang (Spearman) avec le stress CLARITY sans NDVI ===")
    for col in ("pluie_CHIRPS_anom_%", "NDVI_anom_%", "pluie_ERA5_anom_%"):
        if col in res.columns and res[col].notna().sum() > 5:
            r, p = spearmanr(res["stress_sans_NDVI"], res[col], nan_policy="omit")
            print(f"  {col:22s} rho = {r:+.2f}  (p = {p:.3f}, n = {res[col].notna().sum()})   attendu : négatif")
    # niveau commune : le stress suit-il le NDVI mois par mois (anomalies) ?
    if "ndvi_z" in d.columns:
        rr = d.groupby("code").apply(lambda g: g["stress_era5"].corr(g["ndvi_z"], method="spearman"), include_groups=False)
        print(f"\nCorrélation mensuelle stress/NDVI par commune : médiane {rr.median():+.2f} (min {rr.min():+.2f}, max {rr.max():+.2f})")
    out_path = PATHS["outputs"].parent / "backtest_secheresse.csv" if "outputs" in PATHS else Path("backtest_secheresse.csv")
    res.to_csv(out_path)
    print(f"\nTableau écrit : {out_path}")


if __name__ == "__main__":
    main()
