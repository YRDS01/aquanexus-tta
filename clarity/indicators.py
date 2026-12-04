"""Indicateurs climatiques : SPI, indice de bilan hydrique standardisé, anomalies, stress 0-1.

Tous les indices sont standardisés par mois calendaire et par commune sur une PÉRIODE DE RÉFÉRENCE
(`ref_end`). Pour l'évaluation des prévisions, la référence s'arrête avant la période de test,
afin qu'aucune information du futur ne fuite dans les variables.
"""
import numpy as np
import pandas as pd
from scipy import stats

from scipy.stats import norm


def _emp_z(v: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Score normal empirique de v par rapport à l'échantillon de référence."""
    v = np.asarray(v, float)
    ref = np.sort(np.asarray(ref, float)[~np.isnan(ref)])
    n = len(ref)
    out = np.full(v.shape, np.nan)
    if n < 5:
        return out
    ok = ~np.isnan(v)
    mid = (np.searchsorted(ref, v[ok], "left") + np.searchsorted(ref, v[ok], "right")) / 2
    out[ok] = stats.norm.ppf((mid + 0.5) / (n + 1))
    return out


def _spi_month(v: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """SPI d'un mois calendaire : loi gamma avec masse en zéro, repli empirique si l'échantillon est trop court."""
    ref = ref[~np.isnan(ref)]
    pos = ref[ref > 0]
    if len(ref) < 8 or len(pos) < 6:
        return _emp_z(v, ref)
    q = float(np.mean(ref <= 0))
    a, _, scale = stats.gamma.fit(pos, floc=0)
    v = np.asarray(v, float)
    cdf = np.where(v <= 0, q / 2.0, q + (1 - q) * stats.gamma.cdf(np.where(v > 0, v, 1.0), a, 0, scale))
    out = stats.norm.ppf(np.clip(cdf, 0.001, 0.999))
    out[np.isnan(v)] = np.nan
    return out


def compute_indicators(panel: pd.DataFrame, ref_end=None) -> pd.DataFrame:
    """Ajoute spi1/3/6, spei3, sm_z, tanom, (ndvi_z), dry_z et stress01 à la table mensuelle."""
    df = panel.sort_values(["code", "date"]).reset_index(drop=True).copy()
    df["month"] = df["date"].dt.month
    ref_ok = np.ones(len(df), bool) if ref_end is None else (df["date"] <= pd.Timestamp(ref_end)).to_numpy()

    g = df.groupby("code")
    for n in (1, 3, 6):
        df[f"p{n}"] = g["precip"].transform(lambda s, n=n: s.rolling(n, min_periods=n).sum())
    df["wb"] = df["precip"] - df["et0"]
    df["wb3"] = df.groupby("code")["wb"].transform(lambda s: s.rolling(3, min_periods=3).sum())

    n_rows = len(df)
    months = df["month"].to_numpy()
    cols = {k: np.full(n_rows, np.nan) for k in ("spi1", "spi3", "spi6", "spei3", "sm_z", "tanom")}
    has_ndvi = "ndvi" in df.columns and df["ndvi"].notna().any()
    if has_ndvi:
        cols["ndvi_z"] = np.full(n_rows, np.nan)

    src = {"spi1": df["p1"], "spi3": df["p3"], "spi6": df["p6"], "spei3": df["wb3"],
           "sm_z": df["soil_moist"], "tanom": df["tmean"]}
    if has_ndvi:
        src["ndvi_z"] = df["ndvi"]
    src = {k: v.to_numpy(float) for k, v in src.items()}

    for _, idx in df.groupby("code").indices.items():
        for m in range(1, 13):
            sel = idx[months[idx] == m]
            if len(sel) == 0:
                continue
            rm = ref_ok[sel]
            for k in cols:
                x = src[k][sel]
                r = x[rm]
                if k.startswith("spi"):
                    cols[k][sel] = _spi_month(x, r)
                elif k == "tanom":
                    cols[k][sel] = x - np.nanmean(r) if np.isfinite(r).any() else np.nan
                else:  # spei3, sm_z, ndvi_z : score normal empirique
                    cols[k][sel] = _emp_z(x, r)
    for k, v in cols.items():
        df[k] = v

    z_cols = [c for c in ("spei3", "sm_z", "ndvi_z") if c in df.columns]
    df["dry_z"] = df[z_cols].mean(axis=1).clip(-4, 4)
    df["stress01"] = stress_from_z(df["dry_z"])
    return df


def stress_from_z(z):
    """Anomalie standardisée z (négative = sec) -> indice de stress 0-1 (0,5 = situation normale).

    z étant un score normal, Φ(-z) est la probabilité qu'un mois normal soit plus humide que le mois observé :
    c'est la définition probabiliste des indices de sécheresse standardisés (McKee et al. 1993), sans paramètre ajusté.
    """
    return norm.cdf(-np.clip(z, -4, 4))


def static_features(panel: pd.DataFrame, communes: pd.DataFrame) -> pd.DataFrame:
    """Caractéristiques structurelles par commune : pluie annuelle, ET0 annuelle, aridité, position."""
    clim = panel.groupby(["code", panel["date"].dt.month])[["precip", "et0"]].mean().reset_index()
    ann = clim.groupby("code")[["precip", "et0"]].sum().rename(columns={"precip": "p_annual", "et0": "et0_annual"})
    ann["aridity_ratio"] = ann["p_annual"] / ann["et0_annual"]
    ann["aridity"] = (1 - ann["aridity_ratio"]).clip(0, 1)
    out = ann.reset_index().merge(communes[["code", "lat", "lon"]], on="code", how="left")
    return out
