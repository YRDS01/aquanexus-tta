"""Deux indicateurs complémentaires : risque d'incendie et dégradation des ressources naturelles.

Principe commun : chaque indicateur est la moyenne pondérée de composantes mesurées, chacune transformée en rang
percentile 0-1 entre communes (0 = la moins exposée, 1 = la plus exposée). Les poids sont affichés dans l'application.
Indicateurs relatifs à la région TTA : ils classent les communes, ils ne mesurent pas un risque absolu.
"""
import numpy as np
import pandas as pd

# Poids égaux entre composantes (OCDE/JRC 2008) : aucune pondération n'est ajustée sur les données.
FIRE_WEIGHTS = {"fire_density": 1 / 3, "fuel_share": 1 / 3, "dryness": 1 / 3}
DEGRAD_WEIGHTS = {"ndvi_trend": 0.25, "ndvi_recent": 0.25, "rain_trend": 0.25, "bare_share": 0.25}


def _rank(s: pd.Series) -> pd.Series:
    return s.rank(pct=True, method="average")


def _slope_per_decade(df: pd.DataFrame, value: str, relative=True) -> pd.Series:
    """Pente linéaire de la moyenne annuelle (sur années complètes), par commune, par décennie (en % de la moyenne si relative)."""
    d = df.copy()
    d["year"] = d["date"].dt.year
    n = d.groupby(["code", "year"])[value].count().unstack()
    full = n.columns[(n >= 12).all()] if len(n) else []
    ann = d[d["year"].isin(full)].groupby(["code", "year"])[value].agg("sum" if value == "chirps_mm" else "mean").unstack()
    out = {}
    for code, row in ann.iterrows():
        y, v = row.index.to_numpy(float), row.to_numpy(float)
        ok = ~np.isnan(v)
        if ok.sum() < 8:
            out[code] = np.nan
            continue
        b = np.polyfit(y[ok], v[ok], 1)[0] * 10
        out[code] = b / v[ok].mean() * 100 if relative and v[ok].mean() else b
    return pd.Series(out)


def fire_risk(table: pd.DataFrame, fires: pd.DataFrame | None) -> pd.DataFrame:
    """table : colonnes code, stress_recent, stress_forecast, arbres_pct, arbustes_pct, prairie_pct, total_km2."""
    t = table[["code"]].copy().set_index("code")
    if fires is not None and "total_km2" in table.columns:
        f = fires.copy()
        f["year"] = f["date"].dt.year
        last = f["year"].max()
        f = f[f["year"] > last - 15]
        annual = f.groupby("code")["fire_count"].sum() / f["year"].nunique()
        km2 = table.set_index("code")["total_km2"]
        t["fire_density"] = (annual / km2 * 100).reindex(t.index)          # détections / an / 100 km²
    fuel_cols = [c for c in ("arbres_pct", "arbustes_pct", "prairie_pct") if c in table.columns]
    if fuel_cols:
        t["fuel_share"] = table.set_index("code")[fuel_cols].sum(axis=1)
    dry = table.set_index("code")[["stress_recent", "stress_forecast"]].mean(axis=1)
    t["dryness"] = dry
    comps = [c for c in FIRE_WEIGHTS if c in t.columns and t[c].notna().any()]
    w = pd.Series({c: FIRE_WEIGHTS[c] for c in comps})
    t["fire_risk"] = sum(_rank(t[c]).fillna(0.5) * w[c] for c in comps) / w.sum()
    return t.reset_index()


def degradation_risk(table: pd.DataFrame, ndvi: pd.DataFrame | None, chirps: pd.DataFrame | None) -> pd.DataFrame:
    t = table[["code"]].copy().set_index("code")
    if ndvi is not None:
        t["ndvi_trend_pct_dec"] = _slope_per_decade(ndvi, "ndvi")
        n = ndvi.copy()
        last = n["date"].max()
        recent = n[n["date"] > last - pd.DateOffset(months=12)].groupby("code")["ndvi"].mean()
        n["year"], n["m"] = n["date"].dt.year, n["date"].dt.month
        clim = n[n["date"] <= last - pd.DateOffset(months=12)].groupby(["code", "m"])["ndvi"].mean()
        clim = clim.groupby("code").mean()
        sd = n[n["date"] <= last - pd.DateOffset(months=12)].groupby(["code", "year"])["ndvi"].mean().groupby("code").std()
        t["ndvi_recent_z"] = ((recent - clim) / sd).reindex(t.index)
    if chirps is not None:
        t["rain_trend_pct_dec"] = _slope_per_decade(chirps, "chirps_mm")
    if "sol_nu_pct" in table.columns:
        t["bare_share"] = table.set_index("code")["sol_nu_pct"]
    # sens : une pente / anomalie négative = plus de dégradation
    parts = {}
    if "ndvi_trend_pct_dec" in t:
        parts["ndvi_trend"] = _rank(-t["ndvi_trend_pct_dec"])
    if "ndvi_recent_z" in t:
        parts["ndvi_recent"] = _rank(-t["ndvi_recent_z"])
    if "rain_trend_pct_dec" in t:
        parts["rain_trend"] = _rank(-t["rain_trend_pct_dec"])
    if "bare_share" in t:
        parts["bare_share"] = _rank(t["bare_share"])
    w = pd.Series({c: DEGRAD_WEIGHTS[c] for c in parts})
    t["degradation_risk"] = sum(parts[c].fillna(0.5) * w[c] for c in parts) / w.sum() if len(parts) else np.nan
    return t.reset_index()


def rain_validation(climate: pd.DataFrame, chirps: pd.DataFrame) -> dict:
    """Accord entre la pluie ERA5-Land (modèle) et CHIRPS (satellite + stations) : corrélation mensuelle par commune."""
    m = climate[["code", "date", "precip"]].merge(chirps, on=["code", "date"])
    r = m.groupby("code").apply(lambda g: g["precip"].corr(g["chirps_mm"]), include_groups=False)
    return dict(corr_median=float(r.median()), corr_min=float(r.min()), n=int(len(r)),
                bias_pct=float((m["precip"].sum() - m["chirps_mm"].sum()) / m["chirps_mm"].sum() * 100))
