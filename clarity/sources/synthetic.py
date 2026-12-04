"""Jeu SYNTHÉTIQUE de démonstration.

Sert uniquement à faire fonctionner et tester l'outil quand aucune donnée réelle n'est présente.
Rien de ce qui sort de ce module ne décrit la réalité : l'application le signale en permanence.
"""
import numpy as np
import pandas as pd

from clarity.communes import demo_seed_table

MONTH_FRAC = np.array([0.13, 0.12, 0.12, 0.09, 0.06, 0.02, 0.005, 0.01, 0.04, 0.11, 0.14, 0.15])
MONTH_FRAC = MONTH_FRAC / MONTH_FRAC.sum()


def synth_climate(communes: pd.DataFrame, start="2000-01-01", end="2025-12-01", seed=7) -> pd.DataFrame:
    """Série mensuelle par commune : régime méditerranéen, sécheresses régionales, bilan hydrique simple."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="MS")
    T = len(dates)
    month = dates.month.to_numpy()
    yrs = (dates.year - dates.year[0]).to_numpy()
    season = np.sin(2 * np.pi * (month - 4) / 12)

    z = np.zeros(T)  # choc climatique régional autocorrélé
    for t in range(1, T):
        z[t] = 0.35 * z[t - 1] + rng.normal() * np.sqrt(1 - 0.35 ** 2)

    frames = []
    for _, c in communes.iterrows():
        lat, lon = float(c["lat"]), float(c["lon"])
        p_ann = 950 - 230 * (lon + 6.3) + (150 if (lat < 35.25 and -5.6 < lon < -4.2) else 0)
        p_ann = max(p_ann + rng.normal(0, 30), 250)
        mean_p = p_ann * MONTH_FRAC[month - 1]
        precip = rng.gamma(2.5, mean_p / 2.5) * np.exp(0.35 * z)
        dry_summer = np.isin(month, (6, 7, 8)) & (rng.random(T) < 0.35)
        precip = np.where(dry_summer, 0.0, precip)

        et0 = (115 + 75 * season) * (1 + 0.06 * (lon + 6.3)) * (1 + 0.05 * rng.normal(size=T)) - 3 * z
        et0 = np.clip(et0, 15, None)
        tmean = 17.8 + 7.2 * season + 0.035 * yrs + 0.8 * (lon + 6.3) * (season > 0) + rng.normal(0, 0.7, T) - 0.4 * z
        tmax = tmean + 5 + 2 * np.clip(season, 0, 1)
        rad = 15 + 9 * season - 1.0 * (lat - 35) - 0.4 * z + rng.normal(0, 0.4, T)
        d = np.hypot(lat - 35.8, (lon + 5.6) * 0.82)
        wind = 5.2 + 0.9 * np.sin(2 * np.pi * (month - 7) / 12) + 2.6 * np.exp(-d / 0.45) + rng.normal(0, 0.5, T)
        wind = np.clip(wind, 1.0, None)
        wind_v3 = 1.91 * wind ** 3 * (1 + 0.05 * rng.normal(size=T))

        cap, S = 150.0, 75.0
        soil = np.zeros(T)
        for t in range(T):
            S = min(cap, max(0.0, S + precip[t] - 0.8 * et0[t] * (S / cap)))
            soil[t] = 0.08 + 0.32 * S / cap

        frames.append(pd.DataFrame({
            "code": c["code"], "date": dates,
            "tmean": tmean, "tmax": tmax, "precip": precip, "et0": et0,
            "rad_mj": rad, "wind100": wind, "wind100_v3": wind_v3,
            "rx1day": precip * (0.22 + 0.10 * rng.random(T)),
            "cdd": np.clip(31 * np.exp(-precip / 18), 0, 31).round(),
            "hot_days": (31 * np.clip((tmax - 28) / 12, 0, 1) ** 2).round(),
            "soil_moist": soil,
        }))
    return pd.concat(frames, ignore_index=True)


def synth_ndvi(climate: pd.DataFrame, seed=11) -> pd.DataFrame:
    """NDVI synthétique, retardé d'un mois sur l'humidité du sol."""
    rng = np.random.default_rng(seed)
    out = climate[["code", "date", "soil_moist"]].sort_values(["code", "date"]).copy()
    lag = out.groupby("code")["soil_moist"].shift(1).fillna(out["soil_moist"])
    out["ndvi"] = 0.18 + 0.55 * (lag - 0.08) / 0.32 + rng.normal(0, 0.02, len(out))
    return out[["code", "date", "ndvi"]].reset_index(drop=True)


def synth_hcp(seed=5) -> pd.DataFrame:
    """Tableau socio-économique FICTIF aux colonnes du gabarit HCP."""
    rng = np.random.default_rng(seed)
    t = demo_seed_table()
    return pd.DataFrame({
        "code": t["code"],
        "population": t["pop"],
        "menages": (t["pop"] / 4.2).round().astype(int),
        "irrigated_ha": (t["agri"] / 100 * rng.uniform(800, 6000, len(t))).round(),
        "agri_share": (t["agri"] / 100).clip(0, 1),
        "piped_water_share": np.clip(1 - t["acc"] / 100 * 0.9 + rng.normal(0, 0.04, len(t)), 0.2, 0.99),
        "poverty_rate": np.clip(0.04 + 0.002 * t["acc"] + rng.normal(0, 0.02, len(t)), 0.02, 0.35),
    })
