"""Potentiel renouvelable par commune (solaire photovoltaïque, éolien) et lien avec le pompage de l'eau.

Les résultats sont des ESTIMATIONS INDICATIVES issues d'une réanalyse : ils servent à comparer les
communes entre elles, pas à dimensionner un projet (pour cela : mesures de site, Global Solar/Wind Atlas).
"""
import numpy as np
import pandas as pd

from clarity.config import assumption_values

RHO_AIR = 1.225
V_IN, V_RATED, V_OUT = 3.0, 12.0, 25.0  # courbe de puissance générique d'une éolienne terrestre


def wind_capacity_factor(mean_speed) -> np.ndarray:
    """Facteur de charge estimé à partir de la vitesse moyenne (distribution de Rayleigh + courbe générique)."""
    mean_speed = np.atleast_1d(np.asarray(mean_speed, float))
    v = np.arange(0.0, 35.0, 0.1)[:, None]
    sigma = np.clip(mean_speed, 0.5, None)[None, :] / np.sqrt(np.pi / 2)
    pdf = (v / sigma ** 2) * np.exp(-(v ** 2) / (2 * sigma ** 2))
    power = np.where(v < V_IN, 0.0,
                     np.where(v < V_RATED, (v ** 3 - V_IN ** 3) / (V_RATED ** 3 - V_IN ** 3),
                              np.where(v < V_OUT, 1.0, 0.0)))
    return (pdf * power).sum(axis=0) * 0.1


def pump_kwh_per_m3(A: dict) -> float:
    """Énergie nécessaire pour pomper 1 m³ (kWh) à la hauteur et au rendement donnés."""
    return 1000.0 * 9.81 * A["pump_head_m"] / (3.6e6 * A["pump_efficiency"])


def potential(panel: pd.DataFrame, overrides=None) -> pd.DataFrame:
    A = assumption_values(overrides)
    m = (panel.groupby(["code", panel["date"].dt.month])
         .agg(rad=("rad_mj", "mean"), et0=("et0", "mean"), wind=("wind100", "mean"), v3=("wind100_v3", "mean"))
         .reset_index().rename(columns={"date": "month"}))
    m["cf"] = wind_capacity_factor(m["wind"].to_numpy())  # facteur de charge mensuel puis moyenne
    rows = []
    for code, g in m.groupby("code"):
        ghi_day = g["rad"].mean() / 3.6  # MJ/m²/j -> kWh/m²/j
        corr = np.corrcoef(g["rad"], g["et0"])[0, 1] if g["rad"].std() > 0 and g["et0"].std() > 0 else np.nan
        cf = float(g["cf"].mean())
        rows.append({
            "code": code,
            "ghi_kwh_m2_day": ghi_day,
            "pv_kwh_kwc_year": ghi_day * 365 * A["pv_performance_ratio"] * A["pv_tilt_gain"],
            "wind100_ms": g["wind"].mean(),
            "wind_cf": cf,
            "wind_kwh_kw_year": cf * 8760,
            "wind_power_density_w_m2": 0.5 * RHO_AIR * g["v3"].mean(),
            "pv_demand_match": corr,  # 1 = la production solaire suit exactement la demande d'irrigation (ET0)
        })
    return pd.DataFrame(rows)
