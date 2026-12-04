"""Besoin en eau d'irrigation par commune (méthode FAO-56) et répartition de la surface irriguée.

Besoin net mensuel  = max(0, Kc × ET0 − Peff)            (Allen et al. 1998, FAO-56)
Pluie efficace Peff = formule USDA-SCS (mm/mois) :  P(125 − 0,2P)/125 si P ≤ 250 ; 125 + 0,1P sinon
Besoin brut         = besoin net / efficience d'application   (FAO Training Manual 5)
1 mm sur 1 ha = 10 m³.
"""
import numpy as np
import pandas as pd


def effective_rain_mm(p):
    p = np.asarray(p, float)
    return np.where(p <= 250, p * (125 - 0.2 * p) / 125.0, 125 + 0.1 * p)


def net_irrigation_need_mm(panel: pd.DataFrame, kc: float) -> pd.Series:
    """Besoin net annuel (mm) par commune, à partir de la climatologie mensuelle (pluie et ET0 observées)."""
    m = panel.assign(month=panel["date"].dt.month).groupby(["code", "month"])[["precip", "et0"]].mean()
    m["need"] = np.maximum(0.0, kc * m["et0"] - effective_rain_mm(m["precip"]))
    return m.groupby("code")["need"].sum()


def gross_irrigation_m3_per_ha(panel: pd.DataFrame, kc: float, eff: float) -> pd.Series:
    return net_irrigation_need_mm(panel, kc) / eff * 10.0


def allocate_irrigated_ha(cropland_ha: pd.Series, greenness: pd.Series | None, total_ha: float) -> pd.Series:
    """Répartit le total régional irrigué entre communes au prorata des surfaces cultivées (WorldCover)
    pondérées par la verdeur estivale (NDVI), sans dépasser la surface cultivée de chaque commune."""
    crop = cropland_ha.fillna(0.0).clip(lower=0)
    w = crop * (greenness.reindex(crop.index).fillna(greenness.median()).clip(lower=0.05) if greenness is not None else 1.0)
    out = pd.Series(0.0, index=crop.index)
    left, free = float(total_ha), w > 0
    for _ in range(20):
        if left < 1 or not free.any():
            break
        add = left * w[free] / w[free].sum()
        new = np.minimum(out[free] + add, crop[free])
        left -= float((new - out[free]).sum())
        out[free] = new
        free = free & (out < crop - 1e-9)
    return out.round(0)
