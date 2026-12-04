"""Prévision par apprentissage automatique de l'anomalie d'humidité du sol à 1, 2 et 3 mois.

- Modèle : LightGBM, régression quantile (10 %, 50 %, 90 %), un modèle par horizon.
- Réduction vers la climatologie : la prévision (écart à la normale) est multipliée par un poids w in [0, 1] choisi sur la
  période de CALIBRATION (jamais sur le test). Si le modèle n'apporte rien à un horizon, w tend vers 0 et la prévision
  retombe sur la climatologie : le modèle ne peut pas faire pire que la moyenne par excès de confiance.
- Incertitude : calibration CQR (prédiction conforme) pour un intervalle à 80 % de couverture visée.
- Évaluation : découpage temporel selon la date de la CIBLE (apprentissage / calibration / test),
  comparaison à deux références (climatologie, persistance), validation spatiale en plus.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.cluster import KMeans

from clarity.config import HORIZONS
from clarity.indicators import stress_from_z

ALPHA = 0.2  # intervalle à 80 %
BASE_FEATURES = ["sm_l0", "sm_l1", "sm_l2", "sm_l3", "sm_l6", "dsm1", "spi1", "spi3", "spi6", "spei3",
                 "tanom", "month_sin", "month_cos", "aridity", "lat", "lon"]


def feature_list(df: pd.DataFrame):
    f = list(BASE_FEATURES)
    if "ndvi_z" in df.columns and df["ndvi_z"].notna().any():
        f.append("ndvi_z")
    return f


def split_dates(last_date, test_months=36, calib_months=24):
    """T1 : fin de l'apprentissage ; T2 : fin de la calibration (début du test après T2)."""
    last = pd.Timestamp(last_date)
    t2 = last - pd.DateOffset(months=test_months)
    t1 = t2 - pd.DateOffset(months=calib_months)
    return t1, t2


def supervised(df: pd.DataFrame, h: int) -> pd.DataFrame:
    d = df.sort_values(["code", "date"]).copy()
    g = d.groupby("code")["sm_z"]
    d["sm_l0"] = d["sm_z"]
    for lag in (1, 2, 3, 6):
        d[f"sm_l{lag}"] = g.shift(lag)
    d["dsm1"] = d["sm_z"] - d["sm_l1"]
    d["month_sin"] = np.sin(2 * np.pi * d["date"].dt.month / 12)
    d["month_cos"] = np.cos(2 * np.pi * d["date"].dt.month / 12)
    d["y"] = g.shift(-h)
    d["target_date"] = d["date"] + pd.DateOffset(months=h)
    return d


def _fit(X, y):
    models = {}
    for name, a in (("q10", 0.1), ("q50", 0.5), ("q90", 0.9)):
        m = lgb.LGBMRegressor(objective="quantile", alpha=a, n_estimators=250, learning_rate=0.05,
                              num_leaves=15, min_child_samples=80, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, reg_lambda=5.0, random_state=0, verbose=-1)
        m.fit(X, y)
        models[name] = m
    return models


def _predict(models, X, w=1.0):
    lo, med, hi = (w * models[k].predict(X) for k in ("q10", "q50", "q90"))
    return np.minimum(lo, med), med, np.maximum(hi, med)


def _cv_shrink_weight(lab: pd.DataFrame, feats, upto, folds=5) -> float:
    """Poids de réduction estimé sur des prévisions HORS ÉCHANTILLON : 5 blocs temporels successifs (fenêtre extensible).
    Plus robuste qu'une calibration sur 2 ans : le poids reflète la capacité du modèle à prévoir sur plusieurs régimes."""
    sub = lab[lab["target_date"] <= upto]
    dates = np.sort(sub["target_date"].unique())
    if len(dates) < 60:
        return 0.0
    cuts = dates[np.linspace(int(0.4 * len(dates)), len(dates) - 1, folds + 1).astype(int)]
    ys, ps = [], []
    for a, b in zip(cuts[:-1], cuts[1:]):
        tr = sub[sub["target_date"] < a]
        te = sub[(sub["target_date"] >= a) & (sub["target_date"] <= b)]
        if len(tr) < 500 or len(te) < 50:
            continue
        m = lgb.LGBMRegressor(objective="quantile", alpha=0.5, n_estimators=150, learning_rate=0.05, num_leaves=15,
                              min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              reg_lambda=5.0, random_state=0, verbose=-1).fit(tr[feats], tr["y"])
        ys.append(te["y"].to_numpy())
        ps.append(m.predict(te[feats]))
    if not ys:
        return 0.0
    y, p = np.concatenate(ys), np.concatenate(ps)
    den = float(np.sum(p ** 2))
    return float(np.clip(np.sum(y * p) / den, 0.0, 1.0)) if den > 0 else 0.0


def _shrink_weight(models, X, y) -> float:
    """Poids w in [0, 1] minimisant l'erreur quadratique de w * prévision sur la calibration (0 = climatologie)."""
    med = models["q50"].predict(X)
    den = float(np.sum(med ** 2))
    return float(np.clip(np.sum(y * med) / den, 0.0, 1.0)) if den > 0 else 0.0


def _conformal_q(models, X, y, alpha=ALPHA, w=1.0) -> float:
    lo, _, hi = _predict(models, X, w)
    s = np.maximum(lo - y, y - hi)
    n = len(s)
    k = min(n, int(np.ceil((n + 1) * (1 - alpha))))
    return float(np.sort(s)[k - 1])


def _pinball(y, q, a):
    d = y - q
    return float(np.mean(np.maximum(a * d, (a - 1) * d)))


def evaluate(ind: pd.DataFrame, features, t1, t2, horizons=HORIZONS) -> pd.DataFrame:
    """Évalue le modèle sur la période de test, par horizon, face aux références."""
    rows = []
    for h in horizons:
        d = supervised(ind, h).dropna(subset=["y", "sm_l0"])
        train = d[d["target_date"] <= t1]
        calib = d[(d["target_date"] > t1) & (d["target_date"] <= t2)]
        test = d[d["target_date"] > t2]
        if min(len(train), len(calib), len(test)) < 50:
            continue
        feats = feature_list(d)
        models = _fit(train[feats], train["y"])
        w = _cv_shrink_weight(d, feats, t2)            # uniquement des données <= fin de calibration
        qhat = _conformal_q(models, calib[feats], calib["y"].to_numpy(), w=w)
        lo, med, hi = _predict(models, test[feats], w)
        y = test["y"].to_numpy()
        mae_m = float(np.mean(np.abs(y - med)))
        mae_p = float(np.mean(np.abs(y - test["sm_l0"].to_numpy())))
        mae_c = float(np.mean(np.abs(y)))
        row = {
            "horizon": h, "n_test": int(len(test)), "poids_modele": w,
            "mae_modele": mae_m, "mae_persistance": mae_p, "mae_climatologie": mae_c,
            "gain_vs_persistance": 1 - mae_m / mae_p, "gain_vs_climatologie": 1 - mae_m / mae_c,
            "rmse_modele": float(np.sqrt(np.mean((y - med) ** 2))),
            "pinball_moyen": float(np.mean([_pinball(y, lo, 0.1), _pinball(y, med, 0.5), _pinball(y, hi, 0.9)])),
            "couverture_80": float(np.mean((y >= lo - qhat) & (y <= hi + qhat))),
            "largeur_80": float(np.mean(hi - lo + 2 * qhat)),
            "cv_spatial_mae": np.nan, "cv_spatial_persistance": np.nan,
        }
        if h == horizons[0]:
            row.update(_spatial_cv(train, test, feats))
        rows.append(row)
    return pd.DataFrame(rows)


def _spatial_cv(train, test, feats, k=5):
    """Entraîne en excluant tout un groupe de communes voisines, teste sur ce groupe (généralisation spatiale)."""
    coords = train.groupby("code")[["lat", "lon"]].first()
    if len(coords) < 10:
        return {}
    km = KMeans(n_clusters=min(k, len(coords) // 2), n_init=5, random_state=0).fit(coords)
    cl = pd.Series(km.labels_, index=coords.index)
    errs, errs_p = [], []
    for c in sorted(cl.unique()):
        held = set(cl.index[cl == c])
        tr = train[~train["code"].isin(held)]
        te = test[test["code"].isin(held)]
        if len(tr) < 100 or len(te) < 20:
            continue
        m = lgb.LGBMRegressor(objective="quantile", alpha=0.5, n_estimators=250, learning_rate=0.05,
                              num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=0, verbose=-1).fit(tr[feats], tr["y"])
        errs.append(np.abs(te["y"].to_numpy() - m.predict(te[feats])))
        errs_p.append(np.abs(te["y"].to_numpy() - te["sm_l0"].to_numpy()))
    if not errs:
        return {}
    return {"cv_spatial_mae": float(np.mean(np.concatenate(errs))),
            "cv_spatial_persistance": float(np.mean(np.concatenate(errs_p)))}


def forecast_next(ind: pd.DataFrame, features=None, horizons=HORIZONS, calib_months=24) -> pd.DataFrame:
    """Prévision opérationnelle depuis la dernière date observée, avec intervalle conforme à 80 %."""
    last = ind["date"].max()
    tc = last - pd.DateOffset(months=calib_months)
    out = []
    for h in horizons:
        d = supervised(ind, h)
        feats = features or feature_list(d)
        lab = d.dropna(subset=["y", "sm_l0"])
        train = lab[lab["target_date"] <= tc]
        calib = lab[lab["target_date"] > tc]
        models = _fit(train[feats], train["y"])
        w = _cv_shrink_weight(lab, feats, last)
        qhat = _conformal_q(models, calib[feats], calib["y"].to_numpy(), w=w)
        new = d[(d["date"] == last)].dropna(subset=["sm_l0"])
        lo, med, hi = _predict(models, new[feats], w)
        out.append(pd.DataFrame({
            "code": new["code"].to_numpy(), "horizon": h,
            "target_date": new["target_date"].to_numpy(),
            "q10": lo - qhat, "q50": med, "q90": hi + qhat,
            "persistance": new["sm_l0"].to_numpy(),
        }))
    fc = pd.concat(out, ignore_index=True)
    fc["stress_fc"] = stress_from_z(fc["q50"])
    fc["stress_fc_min"] = stress_from_z(fc["q90"])
    fc["stress_fc_max"] = stress_from_z(fc["q10"])
    return fc
