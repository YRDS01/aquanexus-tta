"""Pipeline complet : entrées -> indicateurs -> prévisions -> potentiel renouvelable -> priorités -> actions."""
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from clarity import communes as C
from clarity import decision as D
from clarity import forecast as F
from clarity import indicators as I
from clarity import renewables as R
from clarity import risks as RK
from clarity import agro as AG
from clarity.config import HORIZONS, PATHS, assumption_values, detect_mode
from clarity.sources import hcp as H
from clarity.sources import synthetic as S

PIPELINE_VERSION = "1.0"
REQUIRED_CLIMATE = ["code", "date", "tmean", "precip", "et0", "rad_mj", "wind100", "wind100_v3", "soil_moist"]


class MissingData(Exception):
    """Données d'entrée absentes ou incomplètes (le message explique quoi faire)."""


# ------------------------------------------------------------------ entrées
def load_inputs(mode=None) -> dict:
    mode = mode or detect_mode()
    if mode == "needs_climate":
        raise MissingData(
            "Les limites communales sont présentes mais pas la série climatique.\n"
            "Lancez : python scripts/fetch_climate.py --start 2000 --end 2025")
    if mode == "demo":
        communes = C.demo_communes()
        climate = S.synth_climate(communes)
        return dict(mode="demo", communes=communes, climate=climate, ndvi=S.synth_ndvi(climate),
                    hcp=S.synth_hcp(), hcp_report={"note": "Tableau HCP FICTIF (démonstration)"}, notes=[])
    # --- données réelles
    if not PATHS["boundaries"].exists():
        raise MissingData(f"Fichier des limites introuvable : {PATHS['boundaries']}")
    if not PATHS["climate"].exists():
        raise MissingData("Série climatique absente. Lancez : python scripts/fetch_climate.py")
    communes = C.load_real(PATHS["boundaries"])
    climate = pd.read_csv(PATHS["climate"], dtype={"code": str}, parse_dates=["date"])
    miss = [c for c in REQUIRED_CLIMATE if c not in climate.columns]
    if miss:
        raise MissingData(f"Colonnes manquantes dans {PATHS['climate'].name} : {miss}")
    climate = climate[climate["code"].isin(communes["code"])]
    notes = []
    hcp, hcp_report = None, {"note": "Aucun fichier HCP"}
    raw = H.load_hcp(PATHS["hcp"])
    if raw is None:
        notes.append("Aucune donnée HCP renseignée : les critères d'exposition et de vulnérabilité sont absents. "
                     "Remplissez data/hcp/hcp_communes.csv (gabarit : python scripts/make_hcp_template.py).")
    else:
        hcp, hcp_report = H.reconcile(communes, raw)
        if hcp_report["matched"] < 0.8 * hcp_report["communes"]:
            notes.append(f"Seulement {hcp_report['matched']} communes sur {hcp_report['communes']} rapprochées avec le HCP : vérifiez les codes.")
    ndvi = None
    if PATHS["ndvi"].exists():
        ndvi = pd.read_csv(PATHS["ndvi"], dtype={"code": str}, parse_dates=["date"])[["code", "date", "ndvi"]]
    else:
        notes.append("Pas de NDVI satellite (data/external/ndvi_monthly.csv) : la source non conventionnelle "
                     "satellite n'est pas encore intégrée. Voir scripts/gee_export_ndvi.py.")
    landcover = None
    if PATHS["landcover"].exists():
        landcover = pd.read_csv(PATHS["landcover"], dtype={"code": str})
    else:
        notes.append("Pas d'occupation du sol (data/external/landcover.csv) : surfaces irriguées inconnues.")
    hcp_detail = None
    if PATHS["hcp_detail"].exists():
        hcp_detail = pd.read_csv(PATHS["hcp_detail"], dtype={"code": str})
    else:
        notes.append("Pas de détail HCP (data/hcp/hcp_detail.csv) : urbain/rural, chômage et analphabétisme absents. Voir scripts/build_hcp_detail.py.")
    osm = None
    if PATHS["osm"].exists():
        osm = pd.read_csv(PATHS["osm"], dtype={"code": str})
    else:
        notes.append("Pas d'infrastructures OpenStreetMap (data/external/osm_features.csv) : critères barrages et routes absents.")
    fires = chirps = None
    if PATHS["fires"].exists():
        fires = pd.read_csv(PATHS["fires"], dtype={"code": str}, parse_dates=["date"])
    else:
        notes.append("Pas de feux NASA FIRMS (data/external/fires_monthly.csv) : risque d'incendie partiel.")
    if PATHS["chirps"].exists():
        chirps = pd.read_csv(PATHS["chirps"], dtype={"code": str}, parse_dates=["date"])
    return dict(mode="real", communes=communes, climate=climate, ndvi=ndvi, landcover=landcover, osm=osm, hcp_detail=hcp_detail, fires=fires, chirps=chirps, hcp=hcp, hcp_report=hcp_report, notes=notes)


def prepare_panel(climate: pd.DataFrame, ndvi=None):
    panel = climate.copy()
    panel["date"] = pd.to_datetime(panel["date"]).dt.to_period("M").dt.to_timestamp()
    if ndvi is not None:
        nd = ndvi.copy()
        nd["date"] = pd.to_datetime(nd["date"]).dt.to_period("M").dt.to_timestamp()
        panel = panel.merge(nd, on=["code", "date"], how="left")
    full = pd.date_range(panel["date"].min(), panel["date"].max(), freq="MS")
    idx = pd.MultiIndex.from_product([sorted(panel["code"].unique()), full], names=["code", "date"])
    panel = panel.drop_duplicates(["code", "date"]).set_index(["code", "date"]).reindex(idx).reset_index()
    num = [c for c in panel.columns if c not in ("code", "date")]
    panel[num] = panel.groupby("code")[num].transform(lambda s: s.interpolate(limit=2, limit_direction="both"))
    quality = {
        "n_communes": int(panel["code"].nunique()),
        "date_min": panel["date"].min(), "date_max": panel["date"].max(),
        "n_months": int(len(full)),
        "missing_share": {c: float(panel[c].isna().mean()) for c in num},
    }
    return panel, quality


# ------------------------------------------------------------------ calcul
def build_outputs(inputs: dict, progress=None) -> dict:
    def step(msg, frac):
        if progress:
            progress(msg, frac)

    t0 = time.time()
    step("Préparation de la table commune × mois", 0.05)
    panel, quality = prepare_panel(inputs["climate"], inputs["ndvi"])
    communes = inputs["communes"]
    communes = communes[communes["code"].isin(panel["code"].unique())].reset_index(drop=True)
    if len(communes) < 6:
        raise MissingData("Moins de 6 communes avec des données climatiques : le modèle ne peut pas être entraîné.")
    if quality["n_months"] < 96:
        raise MissingData("Moins de 8 ans de données mensuelles : prévision impossible. Téléchargez au moins 2000-2025.")
    last = panel["date"].max()
    t1, t2 = F.split_dates(last)

    step("Indicateurs (période de référence limitée à l'apprentissage)", 0.15)
    static = I.static_features(panel, communes)
    ind_eval = I.compute_indicators(panel, ref_end=t1).merge(static, on="code", how="left")

    step("Évaluation du modèle de prévision", 0.30)
    metrics = F.evaluate(ind_eval, F.feature_list(ind_eval), t1, t2)

    step("Indicateurs et prévision opérationnelle", 0.55)
    ind = I.compute_indicators(panel).merge(static, on="code", how="left")
    fc = F.forecast_next(ind)

    step("Potentiel renouvelable", 0.70)
    renew = R.potential(panel)

    step("Priorités et robustesse", 0.80)
    table = D.build_table(communes, inputs["hcp"], static, ind, fc).reset_index(drop=True)
    lc = inputs.get("landcover")
    allocated = False
    if lc is not None:
        table = table.merge(lc, on="code", how="left")
        if "cropland_ha" in table.columns:
            A0 = assumption_values()
            allocated = bool(table["irrigated_ha"].isna().all())
            if allocated:
                nd = inputs.get("ndvi")
                green = None
                if nd is not None:      # verdeur de la saison sèche (juin-septembre) : signe d'irrigation
                    dry = nd[nd["date"].dt.month.isin([6, 7, 8, 9])]
                    green = dry.groupby("code")["ndvi"].mean()
                    green = green.reindex(table["code"]).set_axis(table.index)
                table["irrigated_ha"] = AG.allocate_irrigated_ha(
                    table["cropland_ha"], green, A0["irrigated_region_ha"])
    if "irrigated_ha" in table.columns and table["irrigated_ha"].notna().any():
        tot = table["irrigated_ha"].sum()
        # part de chaque commune dans le total régional : permet de faire varier ce total dans l'application
        table["irrigated_share"] = table["irrigated_ha"] / tot if tot > 0 and allocated else np.nan
    clim = panel.assign(m=panel["date"].dt.month).groupby(["code", "m"])[["et0", "precip"]].mean().unstack("m")
    for m in range(1, 13):       # climatologie mensuelle : le besoin d'irrigation est recalculé selon Kc et l'efficience choisis
        table[f"et0_m{m}"] = table["code"].map(clim[("et0", m)])
        table[f"peff_m{m}"] = table["code"].map(pd.Series(AG.effective_rain_mm(clim[("precip", m)].to_numpy()), index=clim.index))
    hd = inputs.get("hcp_detail")
    if hd is not None:      # remplace les colonnes vides créées par build_table
        table = table.drop(columns=[c for c in hd.columns if c != "code" and c in table.columns]).merge(hd, on="code", how="left")
    osm = inputs.get("osm")
    if osm is not None:
        table = table.drop(columns=[c for c in osm.columns if c != "code" and c in table.columns]).merge(osm, on="code", how="left")
        table["road_isolation"] = 1.0 / (1.0 + table["road_km_per_km2"])      # 1 = aucune route principale, vers 0 = très desservie
    if inputs["mode"] == "real":
        fr = RK.fire_risk(table, inputs.get("fires"))
        dg = RK.degradation_risk(table, inputs.get("ndvi"), inputs.get("chirps"))
        new_cols = [c for c in list(fr.columns) + list(dg.columns) if c != "code"]
        table = table.drop(columns=[c for c in new_cols if c in table.columns])   # colonnes vides créées par build_table
        table = table.merge(fr, on="code", how="left").merge(dg, on="code", how="left")
        if inputs.get("chirps") is not None:
            quality["rain_check"] = RK.rain_validation(inputs["climate"], inputs["chirps"])
    avail = D.available_criteria(table)
    norm = D.normalise(table, avail)
    weights = D.default_weights(avail)
    table["priority"] = D.priority_scores(norm, weights)
    table["priority_class"] = D.priority_class(table["priority"])
    rank, draws = D.priority_mc(norm)
    rank["code"] = table["code"].to_numpy()
    table = table.merge(renew, on="code", how="left")

    step("Bibliothèque d'actions", 0.92)
    actions = D.build_actions(table, renew)

    step("Terminé", 1.0)
    return dict(
        mode=inputs["mode"], communes=communes, panel=ind, metrics=metrics, forecast=fc, renew=renew,
        table=table, norm=norm, avail=avail, weights=weights, rank=rank, draws=draws, actions=actions,
        quality=quality, hcp_report=inputs["hcp_report"], notes=inputs["notes"],
        meta=dict(last_date=last, t1=t1, t2=t2, horizons=HORIZONS, features=F.feature_list(ind),
                  built_at=pd.Timestamp.now(), seconds=time.time() - t0, version=PIPELINE_VERSION),
    )


# ------------------------------------------------------------------ cache disque
def fingerprint(mode: str):
    parts = [PIPELINE_VERSION, mode]
    if mode == "real":
        for k in ("boundaries", "hcp", "hcp_detail", "climate", "ndvi", "landcover", "osm", "fires", "chirps"):
            p = PATHS[k]
            parts.append((k, p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else (k, None))
    return tuple(parts)


def _out_file(mode):
    return Path(PATHS["outputs"]) / f"clarity_outputs_{mode}.pkl"


def save_outputs(out: dict, mode: str):
    f = _out_file(mode)
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "wb") as fh:
        pickle.dump({"fingerprint": fingerprint(mode), "out": out}, fh)
    return f


def load_saved(mode: str):
    f = _out_file(mode)
    if not f.exists():
        return None
    try:
        with open(f, "rb") as fh:
            blob = pickle.load(fh)
        return blob["out"] if blob["fingerprint"] == fingerprint(mode) else None
    except Exception:
        return None


def get_outputs(force=False, progress=None) -> dict:
    mode = detect_mode()
    if mode == "needs_climate":
        load_inputs(mode)  # lève MissingData avec les instructions
    if not force:
        saved = load_saved(mode)
        if saved is not None:
            return saved
    out = build_outputs(load_inputs(mode), progress=progress)
    try:
        save_outputs(out, mode)
    except Exception:
        pass
    return out
