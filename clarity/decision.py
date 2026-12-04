"""Aide à la décision : priorités robustes et arbitrage budgétaire.

1. Priorité d'une commune = somme pondérée de critères (aléa, exposition, vulnérabilité), en rangs percentiles.
2. Robustesse : les pondérations sont tirées au hasard (Dirichlet) des milliers de fois ; on mesure la
   stabilité du rang de chaque commune.
3. Arbitrage : à budget donné, choisit les actions (goutte-à-goutte, pompage solaire, double dividende,
   fuites du réseau) qui maximisent la valeur annuelle pondérée par la priorité (programmation linéaire
   en nombres entiers), puis teste la stabilité de ce choix sous incertitude sur les coûts et les valeurs.
"""
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix, vstack

from clarity.config import ASSUMPTIONS, assumption_values
from clarity.renewables import pump_kwh_per_m3

CRITERIA = {
    "aridity": ("Aléa", "Aridité structurelle"),
    "stress_recent": ("Aléa", "Stress hydrique récent (6 mois)"),
    "stress_forecast": ("Aléa", "Stress hydrique prévu (1-3 mois)"),
    "fire_risk": ("Aléa", "Risque d'incendie"),
    "degradation_risk": ("Aléa", "Dégradation des ressources naturelles"),
    "pop": ("Exposition", "Population exposée"),
    "irrigated_ha": ("Exposition", "Surfaces irriguées"),
    "pop_rurale": ("Exposition", "Population rurale"),
    "dist_water_storage_km": ("Vulnérabilité", "Éloignement d'un barrage ou d'une retenue"),
    "road_isolation": ("Vulnérabilité", "Isolement routier"),
    "rural_share": ("Vulnérabilité", "Part de population rurale"),
    "analphabetisme_15p": ("Vulnérabilité", "Analphabétisme (15 ans et plus)"),
    "taux_chomage": ("Vulnérabilité", "Chômage"),
    "no_piped_water": ("Vulnérabilité", "Ménages sans eau courante"),
    "poverty_rate": ("Vulnérabilité", "Pauvreté"),
}
# Cadre du risque du GIEC (AR5/AR6) : risque = aléa × exposition × vulnérabilité. Trois composantes à poids égaux,
# critères à poids égaux dans chaque composante : pondération par défaut recommandée en l'absence de consensus
# (OCDE/JRC, Handbook on Constructing Composite Indicators, 2008). Son effet est mesuré par l'analyse de stabilité (Monte-Carlo).
GROUP_WEIGHT = {"Aléa": 1 / 3, "Exposition": 1 / 3, "Vulnérabilité": 1 / 3}
CLASS_LABELS = ["Très faible", "Faible", "Modérée", "Élevée", "Très élevée"]
ACTIONS = {
    "drip": "Goutte-à-goutte",
    "pv_pump": "Pompage solaire",
    "drip_pv": "Goutte-à-goutte + pompage solaire (double dividende)",
    "leaks": "Réduction des fuites du réseau",
}
IRRIGATION_ACTIONS = ("drip", "pv_pump", "drip_pv")


# ------------------------------------------------------------------ table des critères
def build_table(communes, hcp, static, ind, fc) -> pd.DataFrame:
    last = ind["date"].max()
    recent = (ind[ind["date"] > last - pd.DateOffset(months=6)].groupby("code")["stress01"].mean()
              .rename("stress_recent"))
    forecast = fc.groupby("code")["stress_fc"].mean().rename("stress_forecast")
    t = communes[["code", "name_fr", "province", "lat", "lon"]].merge(
        static[["code", "aridity", "p_annual", "et0_annual"]], on="code", how="left")
    t = t.merge(recent, on="code", how="left").merge(forecast, on="code", how="left")
    if hcp is not None:
        h = hcp.rename(columns={"population": "pop"}).copy()
        if "piped_water_share" in h.columns:
            h["no_piped_water"] = 1 - h["piped_water_share"]
        keep = ["code"] + [c for c in ("pop", "irrigated_ha", "no_piped_water", "poverty_rate",
                                       "menages", "agri_share") if c in h.columns]
        t = t.merge(h[keep], on="code", how="left")
    for c in CRITERIA:
        if c not in t.columns:
            t[c] = np.nan
    return t


def available_criteria(table: pd.DataFrame, min_share=0.8):
    return [c for c in CRITERIA if table[c].notna().mean() >= min_share]


def normalise(table: pd.DataFrame, avail) -> pd.DataFrame:
    """Rang percentile 0-1 de chaque critère (robuste aux valeurs extrêmes et aux échelles différentes)."""
    return pd.DataFrame({c: table[c].rank(pct=True, method="average").fillna(0.5) for c in avail},
                        index=table.index)


def default_weights(avail) -> dict:
    groups = {}
    for c in avail:
        groups.setdefault(CRITERIA[c][0], []).append(c)
    tot = sum(GROUP_WEIGHT[g] for g in groups)
    w = {}
    for g, cs in groups.items():
        for c in cs:
            w[c] = GROUP_WEIGHT[g] / tot / len(cs)
    return w


def priority_scores(norm: pd.DataFrame, weights: dict) -> pd.Series:
    w = pd.Series({c: weights.get(c, 0.0) for c in norm.columns})
    s = w.sum()
    w = w / s if s > 0 else w + 1.0 / len(w)
    return (norm * w).sum(axis=1)


def priority_class(score: pd.Series) -> pd.Series:
    pct = score.rank(pct=True)
    return pd.cut(pct, [0, 0.2, 0.4, 0.6, 0.8, 1.0], labels=CLASS_LABELS, include_lowest=True).astype(str)


def priority_mc(norm: pd.DataFrame, n_draws=2000, seed=0):
    """Stabilité des rangs sous pondérations aléatoires. Retourne (statistiques, tirages de scores m×n)."""
    rng = np.random.default_rng(seed)
    m, k = norm.shape
    W = rng.dirichlet(np.ones(k), size=n_draws)         # n × k
    draws = norm.to_numpy() @ W.T                       # m × n
    order = np.argsort(-draws, axis=0)
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.repeat(np.arange(1, m + 1)[:, None], n_draws, axis=1), axis=0)
    top_k = max(3, int(round(0.1 * m)))
    stats = pd.DataFrame({
        "rank_median": np.median(ranks, axis=1),
        "rank_p10": np.percentile(ranks, 10, axis=1),
        "rank_p90": np.percentile(ranks, 90, axis=1),
        "p_top": (ranks <= top_k).mean(axis=1),
    }, index=norm.index)
    stats.attrs["top_k"] = top_k
    return stats, draws.astype(np.float32)


# ------------------------------------------------------------------ actions
def build_actions(table: pd.DataFrame, renew: pd.DataFrame, overrides=None) -> pd.DataFrame:
    A = assumption_values(overrides)
    t = table.drop(columns=["pv_kwh_kwc_year"], errors="ignore").merge(
        renew[["code", "pv_kwh_kwc_year"]], on="code", how="left")
    kwh_m3 = pump_kwh_per_m3(A)
    L = A["domestic_l_per_cap_day"] * 365 / 1000.0  # m³/hab/an
    rows = []
    for r in t.itertuples():
        prio = r.priority if pd.notna(getattr(r, "priority", np.nan)) else 0.5
        base = dict(code=r.code, priority=float(prio))
        share = getattr(r, "irrigated_share", np.nan)
        total_ha = share * A["irrigated_region_ha"] if pd.notna(share) else r.irrigated_ha
        ha = total_ha * A["coverage"] if pd.notna(total_ha) else 0.0
        if ha > 0 and pd.notna(r.pv_kwh_kwc_year) and r.pv_kwh_kwc_year > 0:
            et0 = np.array([getattr(r, f"et0_m{m}", np.nan) for m in range(1, 13)], float)
            peff = np.array([getattr(r, f"peff_m{m}", np.nan) for m in range(1, 13)], float)
            if np.isnan(et0).any() or np.isnan(peff).any():
                continue
            # FAO-56 : besoin net = Kc × ET0 − pluie efficace (mensuel, jamais négatif), brut = net / efficience ; 1 mm = 10 m³/ha
            per_ha = np.maximum(0.0, A["kc_annual"] * et0 - peff).sum() / A["irrigation_eff_surface"] * 10.0
            use = ha * per_ha
            drip_cost = ha * A["drip_cost_mad_per_ha"]
            e_now = use * kwh_m3
            e_after = use * (1 - A["drip_water_saving"]) * kwh_m3
            rows.append({**base, "action": "drip", "family": "irrigation", "cost_mad": drip_cost,
                         "water_m3": use * A["drip_water_saving"], "kwh": 0.0, "ha": ha})
            rows.append({**base, "action": "pv_pump", "family": "irrigation",
                         "cost_mad": e_now / r.pv_kwh_kwc_year * A["pv_cost_mad_per_kwc"],
                         "water_m3": 0.0, "kwh": e_now, "ha": ha})
            rows.append({**base, "action": "drip_pv", "family": "irrigation",
                         "cost_mad": drip_cost + e_after / r.pv_kwh_kwc_year * A["pv_cost_mad_per_kwc"],
                         "water_m3": use * A["drip_water_saving"], "kwh": e_after, "ha": ha})
        if pd.notna(r.pop) and r.pop > 0:
            demand = r.pop * L
            losses = demand / (1 - A["network_loss_frac"]) * A["network_loss_frac"]
            saved = losses * A["leak_reduction_frac"]
            rows.append({**base, "action": "leaks", "family": "network",
                         "cost_mad": saved * A["leak_cost_mad_per_m3_year"],
                         "water_m3": saved, "kwh": 0.0, "ha": 0.0})
    acts = pd.DataFrame(rows)
    if acts.empty:
        return acts
    acts["label"] = acts["action"].map(ACTIONS)
    acts["co2_t"] = acts["kwh"] * A["grid_emission_kg_kwh"] / 1000.0
    acts["eq_hab"] = acts["water_m3"] / L
    acts["raw_value"] = acts["water_m3"] * A["water_value_mad_m3"] + acts["kwh"] * A["energy_value_mad_kwh"]
    acts["utility"] = acts["raw_value"] * (0.5 + acts["priority"])
    acts["roi"] = acts["utility"] / acts["cost_mad"]
    acts = acts[(acts["cost_mad"] > 0) & np.isfinite(acts["cost_mad"])].reset_index(drop=True)
    return acts


# ------------------------------------------------------------------ optimisation
def _solve(utility, cost, comm_idx, is_irrig, budget, re_mask=None, re_share=0.0, time_limit=5.0):
    """Programme linéaire en nombres entiers. Retourne un masque booléen, ou None si infaisable."""
    n = len(utility)
    if n == 0:
        return np.zeros(0, bool)
    cost = np.asarray(cost, float)
    A_rows = [csr_matrix(cost[None, :])]
    ub = [float(budget)]
    # au plus une action d'irrigation par commune
    irr = np.where(is_irrig)[0]
    if len(irr):
        s = pd.Series(irr, index=comm_idx[irr])
        r_idx, c_idx = [], []
        for k, (_, members) in enumerate(s.groupby(level=0)):
            for j in members.to_numpy():
                r_idx.append(k)
                c_idx.append(j)
        K = (max(r_idx) + 1) if r_idx else 0
        if K:
            A_rows.append(coo_matrix((np.ones(len(r_idx)), (r_idx, c_idx)), shape=(K, n)).tocsr())
            ub += [1.0] * K
    # part minimale du budget consacrée aux actions qui produisent de l'énergie renouvelable
    if re_share > 0 and re_mask is not None and re_mask.any():
        A_rows.append(csr_matrix((-cost * re_mask)[None, :]))
        ub.append(-float(re_share) * float(budget))
    A = vstack(A_rows).tocsr()
    res = milp(c=-np.asarray(utility, float),
               constraints=LinearConstraint(A, -np.inf, np.asarray(ub)),
               integrality=np.ones(n), bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "mip_rel_gap": 0.005, "disp": False})
    if res.x is None:
        return None
    return res.x > 0.5


def _arrays(acts: pd.DataFrame):
    comm_idx = pd.factorize(acts["code"])[0]
    return comm_idx, acts["family"].eq("irrigation").to_numpy(), (acts["kwh"] > 0).to_numpy()


def _solve_with_fallback(util, cost, ci, irr, re, budget, re_share, time_limit=5.0):
    x = _solve(util, cost, ci, irr, budget, re, re_share, time_limit)
    relaxed = False
    if x is None and re_share > 0:
        x, relaxed = _solve(util, cost, ci, irr, budget, None, 0.0, time_limit), True
    if x is None:
        x = np.zeros(len(util), bool)
    return x, relaxed


def optimise(acts: pd.DataFrame, budget_mad: float, min_re_share: float = 0.0) -> pd.DataFrame:
    """Sélection optimale d'actions pour un budget (MAD).

    `min_re_share` : part minimale du budget dépensée en actions productrices d'énergie renouvelable.
    Si cette exigence est infaisable, elle est relâchée et `result.attrs["relaxed"]` vaut True.
    """
    if acts.empty:
        return acts
    ci, irr, re = _arrays(acts)
    x, relaxed = _solve_with_fallback(acts["utility"].to_numpy(), acts["cost_mad"].to_numpy(),
                                      ci, irr, re, budget_mad, min_re_share)
    sel = acts[x].copy()
    sel.attrs["relaxed"] = relaxed
    return sel


def totals(sel: pd.DataFrame) -> dict:
    if sel is None or sel.empty:
        return dict(n_actions=0, n_communes=0, cost_mad=0.0, water_m3=0.0, kwh=0.0, co2_t=0.0, eq_hab=0.0, utility=0.0)
    return dict(n_actions=len(sel), n_communes=sel["code"].nunique(), cost_mad=sel["cost_mad"].sum(),
                water_m3=sel["water_m3"].sum(), kwh=sel["kwh"].sum(), co2_t=sel["co2_t"].sum(),
                eq_hab=sel["eq_hab"].sum(), utility=sel["utility"].sum())


def frontier(acts: pd.DataFrame, budgets, min_re_share: float = 0.0) -> pd.DataFrame:
    rows = []
    for b in budgets:
        t = totals(optimise(acts, b, min_re_share))
        t["budget_mad"] = b
        rows.append(t)
    return pd.DataFrame(rows)


def robust_selection(acts: pd.DataFrame, table: pd.DataFrame, renew: pd.DataFrame, draws: np.ndarray, budget_mad: float,
                     min_re_share: float = 0.0, n_draws=60, overrides=None, seed=1) -> pd.Series:
    """Part des scénarios dans lesquels chaque action est retenue.

    Chaque scénario tire : des pondérations de priorité (Dirichlet) et chaque paramètre incertain dans sa plage documentée.
    """
    if acts.empty:
        return pd.Series(dtype=float)
    rng = np.random.default_rng(seed)
    ci, irr, re = _arrays(acts)
    pos = pd.Series(np.arange(len(table)), index=table["code"].to_numpy())
    row_pos = pos.loc[acts["code"]].to_numpy()
    freq = np.zeros(len(acts))
    # Les paramètres incertains sont tirés dans leur plage documentée (loi triangulaire : bas, central, haut).
    # Coût et valeur sont recalculés à partir des paramètres, jamais perturbés au hasard.
    keys = [k for k, v in ASSUMPTIONS.items() if k != "coverage" and v["high"] > v["low"]]
    for i in range(n_draws):
        prio = draws[row_pos, i % draws.shape[1]]
        ov = {}
        for k in keys:
            a_ = ASSUMPTIONS[k]
            f = (overrides[k] / a_["value"]) if overrides and k in overrides and a_["value"] else 1.0   # plage recentrée sur la valeur choisie
            ov[k] = rng.triangular(a_["low"] * f, a_["value"] * f, a_["high"] * f)
        a2 = build_actions(table, renew, {**(overrides or {}), **ov})
        a2 = a2.set_index(["code", "action"]).reindex(pd.MultiIndex.from_frame(acts[["code", "action"]]))
        cost = a2["cost_mad"].to_numpy()
        util = a2["raw_value"].to_numpy() * (0.5 + prio)
        ok = np.isfinite(cost) & np.isfinite(util)
        cost = np.where(ok, cost, 1e18)
        util = np.where(ok, util, 0.0)
        x, _ = _solve_with_fallback(util, cost, ci, irr, re, budget_mad, min_re_share, time_limit=2.0)
        freq += x
    return pd.Series(freq / n_draws, index=acts.index)
