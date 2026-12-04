"""Tests du pipeline sur le jeu synthétique. Lancer : python -m pytest tests -q"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["CLARITY_MODE"] = "demo"

import numpy as np
import pandas as pd
import pytest

from clarity import communes as C
from clarity import decision as D
from clarity import forecast as F
from clarity import indicators as I
from clarity import pipeline as P
from clarity import renewables as R
from clarity import report as Rp
from clarity.sources import hcp as H
from clarity.sources import openmeteo as om


@pytest.fixture(scope="module")
def out():
    return P.build_outputs(P.load_inputs("demo"))


def test_communes_valid():
    g = C.demo_communes()
    assert len(g) == 20 and g.geometry.is_valid.all() and not g.geometry.is_empty.any()


def test_name_normalisation():
    assert C.norm_name("Al Hoceïma") == C.norm_name("al-hoceima") == "alhoceima"


def test_wind_capacity_factor_monotone_and_bounded():
    cf = R.wind_capacity_factor([2, 5, 8, 11])
    assert (cf >= 0).all() and (cf <= 1).all() and (np.diff(cf) > 0).all()


def test_pump_energy_physical():
    A = {"pump_head_m": 60.0, "pump_efficiency": 0.45}
    assert R.pump_kwh_per_m3(A) == pytest.approx(1000 * 9.81 * 60 / 3.6e6 / 0.45, rel=1e-9)


def test_indicators_standardised(out):
    p = out["panel"]
    assert abs(p["spi3"].mean()) < 0.2 and 0.7 < p["spi3"].std() < 1.3
    assert p["stress01"].between(0, 1).all()


def test_no_leakage_reference_period():
    """Un choc extrême après la période de référence ne doit pas changer les indices passés."""
    g = C.demo_communes()
    from clarity.sources.synthetic import synth_climate
    panel = synth_climate(g)
    t1 = pd.Timestamp("2015-12-01")
    a = I.compute_indicators(panel, ref_end=t1)
    p2 = panel.copy()
    p2.loc[p2["date"] > t1, "precip"] = p2.loc[p2["date"] > t1, "precip"] * 5
    b = I.compute_indicators(p2, ref_end=t1)
    early = a["date"] <= t1
    # SPI-1 d'avant t1 identique : seule la référence compte, pas le futur
    assert np.allclose(a.loc[early, "spi1"].fillna(0), b.loc[early, "spi1"].fillna(0))


def test_forecast_beats_persistence_and_intervals_calibrated(out):
    m = out["metrics"]
    assert len(m) == 3
    assert (m["gain_vs_persistance"] > 0).all()
    assert m["couverture_80"].between(0.7, 0.9).all()


def test_forecast_shape(out):
    fc = out["forecast"]
    assert len(fc) == 3 * len(out["communes"])
    assert (fc["q10"] <= fc["q50"]).all() and (fc["q50"] <= fc["q90"]).all()


def test_priority_and_robustness(out):
    r = out["rank"]
    assert r["p_top"].between(0, 1).all() and (r["rank_p10"] <= r["rank_p90"]).all()
    assert abs(sum(out["weights"].values()) - 1) < 1e-9


def test_optimiser_respects_budget_and_one_irrigation_action(out):
    a = out["actions"]
    for budget in (5e6, 20e6, 60e6):
        sel = D.optimise(a, budget, 0.3)
        assert sel["cost_mad"].sum() <= budget + 1e-6
        irr = sel[sel["family"] == "irrigation"]
        assert not irr["code"].duplicated().any()


def test_optimiser_monotone_in_budget(out):
    a = out["actions"]
    u = [D.totals(D.optimise(a, b))["utility"] for b in (5e6, 20e6, 60e6)]
    assert u[0] <= u[1] + 1e-6 <= u[2] + 2e-6


def test_renewable_share_constraint(out):
    a = out["actions"]
    sel = D.optimise(a, 20e6, 0.4)
    if not sel.attrs.get("relaxed"):
        assert sel.loc[sel["kwh"] > 0, "cost_mad"].sum() >= 0.4 * 20e6 - 1e-6


def test_robust_selection_in_unit_interval(out):
    a = out["actions"]
    sel = D.optimise(a, 20e6, 0.3)
    f = D.robust_selection(a, out["table"], out["renew"], out["draws"], 20e6, 0.3, n_draws=10)
    assert f.between(0, 1).all() and len(f) == len(a)


def test_hcp_reconcile_by_name_and_percent():
    g = C.demo_communes()
    raw = pd.DataFrame({"code": ["X1", "X2"], "name_fr": ["Tetouan", "AL-HOCEIMA"],
                        "population": [380000, 56000], "poverty_rate": [12, 20]})
    raw.to_csv("/tmp/claude-0/_hcp_test.csv", index=False)
    h = H.load_hcp("/tmp/claude-0/_hcp_test.csv")
    assert h["poverty_rate"].max() <= 1.0
    r, rep = H.reconcile(g.rename(columns={"name_fr": "name_fr"}), h)
    assert rep["matched"] == 2 and rep["matched_by_name"] == 2


def test_openmeteo_aggregation():
    days = pd.date_range("2020-01-01", "2020-02-29")
    hrs = pd.date_range("2020-01-01", "2020-02-29 23:00", freq="h")
    rng = np.random.default_rng(0)
    pr = rng.gamma(1, 3, len(days))
    p = {"daily": {"time": [d.strftime("%Y-%m-%d") for d in days],
                   "temperature_2m_mean": list(rng.normal(12, 2, len(days))),
                   "temperature_2m_max": list(rng.normal(17, 2, len(days))),
                   "precipitation_sum": list(pr),
                   "et0_fao_evapotranspiration": list(rng.uniform(.5, 2, len(days))),
                   "shortwave_radiation_sum": list(rng.uniform(5, 12, len(days)))},
         "hourly": {"time": [h.strftime("%Y-%m-%dT%H:%M") for h in hrs],
                    "wind_speed_100m": list(rng.uniform(2, 10, len(hrs))),
                    "soil_moisture_0_to_7cm": list(rng.uniform(.2, .4, len(hrs)))}}
    m = om.monthly_from_payload(p)
    assert len(m) == 2 and m.loc[0, "precip"] == pytest.approx(pr[:31].sum())


def test_report_html(out):
    code = out["table"]["code"].iloc[0]
    h = Rp.fiche_html(code, out)
    assert "Note de décision" in h and "DÉMONSTRATION" in h and "<svg" in h


def test_pipeline_rejects_short_history():
    inp = P.load_inputs("demo")
    inp["climate"] = inp["climate"][inp["climate"]["date"] >= "2020-01-01"]
    with pytest.raises(P.MissingData):
        P.build_outputs(inp)


def test_stress_is_probability():
    from clarity.indicators import stress_from_z
    from scipy.stats import norm
    assert stress_from_z(0.0) == pytest.approx(0.5)
    assert stress_from_z(-1.0) == pytest.approx(norm.cdf(1.0))


def test_fao56_need_and_effective_rain():
    from clarity import agro
    assert agro.effective_rain_mm(100.0) == pytest.approx(100 * (125 - 20) / 125)
    assert agro.effective_rain_mm(300.0) == pytest.approx(155.0)
    s = agro.allocate_irrigated_ha(pd.Series([100.0, 50.0, 10.0]), None, 120.0)
    assert s.sum() == pytest.approx(120.0, abs=2) and (s <= [100, 50, 10]).all()


def test_drip_saving_derived_and_weights_equal():
    from clarity.config import assumption_values
    A = assumption_values()
    assert A["drip_water_saving"] == pytest.approx(1 - 0.60 / 0.90)
    assert sum(D.GROUP_WEIGHT.values()) == pytest.approx(1.0)


def test_editable_parameters_change_actions(out):
    t, r = out["table"], out["renew"]
    base = D.build_actions(t, r)
    if base.empty or "et0_m1" not in t.columns:
        pytest.skip("pas d'action d'irrigation dans ce jeu")
    hi = D.build_actions(t, r, {"kc_annual": 0.9})
    m = base.merge(hi, on=["code", "action"], suffixes=("", "_hi"))
    m = m[m["action"] == "drip"]
    assert (m["water_m3_hi"] >= m["water_m3"] - 1e-9).all() and (m["water_m3_hi"] > m["water_m3"]).any()
