"""Note de décision d'une page par commune (HTML autonome, imprimable en PDF depuis le navigateur)."""
import html

import numpy as np
import pandas as pd

from clarity.config import assumption_values, ASSUMPTIONS
from clarity.decision import ACTIONS, CRITERIA


def _n(x, d=0):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n.d."
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def _f(x, d=2, sign=False):
    """Nombre à virgule décimale française."""
    if round(x, d) == 0:
        x = 0.0                       # évite « -0,00 »
    return f"{x:{'+' if sign and x != 0 else ''}.{d}f}".replace(".", ",")


def _pct(x, d=0):
    return "n.d." if x is None or not np.isfinite(x) else f"{100 * x:.{d}f} %".replace(".", ",")


def _svg(hist: pd.Series, fc: pd.DataFrame, w=560, h=130) -> str:
    vals = list(hist.dropna().to_numpy(float))
    if len(vals) < 3:
        return ""
    n = len(vals)
    ext = vals + (list(fc["q10"]) + list(fc["q90"]) if len(fc) else [])
    lo, hi = min(ext + [0]), max(ext + [0])
    span = (hi - lo) or 1.0
    total = n + (len(fc) if len(fc) else 0)
    X = lambda i: 10 + i * (w - 20) / max(total - 1, 1)
    Y = lambda v: h - 12 - (v - lo) / span * (h - 24)
    pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
    s = [f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">',
         f'<line x1="10" x2="{w - 10}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="#999" stroke-dasharray="3,3"/>',
         f'<polyline points="{pts}" fill="none" stroke="#1B63C8" stroke-width="2"/>']
    if len(fc):
        xs = [n - 1 + k for k in range(len(fc) + 1)]
        up = [vals[-1]] + list(fc["q90"])
        dn = [vals[-1]] + list(fc["q10"])
        md = [vals[-1]] + list(fc["q50"])
        poly = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in zip(xs, up)) + " " + \
               " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in zip(xs[::-1], dn[::-1]))
        s.append(f'<polygon points="{poly}" fill="rgba(245,138,46,0.25)" stroke="none"/>')
        s.append('<polyline points="' + " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in zip(xs, md)) +
                 '" fill="none" stroke="#F58A2E" stroke-width="2" stroke-dasharray="5,3"/>')
    s.append("</svg>")
    return "".join(s)


def fiche_html(code: str, out: dict, selected: pd.DataFrame = None, overrides=None, budget_mad=None) -> str:
    A = assumption_values(overrides)
    t = out["table"].set_index("code")
    r = t.loc[code]
    rk = out["rank"].set_index("code").loc[code]
    fc = out["forecast"][out["forecast"]["code"] == code].sort_values("horizon")
    hist = out["panel"][out["panel"]["code"] == code].sort_values("date").tail(36)["sm_z"]
    esc = html.escape
    last = pd.Timestamp(out["meta"]["last_date"])

    demo = ""
    if out["mode"] == "demo":
        demo = ('<div class="warn">DONNÉES DE DÉMONSTRATION SYNTHÉTIQUES : cette note illustre le format, '
                'elle ne décrit pas la réalité de la commune.</div>')

    # facteurs qui augmentent / réduisent la priorité : écart au rang médian (0,5) × poids du critère
    w = out["weights"]
    norm = out["norm"].loc[out["table"].index[out["table"]["code"] == code][0]]
    dev = {c: w[c] * (float(norm[c]) - 0.5) for c in out["avail"] if pd.notna(norm[c])}
    up = sorted((c for c in dev if dev[c] > 0), key=lambda c: -dev[c])[:3]
    down = sorted((c for c in dev if dev[c] < 0), key=lambda c: dev[c])[:3]

    def _li(c):
        return (f"<li><b>{esc(CRITERIA[c][1])}</b> ({esc(CRITERIA[c][0])}) : rang percentile "
                f"{_pct(float(norm[c]))} parmi les communes</li>")
    grp = {}
    for c in out["avail"]:
        if pd.notna(norm[c]):
            grp.setdefault(CRITERIA[c][0], []).append(float(norm[c]))
    grp_txt = " · ".join(f"{g} : {_pct(float(np.mean(v)))}" for g, v in grp.items())
    why = (f"<p class='small'>Rang percentile moyen par composante du risque (100 % = parmi les plus élevés de la région) : {grp_txt}.</p>"
           f"<p><b>Ce qui augmente la priorité</b></p><ul>{''.join(_li(c) for c in up) or '<li>Aucun facteur marquant</li>'}</ul>"
           f"<p><b>Ce qui la réduit</b></p><ul>{''.join(_li(c) for c in down) or '<li>Aucun facteur marquant</li>'}</ul>")

    rows = [
        ("Classe de priorité", f"{esc(str(r['priority_class']))} (score {_f(r['priority'])})"),
        ("Rang parmi les communes", f"{rk['rank_median']:.0f} en médiane, intervalle {rk['rank_p10']:.0f}-{rk['rank_p90']:.0f} sous pondérations aléatoires (1 = la plus prioritaire)"),
        ("Stabilité", f"parmi les {int(out['rank'].attrs.get('top_k', 0)) or 'meilleurs'} premiers dans {_pct(float(rk['p_top']))} des scénarios"),
        ("Stress hydrique récent (0-1)", _n(float(r["stress_recent"]), 2)),
        ("Stress hydrique prévu 1-3 mois (0-1)", _n(float(r["stress_forecast"]), 2)),
        ("Aridité structurelle (0-1)", _n(float(r["aridity"]), 2)),
        ("Population", _n(r.get("pop"))),
        ("Surfaces irriguées (ha)", _n(r.get("irrigated_ha"))),
        ("Ménages sans eau courante", _pct(r.get("no_piped_water"))),
        ("Potentiel solaire (kWh/kWc/an)", _n(float(r["pv_kwh_kwc_year"]))),
        ("Potentiel éolien (facteur de charge)", _pct(float(r["wind_cf"]))),
    ]
    extra = [
        ("Risque d'incendie (0-1, relatif)", r.get("fire_risk"), lambda v: _n(float(v), 2)),
        ("Dégradation des ressources (0-1, relatif)", r.get("degradation_risk"), lambda v: _n(float(v), 2)),
        ("Part de population rurale (HCP)", r.get("rural_share"), lambda v: _pct(float(v))),
        ("Chômage (HCP, définition du recensement)", r.get("taux_chomage"), lambda v: f"{_f(float(v), 1)} %"),
        ("Analphabétisme, 15 ans et plus (HCP)", r.get("analphabetisme_15p"), lambda v: f"{_f(float(v), 1)} %"),
        ("Distance au barrage ou à la retenue le plus proche (OSM)", r.get("dist_water_storage_km"), lambda v: f"{_f(float(v), 1)} km"),
        ("Routes principales (km par km², OSM)", r.get("road_km_per_km2"), lambda v: _n(float(v), 2)),
    ]
    rows += [(a, f(v)) for a, v, f in extra if v is not None and pd.notna(v)]
    sit = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows)

    ftab = "".join(
        f"<tr><td>+{int(x.horizon)} mois ({pd.Timestamp(x.target_date):%m/%Y})</td><td>{_f(x.q50, 2, True)}</td>"
        f"<td>{_f(x.q10, 2, True)} à {_f(x.q90, 2, True)}</td><td>{_f(x.stress_fc)}</td></tr>" for x in fc.itertuples())
    m = out["metrics"]
    skill = ""
    if len(m):
        s1 = m.iloc[0]
        skill = (f"<p class='small'>Fiabilité du modèle à +1 mois sur la période de test : erreur "
                 f"{_pct(s1['gain_vs_persistance'])} plus faible que la persistance et "
                 f"{_pct(s1['gain_vs_climatologie'])} plus faible que la climatologie. "
                 f"Au-delà d'un mois, le gain sur la climatologie est généralement faible : lire l'intervalle, pas seulement la médiane.</p>")

    if selected is not None and len(selected) and (selected["code"] == code).any():
        s = selected[selected["code"] == code]
        lead = f"<p>Actions retenues dans le portefeuille optimisé (budget {_n((budget_mad or 0) / 1e6, 1)} MMAD) :</p>"
    else:
        acts = out["actions"]
        s = acts[acts["code"] == code].sort_values("roi", ascending=False).head(3) if len(acts) else acts
        lead = ("<p>Cette commune n'est pas retenue dans le portefeuille courant (ou aucun arbitrage n'a été lancé). "
                "Meilleures actions par rendement :</p>")
    best = s.sort_values("roi", ascending=False).iloc[0] if len(s) and "roi" in s.columns else None
    cls = str(r["priority_class"])
    high = cls in ("Élevée", "Très élevée")
    if best is not None:
        gains = []
        if best["water_m3"] > 0:
            gains.append(f"{_n(best['water_m3'])} m³/an d'eau économisée")
        if best["kwh"] > 0:
            gains.append(f"{_n(best['kwh'])} kWh/an d'énergie solaire")
        act = (f"action la plus rentable : <b>{esc(ACTIONS.get(best['action'], best['action']))}</b> "
               f"({_n(best['cost_mad'] / 1e6, 2)} MMAD ; {' ; '.join(gains)})")
    else:
        act = "aucune action chiffrable avec les données actuelles"
    if high:
        brief = f"Priorité <b>{esc(cls.lower())}</b> : intervention à envisager en premier, {act}. À valider avec les services compétents."
    else:
        brief = f"Priorité <b>{esc(cls.lower())}</b> : suivi courant, pas d'urgence relative dans la région ; {act}."
    stab = float(rk["p_top"])
    brief += (" Ce classement est stable face au choix des pondérations." if stab >= 0.6 else
              " Ce classement dépend du choix des pondérations : à confirmer sur le terrain." if high else "")
    urban = pd.notna(r.get("rural_share")) and float(r["rural_share"]) < 0.20
    atab = "".join(
        f"<tr><td>{esc(ACTIONS.get(x.action, x.action))}</td><td>{_n(x.cost_mad / 1e6, 2)}</td><td>{_n(x.water_m3)}</td>"
        f"<td>{_n(x.kwh)}</td><td>{_n(x.co2_t, 1)}</td>"
        f"<td>{_pct(float(x.robust)) if hasattr(x, 'robust') and pd.notna(getattr(x, 'robust', np.nan)) else 'n.d.'}</td></tr>"
        for x in s.itertuples()) or "<tr><td colspan='6'>Aucune action calculable (données HCP manquantes).</td></tr>"

    ass = "".join(
        f"<li>{esc(v['label'])} : {_n(A[k], 2 if abs(A[k]) < 10 else 0)} {esc(v['unit'])} "
        f"<small>({esc(v['status'])} - {esc(v['source'])})</small></li>"
        for k, v in ASSUMPTIONS.items())
    limits = ["Le stress hydrique est <b>climatique</b> (pluie, évapotranspiration, humidité du sol) : il ne mesure ni le remplissage "
              "des barrages ni les nappes, dont les données ne sont pas ouvertes.",
              "Les surfaces irriguées par commune sont une <b>estimation</b> : le total régional (HCP) est réparti selon les cultures vues "
              "par satellite et leur verdeur estivale.",
              "Les paramètres au statut « à valider » sont des valeurs typiques de la littérature, testées dans leur plage : "
              "les actions chiffrées sont des <b>scénarios indicatifs</b>, à confirmer avec l'ORMVA, l'agence de bassin et l'ONEE."]
    if urban:
        limits.append("Zone essentiellement urbaine : la baisse de végétation (NDVI) y reflète surtout l'urbanisation, pas une dégradation "
                      "des ressources naturelles ; lire les indices de dégradation et d'incendie avec prudence.")
    lim = "".join(f"<li>{x}</li>" for x in limits)
    notes = "".join(f"<li>{esc(n)}</li>" for n in out.get("notes", []))

    return f"""<!doctype html><html lang="fr"><head><meta charset="utf-8">
<title>Note de décision - {esc(r['name_fr'])}</title>
<style>
html{{background:#fff}}
body{{font:14px/1.45 system-ui,Segoe UI,Roboto,sans-serif;color:#17283b;background:#fff;max-width:820px;margin:0 auto;padding:24px 18px}}
h1{{font-size:22px;margin:0}} h2{{font-size:15px;border-bottom:2px solid #1B63C8;padding-bottom:3px;margin-top:20px;color:#17407A}}
.sub{{color:#5b6e82;margin:2px 0 10px}} table{{border-collapse:collapse;width:100%}}
td,th{{border-bottom:1px solid #dde5ee;padding:5px 6px;text-align:left;vertical-align:top}} th{{background:#eef3f9}}
.warn{{background:#fff3cd;border:1px solid #e0b100;padding:8px 10px;border-radius:6px;margin:8px 0;font-weight:600}}
.brief{{background:#eef6ff;border-left:4px solid #1B63C8;padding:8px 10px;margin:8px 0}}
.small{{font-size:12px;color:#5b6e82}} ul{{margin:4px 0 4px 18px;padding:0}}
@media print{{body{{margin:0}}}}
</style></head><body>
<h1>Note de décision : {esc(r['name_fr'])}</h1>
<div class="sub">Province : {esc(str(r['province']))} · données jusqu'à {last:%m/%Y} · générée le {pd.Timestamp.now():%d/%m/%Y}</div>
{demo}
<div class="brief"><b>En bref.</b> {brief}</div>
<h2>1. Situation</h2><table>{sit}</table>
<h2>2. Pourquoi cette priorité</h2>{why}
<h2>3. Prévision de l'humidité du sol à 1-3 mois</h2>
<p class="small">Anomalie standardisée : négative = plus sec que la normale. Bande orange : intervalle à 80 % (prédiction conforme).</p>
{_svg(hist, fc)}
<table><tr><th>Horizon</th><th>Médiane</th><th>Intervalle à 80 %</th><th>Stress prévu (0-1)</th></tr>{ftab}</table>{skill}
<h2>4. Actions</h2>{lead}
<table><tr><th>Action</th><th>Coût (MMAD)</th><th>Eau économisée (m³/an)</th><th>Énergie renouvelable (kWh/an)</th><th>CO₂ évité (t/an)</th><th>Robustesse</th></tr>{atab}</table>
<h2>5. Hypothèses et limites</h2>
<ul>{lim}</ul>
<p class="small">Paramètres utilisés (valeur, statut et source) :</p>
<ul class="small">{ass}</ul>
{('<ul class="small">' + notes + '</ul>') if notes else ''}
<p class="small">Sources : climat ERA5-Land (ECMWF/Copernicus) et pluie CHIRPS, NDVI MODIS (NASA), feux NASA FIRMS, occupation du sol ESA WorldCover 2021 (via Google Earth Engine) ; barrages, rivières et routes © OpenStreetMap ; population, urbain/rural, activité et analphabétisme : HCP, RGPH 2024. Surfaces irriguées : total régional HCP (monographie 2020) réparti selon les cultures WorldCover et le NDVI estival ; besoin d'irrigation : méthode FAO-56. CLARITY, Datathon Data-Territoires 2026.</p>
</body></html>"""
