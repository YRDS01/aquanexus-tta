"""CLARITY : aide à la décision eau-énergie-climat pour la région Tanger-Tétouan-Al Hoceïma.

Lancement :  streamlit run app/app_clarity.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots
from streamlit_folium import st_folium

from clarity import db as DB
from clarity import decision as D
from clarity import pipeline as P
from clarity import report as Rp
from clarity.config import ASSUMPTIONS, PATHS, assumption_values

st.set_page_config(page_title="CLARITY | TTA", page_icon="🌍", layout="wide", initial_sidebar_state="auto")

PAGES = ["Tableau de bord", "Prévisions", "Nexus eau-énergie", "Arbitrage",
         "Priorités et robustesse", "Fiche de décision", "Méthode et données"]
ICONS = {"Tableau de bord": "🏠", "Prévisions": "📈", "Nexus eau-énergie": "💧", "Arbitrage": "⚖️",
         "Priorités et robustesse": "🎯", "Fiche de décision": "📄", "Méthode et données": "🔬"}
PAL = ["#2EB85C", "#A3C93A", "#F5C242", "#F58A2E", "#E04A3A"]   # vert -> rouge
CLASS_NAMES = ["Très faible", "Faible", "Modérée", "Élevée", "Très élevée"]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: Inter, sans-serif; }
.stApp { background:#07182B; }
[data-testid="stHeader"] { background:transparent; height:0; pointer-events:none; }
[data-testid="stHeader"] * { pointer-events:none; }
[data-testid="stToolbar"], #MainMenu, footer { display:none; }
.block-container { padding:0.5rem 1.2rem 1rem 1.2rem; max-width:100%; }
[data-testid="stSidebar"] { background:#091D33; border-right:1px solid #1B3A5C; }
div[data-testid="stSidebar"] div[data-testid="stRadio"] label { padding:8px 12px; border-radius:7px; width:100%; margin:1px 0; }
div[data-testid="stSidebar"] div[data-testid="stRadio"] label > div:first-child { display:none; }
div[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) { background:#17407A; }
div[data-testid="stVerticalBlockBorderWrapper"] { background:#0D2540; border:1px solid #1B3A5C !important; border-radius:12px; }
.topbar { display:flex; align-items:center; gap:18px; padding:4px 4px 10px 4px; border-bottom:1px solid #1B3A5C; margin-bottom:10px; }
.brand { font-size:26px; font-weight:800; letter-spacing:2px; color:#fff; line-height:1; }
.brand small { display:block; font-size:11px; font-weight:400; letter-spacing:0; color:#8FA6BF; margin-top:3px; }
.tag { color:#A9BED3; font-style:italic; flex:1; border-left:1px solid #1B3A5C; padding-left:18px; }
.pill { background:#0D2540; border:1px solid #1B3A5C; border-radius:8px; padding:6px 12px; font-size:13px; }
.demo { background:#4A2E08; border:1px solid #C98A1E; color:#FFD58A; padding:8px 12px; border-radius:8px; margin-bottom:10px; font-weight:600; font-size:13px; }
.note { background:#0A2A44; border:1px solid #1F5A8A; color:#BFDDF5; padding:8px 12px; border-radius:8px; margin:6px 0; font-size:13px; }
.ptitle { font-size:16px; font-weight:700; color:#fff; margin-bottom:4px; }
.psub { color:#8FA6BF; font-size:12px; font-weight:400; margin-left:6px; }
.card { background:#0A1F36; border:1px solid #1B3A5C; border-radius:10px; padding:10px 12px; height:100%; }
.card .l { font-size:12px; color:#9DB4CB; }
.card .v { font-size:22px; font-weight:800; color:#fff; line-height:1.2; }
.card .s { font-size:12px; color:#9DB4CB; }
.muted { color:#8FA6BF; font-size:12px; }
button[data-baseweb="tab"] { padding:4px 14px; }

/* ---------- adaptatif : tablette (<=1024px) et téléphone (<=640px) ---------- */
.topbar { flex-wrap:wrap; }
.st-key-mobile_menu { display:none; }
.tag { min-width:200px; }
.card .v { overflow-wrap:anywhere; }
[data-testid="stDataFrame"], [data-testid="stTable"] { max-width:100%; overflow-x:auto; }
.js-plotly-plot, .plotly, .stPlotlyChart { max-width:100% !important; }
iframe { max-width:100%; }
@media (max-width:1024px) {
  .block-container { padding:0.5rem 0.8rem 1rem 0.8rem; }
  [data-testid="stHorizontalBlock"] { flex-wrap:wrap !important; gap:0.6rem !important; }
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
  [data-testid="stHorizontalBlock"] > div[class*="column"] { flex:1 1 calc(50% - 0.6rem) !important; min-width:calc(50% - 0.6rem) !important; }
  .brand { font-size:22px; }
}
@media (max-width:1024px) {
  [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"],
  [data-testid="stExpandSidebarButton"] { pointer-events:auto !important; display:flex !important; visibility:visible !important; opacity:1 !important; z-index:999990; }
  [data-testid="stSidebarCollapsedControl"] button, [data-testid="collapsedControl"] button,
  [data-testid="stExpandSidebarButton"] { background:#17407A !important; color:#fff !important; border-radius:8px; }
  [data-testid="stSidebarCollapseButton"] button { color:#fff !important; }
  .st-key-mobile_menu { display:block !important; }
}
@media (max-width:640px) {
  .block-container { padding:0.4rem 0.5rem 1rem 0.5rem; }
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
  [data-testid="stHorizontalBlock"] > div[class*="column"] { flex:1 1 100% !important; min-width:100% !important; }
  .tag { display:none; }
  .topbar { gap:8px; }
  .brand { font-size:20px; letter-spacing:1px; }
  .pill { font-size:12px; padding:4px 8px; }
  .card .v { font-size:19px; }
  .ptitle { font-size:15px; }
  .psub { display:block; margin-left:0; }
  .note, .demo { font-size:12px; }
  button[data-baseweb="tab"] { padding:4px 8px; font-size:13px; }
  iframe[title*="folium"] { height:340px !important; }
}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ utilitaires
def n0(x):
    return "n.d." if x is None or not np.isfinite(x) else f"{x:,.0f}".replace(",", " ")


def n1(x, d=1):
    return "n.d." if x is None or not np.isfinite(x) else f"{x:,.{d}f}".replace(",", " ")


def card(label, value, note=""):
    return f'<div class="card"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{note}</div></div>'


def title(icon, text, sub=""):
    s = f'<span class="psub">{sub}</span>' if sub else ""
    st.markdown(f'<div class="ptitle">{icon} {text}{s}</div>', unsafe_allow_html=True)


def show_df(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def style_fig(fig, h=300):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="#0D2540",
                      plot_bgcolor="#0D2540", font=dict(color="#E6EEF7", family="Inter", size=12),
                      legend=dict(orientation="h", yanchor="bottom", y=-0.3, x=0), autosize=True)
    fig.update_xaxes(showgrid=False, color="#8FA6BF")
    fig.update_yaxes(gridcolor="#1B3A5C", color="#8FA6BF", zeroline=False)
    return fig


def plot(fig):
    st.plotly_chart(fig, config={"displayModeBar": False, "responsive": True}, use_container_width=True)


# ------------------------------------------------------------------ données
@st.cache_resource(show_spinner="Calcul des indicateurs, prévisions et priorités (première ouverture, quelques instants)…")
def load_outputs():
    return P.get_outputs()


try:
    OUT = load_outputs()
except P.MissingData as e:
    st.error("Données d'entrée manquantes")
    st.code(str(e))
    st.stop()

TABLE = OUT["table"]
T = TABLE.set_index("code")  # accès par code ; la table complète reste dans TABLE
NAME = dict(zip(TABLE["code"], TABLE["name_fr"]))
MODE_DEMO = OUT["mode"] == "demo"

# clic sur la carte : appliqué avant la création des widgets
if "pending_code" in st.session_state:
    st.session_state["code"] = st.session_state.pop("pending_code")
if "code" not in st.session_state or st.session_state["code"] not in NAME:
    st.session_state["code"] = TABLE.sort_values("priority", ascending=False)["code"].iloc[0]
if "page" not in st.session_state:
    st.session_state["page"] = PAGES[0]

with st.sidebar:
    st.markdown('<div class="brand" style="padding:6px 0 10px 4px">🌍 CLARITY<small>Eau · Énergie · Climat</small></div>',
                unsafe_allow_html=True)
    st.radio("Navigation", PAGES, key="page", format_func=lambda p: f"{ICONS[p]}   {p}", label_visibility="collapsed")
    st.markdown("---")
    st.selectbox("Commune", sorted(NAME, key=lambda c: NAME[c]), key="code", format_func=lambda c: NAME[c])
    st.caption("Région : Tanger-Tétouan-Al Hoceïma")
    st.markdown("---")
    if st.button("Recalculer toutes les données"):
        with st.spinner("Recalcul complet…"):
            st.cache_resource.clear()
            P.get_outputs(force=True)
        st.rerun()
    last = pd.Timestamp(OUT["meta"]["last_date"])
    st.caption(f"Dernière observation : {last:%m/%Y}")

# menu intégré à la page (téléphone / tablette) : le panneau latéral est replié sur petit écran
def _sync_menu():
    st.session_state["page"] = st.session_state["page_m"]
    st.session_state["code"] = st.session_state["code_m"]


st.session_state["page_m"] = st.session_state["page"]
st.session_state["code_m"] = st.session_state["code"]
with st.container(key="mobile_menu"):
    with st.expander("☰ Menu : page et commune"):
        st.selectbox("Page", PAGES, key="page_m", on_change=_sync_menu, format_func=lambda p: f"{ICONS[p]}  {p}")
        st.selectbox("Commune", sorted(NAME, key=lambda c: NAME[c]), key="code_m", on_change=_sync_menu,
                     format_func=lambda c: NAME[c])

PAGE = st.session_state["page"]
CODE = st.session_state["code"]
ROW = T.loc[CODE]

st.markdown(f"""
<div class="topbar">
  <div class="brand">CLARITY<small>Climate Risk &amp; Impact Intelligence for Territories</small></div>
  <div class="tag">Anticiper le stress hydrique, orienter les investissements, y compris renouvelables.</div>
  <div class="pill">📍 Tanger-Tétouan-Al Hoceïma</div>
  <div class="pill">📅 données jusqu'à {last:%m/%Y}</div>
</div>""", unsafe_allow_html=True)
if MODE_DEMO:
    st.markdown('<div class="demo">MODE DÉMONSTRATION : données climatiques, HCP et géométries SYNTHÉTIQUES. '
                'Les chiffres illustrent le fonctionnement de l\'outil et ne décrivent pas la réalité.</div>',
                unsafe_allow_html=True)
for n in OUT["notes"]:
    st.markdown(f'<div class="note">{n}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ cartes et graphiques
METRICS = {
    "priority": ("Priorité (score)", True, 2),
    "stress_forecast": ("Stress prévu 1-3 mois", True, 2),
    "stress_recent": ("Stress récent (6 mois)", True, 2),
    "aridity": ("Aridité structurelle", True, 2),
    "fire_risk": ("Risque d'incendie (0-1)", True, 2),
    "degradation_risk": ("Dégradation des ressources (0-1)", True, 2),
    "pv_kwh_kwc_year": ("Potentiel solaire (kWh/kWc/an)", False, 0),
    "wind_cf": ("Potentiel éolien (facteur de charge)", False, 2),
}


def make_map(metric, sel_code):
    label, worse_high, dec = METRICS[metric]
    t = TABLE.copy()
    vals = t[metric].to_numpy(float)
    q = np.nanquantile(vals, [0.2, 0.4, 0.6, 0.8])
    cls = np.searchsorted(q, vals, side="right")
    pal = PAL if worse_high else PAL[::-1]
    t["color"] = [pal[c] if np.isfinite(v) else "#555555" for c, v in zip(cls, vals)]
    t["val_txt"] = [n1(v, dec) for v in vals]
    gdf = OUT["communes"][["code", "geometry"]].merge(t[["code", "name_fr", "province", "color", "val_txt"]], on="code")
    gdf["geometry"] = gdf.geometry.simplify(0.0008, preserve_topology=True)
    b = gdf.total_bounds
    m = folium.Map(location=[(b[1] + b[3]) / 2, (b[0] + b[2]) / 2], zoom_start=8, tiles=None, prefer_canvas=True)
    folium.TileLayer(tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                     attr="Tiles © Esri", name="Satellite").add_to(m)

    def style(f):
        p = f["properties"]
        sel = p["code"] == sel_code
        return {"fillColor": p["color"], "color": "#FFFFFF" if sel else "#E8F1FA",
                "weight": 3 if sel else 0.6, "fillOpacity": 0.85 if sel else 0.68}

    folium.GeoJson(json.loads(gdf.to_json()), style_function=style,
                   highlight_function=lambda f: {"weight": 2.5, "color": "#fff", "fillOpacity": 0.9},
                   tooltip=folium.GeoJsonTooltip(fields=["name_fr", "province", "val_txt"],
                                                 aliases=["Commune :", "Province :", label + " :"], sticky=True)).add_to(m)
    edges = [np.nanmin(vals)] + list(q) + [np.nanmax(vals)]
    rows = "".join(
        f'<div style="margin:2px 0"><span style="display:inline-block;width:14px;height:14px;background:{pal[i]};'
        f'margin-right:7px;vertical-align:middle;border-radius:2px"></span>{CLASS_NAMES[i]} : {n1(edges[i], dec)} – {n1(edges[i + 1], dec)}</div>'
        for i in range(5))
    m.get_root().html.add_child(folium.Element(
        '<div style="position:absolute;top:10px;right:10px;z-index:9999;background:rgba(0,0,0,.82);color:#fff;'
        'padding:8px 12px;border-radius:8px;font:12px Inter,sans-serif;border:1px solid #1B3A5C">'
        f'<b style="display:block;margin-bottom:4px">{label}</b>{rows}</div>'))
    m.fit_bounds([[b[1], b[0]], [b[3], b[2]]])
    return m


def fan_chart(code, months_back=36, h=260):
    ind = OUT["panel"]
    hist = ind[ind["code"] == code].sort_values("date").tail(months_back)
    fc = OUT["forecast"][OUT["forecast"]["code"] == code].sort_values("horizon")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["sm_z"], name="Observé", line=dict(color="#5AA9FF", width=2)))
    if len(fc):
        x0, y0 = hist["date"].iloc[-1], hist["sm_z"].iloc[-1]
        xs = [x0] + list(pd.to_datetime(fc["target_date"]))
        hi, lo, md = [y0] + list(fc["q90"]), [y0] + list(fc["q10"]), [y0] + list(fc["q50"])
        fig.add_trace(go.Scatter(x=xs + xs[::-1], y=hi + lo[::-1], fill="toself", fillcolor="rgba(245,138,46,0.28)",
                                 line=dict(width=0), name="Intervalle à 80 %", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=xs, y=md, name="Prévision (médiane)", mode="lines+markers",
                                 line=dict(color="#F58A2E", dash="dash")))
    fig.add_hline(y=0, line_color="#4F7FA8", line_dash="dot")
    fig.update_yaxes(title_text="Humidité du sol (z)")
    fig = style_fig(fig, h)
    if h < 300:  # petit format : légende compacte en haut, sans chevaucher les axes
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(size=10)),
                          margin=dict(l=10, r=10, t=34, b=10))
    return fig


def series_chart(code, kind, h=260):
    d = OUT["panel"]
    d = d[d["code"] == code].sort_values("date").tail(60)
    fig = go.Figure()
    if kind == "Précipitations (mm/mois)":
        fig.add_trace(go.Bar(x=d["date"], y=d["precip"], marker_color="#2F7DE1", name="Précipitations"))
        fig.update_yaxes(title_text="mm")
    elif kind == "SPI-3 (sécheresse)":
        fig.add_trace(go.Bar(x=d["date"], y=d["spi3"], marker_color=["#E04A3A" if v < 0 else "#2EB85C" for v in d["spi3"]], name="SPI-3"))
        fig.update_yaxes(title_text="SPI-3 (négatif = sec)")
    elif kind == "NDVI satellite (MODIS)":
        fig.add_trace(go.Scatter(x=d["date"], y=d["ndvi"], line=dict(color="#7FD88A"), name="NDVI"))
        fig.update_yaxes(title_text="NDVI (0-1)")
    elif kind == "Température moyenne mensuelle (°C)":
        fig.add_trace(go.Scatter(x=d["date"], y=d["tmean"], line=dict(color="#FF6B5E"), name="T moyenne"))
        fig.update_yaxes(title_text="°C (moyenne mensuelle de l'air à 2 m)")
    else:
        fig.add_trace(go.Scatter(x=d["date"], y=d["sm_z"], line=dict(color="#5AA9FF"), name="Humidité du sol (z)"))
        fig.update_yaxes(title_text="anomalie z")
    return style_fig(fig, h)


def best_action(code):
    a = OUT["actions"]
    if a is None or a.empty:
        return None
    a = a[a["code"] == code]
    return None if a.empty else a.sort_values("roi", ascending=False).iloc[0]


def go_to(page):
    st.session_state["page"] = page


# ------------------------------------------------------------------ PAGES
if PAGE == "Tableau de bord":
    pop = TABLE["pop"].sum() if TABLE["pop"].notna().any() else np.nan
    n_high = int(TABLE["priority_class"].isin(["Élevée", "Très élevée"]).sum())
    k = st.columns(4)
    k[0].markdown(card("Communes analysées", n0(len(TABLE)), f"{TABLE['province'].nunique()} provinces/préfectures"), unsafe_allow_html=True)
    k[1].markdown(card("Population couverte", n0(pop), "HCP" if np.isfinite(pop) else "HCP non renseigné"), unsafe_allow_html=True)
    k[2].markdown(card("Communes à priorité élevée", n0(n_high), "classes Élevée et Très élevée"), unsafe_allow_html=True)
    k[3].markdown(card("Stress prévu moyen (1-3 mois)", n1(TABLE["stress_forecast"].mean(), 2), "0,5 = situation normale"), unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([2.2, 1], gap="small")
    with left:
        with st.container(border=True):
            title("🗺️", "Vue territoriale", "cliquez sur une commune pour la sélectionner")
            metric = st.selectbox("Indicateur affiché", list(METRICS), format_func=lambda m: METRICS[m][0],
                                  label_visibility="collapsed")
            res = st_folium(make_map(metric, CODE), height=430, use_container_width=True,
                            returned_objects=["last_active_drawing"], key="carte")
            clic = ((res or {}).get("last_active_drawing") or {}).get("properties", {}).get("code")
            if clic and clic != st.session_state.get("dernier_clic"):
                st.session_state["dernier_clic"] = clic
                if clic != CODE and clic in NAME:
                    st.session_state["pending_code"] = clic
                    st.rerun()
    with right:
        with st.container(border=True):
            title("📍", f"{ROW['name_fr']}", ROW["province"])
            c = st.columns(2)
            c[0].markdown(card("Priorité", f"{ROW['priority']:.2f}", ROW["priority_class"]), unsafe_allow_html=True)
            c[1].markdown(card("Stress prévu", n1(ROW["stress_forecast"], 2), f"récent : {n1(ROW['stress_recent'], 2)}"), unsafe_allow_html=True)
            c = st.columns(2)
            c[0].markdown(card("Aridité", n1(ROW["aridity"], 2), "0 = humide, 1 = aride"), unsafe_allow_html=True)
            c[1].markdown(card("Potentiel solaire", n0(ROW["pv_kwh_kwc_year"]), "kWh/kWc/an"), unsafe_allow_html=True)
            if "fire_risk" in ROW.index and pd.notna(ROW.get("fire_risk")):
                c = st.columns(2)
                c[0].markdown(card("Risque d'incendie", n1(ROW["fire_risk"], 2), "0 = faible, 1 = fort (relatif)"), unsafe_allow_html=True)
                c[1].markdown(card("Dégradation", n1(ROW.get("degradation_risk"), 2), "0 = faible, 1 = forte (relatif)"), unsafe_allow_html=True)
            plot(fan_chart(CODE, 30, 220))
            ba = best_action(CODE)
            if ba is not None:
                def _line(x):
                    gains = [f"{n0(x['water_m3'])} m³/an d'eau économisée"] if x["water_m3"] > 0 else []
                    if x["kwh"] > 0:
                        gains.append(f"{n0(x['kwh'])} kWh/an d'énergie solaire")
                    return f"{D.ACTIONS[x['action']]} : coût {n1(x['cost_mad'] / 1e6, 2)} MMAD · " + " · ".join(gains)
                txt = f"<b>Action la plus rentable</b> : {_line(ba)}"
                acts = OUT["actions"]
                sol = acts[(acts["code"] == CODE) & (acts["kwh"] > 0)]
                if len(sol) and ba["kwh"] <= 0:
                    txt += f"<br><b>Meilleure action solaire</b> : {_line(sol.sort_values('roi', ascending=False).iloc[0])}"
                st.markdown(f'<div class="note">{txt}</div>', unsafe_allow_html=True)
            st.button("Ouvrir la note de décision", on_click=go_to, args=("Fiche de décision",))
    b1, b2 = st.columns([1.3, 1], gap="small")
    with b1:
        with st.container(border=True):
            title("📊", "Évolution climatique", f"commune de {ROW['name_fr']}")
            kinds = ["Humidité du sol (anomalie)", "Précipitations (mm/mois)", "SPI-3 (sécheresse)", "Température moyenne mensuelle (°C)"]
            if "ndvi" in OUT["panel"].columns and OUT["panel"]["ndvi"].notna().any():
                kinds.insert(3, "NDVI satellite (MODIS)")
            for tab, kind in zip(st.tabs(kinds), kinds):
                with tab:
                    plot(series_chart(CODE, kind, 240))
    with b2:
        with st.container(border=True):
            title("🎯", "Dix premières priorités", "stabilité = part des scénarios où la commune reste dans le haut du classement")
            rk = OUT["rank"].set_index("code")
            top = TABLE.sort_values("priority", ascending=False).head(10)
            show_df(pd.DataFrame({
                "Commune": top["name_fr"], "Province": top["province"], "Score": top["priority"].round(2),
                "Classe": top["priority_class"],
                "Stabilité": [f"{100 * rk.loc[c, 'p_top']:.0f} %" for c in top["code"]],
            }))

elif PAGE == "Prévisions":
    with st.container(border=True):
        title("📈", f"Prévision de l'humidité du sol : {ROW['name_fr']}", "1 à 3 mois, intervalle conforme à 80 %")
        plot(fan_chart(CODE, 48, 340))
        fc = OUT["forecast"][OUT["forecast"]["code"] == CODE].sort_values("horizon")
        show_df(pd.DataFrame({
            "Horizon": [f"+{int(h)} mois" for h in fc["horizon"]],
            "Mois cible": [f"{pd.Timestamp(d):%m/%Y}" for d in fc["target_date"]],
            "Médiane (z)": fc["q50"].round(2), "Bas 80 %": fc["q10"].round(2), "Haut 80 %": fc["q90"].round(2),
            "Stress prévu (0-1)": fc["stress_fc"].round(2), "Persistance (z)": fc["persistance"].round(2)}))
    with st.container(border=True):
        title("🧪", "Le modèle est-il meilleur que les références ?", "période de test = 36 derniers mois, jamais vus à l'entraînement")
        m = OUT["metrics"]
        if len(m):
            show_df(pd.DataFrame({
                "Horizon": [f"+{int(h)} mois" for h in m["horizon"]],
                "Erreur modèle (MAE)": m["mae_modele"].round(3),
                "Erreur persistance": m["mae_persistance"].round(3),
                "Erreur climatologie": m["mae_climatologie"].round(3),
                "Gain vs persistance": [f"{100 * v:.0f} %" for v in m["gain_vs_persistance"]],
                "Gain vs climatologie": [f"{100 * v:.0f} %" for v in m["gain_vs_climatologie"]],
                "Couverture de l'intervalle à 80 %": [f"{100 * v:.0f} %" for v in m["couverture_80"]]}))
            g = m["gain_vs_climatologie"]
            msg = ("Le modèle apporte un gain net sur la climatologie à tous les horizons." if (g > 0.05).all() else
                   "Au-delà d'un mois, le gain sur la climatologie est faible ou nul : la prévision est surtout utile "
                   "à court terme, et l'intervalle compte plus que la médiane. C'est un résultat honnête, à présenter tel quel.")
            st.markdown(f'<div class="note">{msg}</div>', unsafe_allow_html=True)
            if np.isfinite(m.iloc[0].get("cv_spatial_mae", np.nan)):
                st.caption(f"Validation spatiale (communes voisines retirées de l'apprentissage), +1 mois : erreur "
                           f"{m.iloc[0]['cv_spatial_mae']:.3f} contre {m.iloc[0]['cv_spatial_persistance']:.3f} pour la persistance.")
    with st.container(border=True):
        title("🌵", "Communes au stress hydrique prévu le plus élevé")
        top = TABLE.sort_values("stress_forecast", ascending=False).head(15)
        fig = go.Figure(go.Bar(x=top["stress_forecast"], y=top["name_fr"], orientation="h", marker_color="#F58A2E"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title_text="Stress prévu moyen 1-3 mois (0,5 = normal)")
        plot(style_fig(fig, 420))

elif PAGE == "Nexus eau-énergie":
    with st.container(border=True):
        title("💧", "Où le stress hydrique rencontre le potentiel renouvelable",
              "les communes en haut à droite cumulent besoin et opportunité : le « double dividende »")
        energie = st.radio("Potentiel affiché", ["Solaire (kWh/kWc/an)", "Éolien (facteur de charge)"], horizontal=True)
        ycol = "pv_kwh_kwc_year" if energie.startswith("Solaire") else "wind_cf"
        d = TABLE.copy()
        d["stress_mix"] = d[["stress_recent", "stress_forecast"]].mean(axis=1)
        d["size"] = np.sqrt(d["pop"].fillna(d["pop"].median() if d["pop"].notna().any() else 1)).clip(lower=1) if d["pop"].notna().any() else 10
        mx, my = d["stress_mix"].median(), d[ycol].median()
        fig = go.Figure()
        top = set(d.nlargest(10, "priority")["code"])       # seules les 10 communes les plus prioritaires sont nommées
        has_pop = d["pop"].notna().any()
        for prov, g in d.groupby("province"):
            sizes = (g["size"] / d["size"].max() * 38 + 8) if has_pop else 13
            fig.add_trace(go.Scatter(x=g["stress_mix"], y=g[ycol], mode="markers+text", name=prov,
                                     text=[n if c in top else "" for n, c in zip(g["name_fr"], g["code"])],
                                     textposition="top center", textfont=dict(size=11, color="#FFFFFF"),
                                     marker=dict(size=sizes, opacity=0.8, line=dict(width=0.5, color="#0D2540")),
                                     customdata=g["name_fr"], hovertemplate="%{customdata}<br>stress %{x:.2f}<br>%{y:.2f}<extra>" + prov + "</extra>"))
        fig.add_vline(x=mx, line_dash="dot", line_color="#8FA6BF")
        fig.add_hline(y=my, line_dash="dot", line_color="#8FA6BF")
        fig.update_xaxes(title_text="Stress hydrique (moyenne récent et prévu, 0,5 = normal)")
        fig.update_yaxes(title_text=energie)
        plot(style_fig(fig, 480))
        dd = d[(d["stress_mix"] >= mx) & (d[ycol] >= my)].sort_values("priority", ascending=False)
        st.markdown(f"**{len(dd)} communes en double dividende** (stress et potentiel au-dessus de la médiane régionale), classées par priorité :")
        tab = pd.DataFrame({"Commune": dd["name_fr"], "Province": dd["province"], "Stress": dd["stress_mix"].round(2),
                            energie: dd[ycol].round(2 if ycol == "wind_cf" else 0), "Priorité": dd["priority"].round(2)})
        if dd["irrigated_ha"].notna().any():
            tab["Surfaces irriguées (ha)"] = dd["irrigated_ha"].round(0)
        show_df(tab)
        st.caption("Le potentiel est une estimation de réanalyse, utile pour comparer les communes, pas pour dimensionner un projet.")

elif PAGE == "Arbitrage":
    with st.container(border=True):
        title("⚖️", "Où investir en premier ?", "optimisation du portefeuille d'actions sous contrainte de budget")
        c = st.columns(3)
        budget = c[0].slider("Budget (millions de MAD)", 1, 300, 20) * 1e6
        share = c[1].slider("Part minimale du budget en énergies renouvelables", 0, 100, 30, step=5) / 100
        cov = c[2].slider("Part des surfaces irriguées couverte par commune", 5, 100, 25, step=5) / 100
        with st.expander("Paramètres de coûts et de gains (sources et plages dans la page Méthode, modifiables)"):
            ov = {}
            cols = st.columns(3)
            for i, (k, v) in enumerate([(k, v) for k, v in ASSUMPTIONS.items() if k != "coverage"]):
                ov[k] = cols[i % 3].number_input(f"{v['label']} ({v['unit']})".replace(" ()", ""), value=float(v["value"]),
                                                 key=f"as_{k}", help=f"{v['note']} Source : {v['source']}. Plage : {v['low']:g} à {v['high']:g}.")
            ov["coverage"] = cov
        acts = D.build_actions(TABLE, OUT["renew"], ov)
        if acts.empty:
            st.warning("Aucune action calculable : les données HCP (population, surfaces irriguées) sont nécessaires.")
        else:
            sel = D.optimise(acts, budget, share)
            if sel.attrs.get("relaxed"):
                st.warning("La part minimale d'énergies renouvelables est irréalisable avec ce budget : exigence relâchée.")
            if st.checkbox("Tester la solidité du choix : refaire l'optimisation 40 fois en faisant varier les hypothèses (coûts, rendements, importance des critères)", value=True):
                rob = D.robust_selection(acts, TABLE, OUT["renew"], OUT["draws"], budget, share, n_draws=40, overrides=ov)
                sel["robust"] = rob.loc[sel.index]
            tt = D.totals(sel)
            k = st.columns(6)
            k[0].markdown(card("Dépense", f"{n1(tt['cost_mad'] / 1e6, 1)} MMAD", f"{tt['n_actions']} actions"), unsafe_allow_html=True)
            k[1].markdown(card("Communes", n0(tt["n_communes"])), unsafe_allow_html=True)
            k[2].markdown(card("Eau économisée", f"{n1(tt['water_m3'] / 1e6, 2)} Mm³/an"), unsafe_allow_html=True)
            k[3].markdown(card("Énergie renouvelable", f"{n1(tt['kwh'] / 1e6, 2)} GWh/an"), unsafe_allow_html=True)
            k[4].markdown(card("CO₂ évité", f"{n0(tt['co2_t'])} t/an"), unsafe_allow_html=True)
            k[5].markdown(card("Équivalent-habitants", n0(tt["eq_hab"]), "consommation domestique"), unsafe_allow_html=True)
            st.session_state["sel_actions"] = sel.copy()
            st.session_state["sel_budget"] = budget
            st.session_state["sel_ov"] = ov
            st.write("")
            out_tab = sel.merge(TABLE[["code", "name_fr", "province"]], on="code").sort_values("roi", ascending=False)
            show_df(pd.DataFrame({
                "Commune": out_tab["name_fr"], "Province": out_tab["province"], "Action": out_tab["action"].map(D.ACTIONS),
                "Coût (MMAD)": (out_tab["cost_mad"] / 1e6).round(2), "Eau (m³/an)": out_tab["water_m3"].round(0),
                "Énergie (kWh/an)": out_tab["kwh"].round(0), "CO₂ (t/an)": out_tab["co2_t"].round(1),
                "Rendement annuel": out_tab["roi"].round(2),
                "Robustesse": [f"{100 * v:.0f} %" if pd.notna(v) else "n.d." for v in out_tab.get("robust", pd.Series([np.nan] * len(out_tab)))]}))
            st.caption("Robustesse = part des 40 simulations où l'action reste choisie, quand chaque hypothèse varie dans sa plage réaliste "
                       "et que l'importance des critères change. Proche de 100 % : choix sûr, même si les hypothèses sont fausses. "
                       "Faible (moins de 30 %) : choix fragile, à valider sur le terrain avant de décider.")
            fr = D.frontier(acts, np.linspace(0.25, 2.0, 8) * budget, share)
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Scatter(x=fr["budget_mad"] / 1e6, y=fr["water_m3"] / 1e6, name="Eau économisée (Mm³/an)", line=dict(color="#5AA9FF")), secondary_y=False)
            fig.add_trace(go.Scatter(x=fr["budget_mad"] / 1e6, y=fr["kwh"] / 1e6, name="Énergie renouvelable (GWh/an)", line=dict(color="#F5C242")), secondary_y=True)
            fig.update_xaxes(title_text="Budget (MMAD)")
            fig.update_yaxes(title_text="Mm³/an", secondary_y=False)
            fig.update_yaxes(title_text="GWh/an", secondary_y=True, showgrid=False)
            st.markdown("**Que rapporte chaque dirham supplémentaire ?**")
            plot(style_fig(fig, 300))

elif PAGE == "Priorités et robustesse":
    with st.container(border=True):
        title("🎯", "Priorités : et si l'on change les poids ?", "moduler l'importance de chaque critère")
        avail = OUT["avail"]
        cols = st.columns(min(4, len(avail)))
        w = {}
        for i, c in enumerate(avail):
            w[c] = cols[i % len(cols)].slider(D.CRITERIA[c][1], 0, 100, int(round(100 * OUT["weights"][c])), key=f"w_{c}") / 100
        score = D.priority_scores(OUT["norm"], w)
        base_rank = TABLE["priority"].rank(ascending=False)
        new_rank = score.rank(ascending=False)
        d = pd.DataFrame({"Commune": TABLE["name_fr"], "Province": TABLE["province"], "Score": score.round(2),
                          "Niveau": D.priority_class(score),
                          "Rang (vos poids)": new_rank.astype(int), "Rang (poids par défaut)": base_rank.astype(int)})
        show_df(d.sort_values("Rang (vos poids)").head(25))
        st.caption("Niveau de priorité : les 148 communes sont classées puis réparties en cinq groupes de même taille "
                   "(Très faible, Faible, Modérée, Élevée, Très élevée). « Très élevée » = les 20 % de communes les plus prioritaires de la région.")
    with st.container(border=True):
        title("🎲", "Stabilité du classement", "2000 pondérations tirées au hasard")
        rk = OUT["rank"].merge(TABLE[["code", "name_fr"]], on="code").sort_values("rank_median").head(25)
        fig = go.Figure(go.Scatter(x=rk["name_fr"], y=rk["rank_median"], mode="markers", marker=dict(color="#F58A2E", size=9),
                                   error_y=dict(type="data", symmetric=False, array=rk["rank_p90"] - rk["rank_median"],
                                                arrayminus=rk["rank_median"] - rk["rank_p10"], color="#8FA6BF")))
        fig.update_yaxes(autorange="reversed", title_text="Rang (médiane et intervalle 10-90 %)")
        plot(style_fig(fig, 380))
        st.caption("Plus la barre est courte, plus le rang de la commune est indépendant du choix des pondérations.")

elif PAGE == "Fiche de décision":
    with st.container(border=True):
        title("📄", f"Note de décision : {ROW['name_fr']}", "une page, imprimable en PDF depuis le navigateur")
        sel = st.session_state.get("sel_actions")
        if sel is None:
            st.markdown('<div class="note">Lancez d\'abord l\'onglet « Arbitrage » pour inclure le portefeuille optimisé dans la note.</div>',
                        unsafe_allow_html=True)
        html = Rp.fiche_html(CODE, OUT, sel, st.session_state.get("sel_ov"), st.session_state.get("sel_budget"))
        st.download_button("Télécharger la note (HTML)", html.encode("utf-8"), file_name=f"note_decision_{ROW['name_fr']}.html",
                           mime="text/html")
        components.html(html, height=1250, scrolling=True)

elif PAGE == "Méthode et données":
    with st.container(border=True):
        title("🔬", "Données et état du prototype")
        q = OUT["quality"]
        st.markdown(f"""
- **Mode** : {'DÉMONSTRATION (synthétique)' if MODE_DEMO else 'données réelles'}
- **Communes** : {q['n_communes']} · **période** : {pd.Timestamp(q['date_min']):%m/%Y} à {pd.Timestamp(q['date_max']):%m/%Y} ({q['n_months']} mois)
- **Climat** : réanalyse ERA5-Land via Google Earth Engine (température, pluie, rayonnement, vent, humidité du sol) ; ET0 par Hargreaves-Samani (FAO-56)
- **Pluie indépendante** : CHIRPS (satellite + stations), pour contrôler ERA5-Land
- **Feux** : NASA FIRMS (détections MODIS) · **Occupation du sol** : ESA WorldCover 2021 (10 m)
- **Officiel** : HCP ({'fictif en démonstration' if MODE_DEMO else 'voir rapport ci-dessous'})
- **NDVI satellite** : MODIS MOD13Q1, 250 m ({'synthétique' if MODE_DEMO else 'présent' if (PATHS['ndvi']).exists() else 'ABSENT : à exporter avec scripts/gee_export_ndvi_modis.py'})
""")
        miss = {k: v for k, v in q["missing_share"].items() if v > 0.001}
        if miss:
            st.caption("Valeurs manquantes (part) : " + ", ".join(f"{k} {100 * v:.1f} %" for k, v in miss.items()))
        st.caption(f"Rapprochement HCP : {OUT['hcp_report']}")
        rc = q.get("rain_check")
        if rc:
            st.markdown(f'<div class="note"><b>Contrôle croisé de la pluie</b> : ERA5-Land et CHIRPS, corrélation mensuelle '
                        f'médiane {rc["corr_median"]:.2f} (minimum {rc["corr_min"]:.2f}) sur {rc["n"]} communes ; '
                        f'écart de volume {rc["bias_pct"]:+.0f} %.</div>', unsafe_allow_html=True)
    cat = None if MODE_DEMO else DB.read_table("catalog")
    with st.container(border=True):
        title("🗂️", "Catalogue des sources", "d'où vient chaque donnée, de quand date-t-elle, comment est-elle mise à jour")
        if cat is None:
            st.caption("Catalogue absent : lancez scripts/update_all.py (ou scripts/build_all.py puis update_all.py --skip-download) pour créer la base data/clarity.db.")
        else:
            cat = cat.copy()
            for c in ("date_min", "date_max"):
                cat[c] = cat[c].fillna("n.a.").astype(str).replace({"None": "n.a.", "nan": "n.a."})
            show_df(cat.rename(columns={"source": "Code", "label": "Donnée", "provider": "Fournisseur", "resolution": "Résolution",
                                        "licence": "Licence", "refresh": "Mise à jour", "rows": "Lignes", "date_min": "Début",
                                        "date_max": "Fin", "file_updated": "Fichier modifié le"})
                    [["Donnée", "Fournisseur", "Résolution", "Début", "Fin", "Lignes", "Mise à jour", "Licence", "Fichier modifié le"]])
            log = DB.read_table("update_log")
            if log is not None and len(log):
                lr = log.iloc[-1]
                st.caption(f"Dernière mise à jour : {lr['run_at']} · statut : {lr['status']} · données jusqu'à {lr['last_data_month']}")
    with st.container(border=True):
        title("🧮", "Indicateurs et modèle")
        st.markdown("""
- **SPI** (1, 3, 6 mois) : indice standardisé de précipitations, loi gamma par mois calendaire.
- **Bilan hydrique standardisé** (précipitations - ET0 sur 3 mois) et **humidité du sol** : scores normaux empiriques par mois calendaire.
- **Prévision** : LightGBM en régression quantile (10, 50, 90 %), un modèle par horizon, intervalle recalé par prédiction conforme (CQR) pour 80 % de couverture visée.
- **Évaluation** : découpage temporel sur la date de la cible (apprentissage, calibration, test), références climatologie et persistance, validation spatiale par groupes de communes voisines. Les indices de l'évaluation sont standardisés sur la seule période d'apprentissage, sans fuite d'information.
- **Risque d'incendie (0-1, relatif)** : moyenne à poids égaux de trois composantes : fréquence des feux NASA sur 15 ans par 100 km², part de végétation inflammable, sécheresse récente et prévue.
- **Dégradation des ressources (0-1, relatif)** : moyenne à poids égaux de quatre composantes : tendance du NDVI depuis 2001, NDVI des 12 derniers mois, tendance de la pluie CHIRPS, part de sol nu. Le NDVI des cultures reflète aussi les pratiques agricoles.
- **Priorité** : rangs percentiles de critères d'aléa, d'exposition et de vulnérabilité, à poids égaux entre les trois composantes du risque du GIEC (aléa, exposition, vulnérabilité), comme le recommande l'OCDE/JRC faute de consensus. Stabilité mesurée par 2000 tirages de poids (Dirichlet).
- **Stress hydrique** : indice = Φ(−z), probabilité qu'un mois normal soit plus humide que le mois observé (McKee et al. 1993), sans paramètre ajusté.
- **Besoin d'irrigation** : FAO-56, ETc = Kc × ET0, pluie efficace USDA-SCS, divisé par l'efficience d'application ; surface irriguée régionale (HCP) répartie selon cultures WorldCover et NDVI estival.
- **Arbitrage** : programmation linéaire en nombres entiers (HiGHS) maximisant la valeur annuelle (eau et énergie, pondérée par la priorité) sous budget, avec une seule action d'irrigation par commune et une part minimale d'énergies renouvelables facultative.
- **Potentiel renouvelable** : photovoltaïque (rayonnement × ratio de performance) et éolien (vitesse à 100 m, courbe de puissance générique), estimations de comparaison.
"""
        )
        st.markdown("**Paramètres du module de décision : valeur, plage, statut et source**")
        show_df(pd.DataFrame([{"Paramètre": v["label"], "Valeur": v["value"], "Plage": f"{v['low']:g} à {v['high']:g}",
                               "Unité": v["unit"], "Statut": v["status"], "Source": v["source"]}
                              for kk, v in ASSUMPTIONS.items()]))
        st.caption("Statut « à valider » : valeur typique de la littérature, testée dans sa plage par l'analyse de robustesse ; à confirmer avec les services compétents.")
        m = OUT["metrics"]
        if len(m):
            show_df(m.round(3))
    with st.container(border=True):
        title("⚠️", "Limites à assumer")
        st.markdown("""
- Les paramètres marqués **« à valider »** (coût du solaire, hauteur de pompage, Kc, efficiences, valeur de l'énergie) sont des valeurs typiques de la littérature, testées dans leur plage ; ils doivent être confirmés avec les services compétents avant toute conclusion publique.
- Les **équivalents-habitants** traduisent un volume d'eau en consommation domestique ; ils ne comptent pas des personnes réellement alimentées.
- La **prévision** est utile surtout à court terme ; comparer toujours à la climatologie (page Prévisions).
- Corrélations entre communes : pas d'inférence sur les individus (biais écologique).
- Un **portefeuille optimal** n'est pas une décision : c'est un point de départ à valider avec les services (agence de bassin, ORMVA, collectivités).
""")
    with st.container(border=True):
        title("🔁", "Reproductibilité")
        st.code("uv run python scripts/update_all.py --project clarity-tta\nuv run streamlit run dashboard/app.py", language="bash")
        st.caption("Mise à jour mensuelle automatique : scripts/scheduler.py ou Docker (voir README_DEPLOIEMENT.md).")
