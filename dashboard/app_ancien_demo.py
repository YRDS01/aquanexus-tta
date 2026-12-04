from pathlib import Path
import json
import zlib
from datetime import datetime

import streamlit as st
import geopandas as gpd
import xarray as xr
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import folium
from folium.plugins import MiniMap
from streamlit_folium import st_folium


# ============================================================
# CLARITY — TANGER-TETOUAN-AL HOCEIMA
# Mise en page fidèle à la maquette.
# - Données RÉELLES : limites OSM + ERA5-Land (t2m, tp)
# - Données ILLUSTRATIVES (mode démo, badgées "DÉMO") : indices de
#   vulnérabilité, NDVI, humidité du sol, facteurs, priorités d'action.
#   Désactivez le mode démo dans la barre latérale pour ne voir que du réel.
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FICHIER_LIMITES = ROOT / "data" / "boundaries" / "tta_communes_osm.geojson"
FICHIER_CLIMAT = ROOT / "data" / "processed" / "climate" / "era5land_tta_2020_01.nc"

CLASSES = [
    (0.2, "Très faible", "#2EB85C"),
    (0.4, "Faible", "#A3C93A"),
    (0.6, "Modérée", "#F5C242"),
    (0.8, "Élevé", "#F58A2E"),
    (9.0, "Très élevé", "#E04A3A"),
]
GRIS_NEUTRE = "#4F7FA8"

PAGES = [
    ("Tableau de bord", "🏠"),
    ("Climat", "🌡️"),
    ("Ressources naturelles", "🌿"),
    ("Territoire", "🗺️"),
    ("Vulnérabilité", "🛡️"),
    ("Priorités d'action", "🎯"),
    ("Jeu de données", "🗃️"),
    ("À propos", "ℹ️"),
]
ICONES = dict(PAGES)

VILLES = {
    "Tanger": (35.7595, -5.8340),
    "Tétouan": (35.5785, -5.3684),
    "Al Hoceïma": (35.2517, -3.9372),
    "Larache": (35.1932, -6.1557),
    "Chefchaouen": (35.1688, -5.2636),
    "Ouezzane": (34.7960, -5.5870),
}
VOISINS = {
    "Rabat-Salé-Kénitra": (34.35, -6.35),
    "Fès-Meknès": (34.25, -4.55),
    "Oriental": (35.0, -3.15),
}

st.set_page_config(
    page_title="CLARITY | TTA",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------- STYLE --------------------

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: Inter, sans-serif; }
.stApp { background:#07182B; color:#E6EEF7; }
[data-testid="stHeader"] { background:transparent; height:0; }
[data-testid="stToolbar"], #MainMenu, footer { display:none; }
.block-container { padding:0.4rem 1rem 0 1rem; max-width:100%; }
h1,h2,h3,h4,p,label { color:#E6EEF7; }

/* sidebar */
[data-testid="stSidebar"] { background:#091D33; border-right:1px solid #1B3A5C; min-width:250px; max-width:250px; }
[data-testid="stSidebar"] > div:first-child { padding-top:0.6rem; }
[data-testid="stSidebar"] hr { margin:0.6rem 0; border-color:#1B3A5C; }
div[data-testid="stSidebar"] div[data-testid="stRadio"] label { padding:9px 12px; border-radius:7px; width:100%; margin:1px 0; cursor:pointer; }
div[data-testid="stSidebar"] div[data-testid="stRadio"] label > div:first-child { display:none; }
div[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) { background:#17407A; }
div[data-testid="stSidebar"] div[data-testid="stRadio"] label p { font-size:14px; color:#E6EEF7; }
.side-title { color:#E6EEF7; font-weight:600; font-size:14px; margin:6px 0 2px 0; }
.side-brand { text-align:center; margin-top:18px; color:#8FA6BF; font-size:12px; }
.side-brand b { display:block; color:#fff; font-size:16px; letter-spacing:1px; margin:4px 0 2px 0; }
div[data-baseweb="select"] > div { background:#0D2540; border:1px solid #1B3A5C; border-radius:6px; }

/* header */
.topbar { display:flex; align-items:center; gap:22px; padding:6px 6px 10px 6px; border-bottom:1px solid #1B3A5C; margin-bottom:10px; }
.logo { font-size:34px; }
.brand-name { font-size:26px; font-weight:800; letter-spacing:2px; color:#fff; line-height:1; }
.brand-sub { font-size:11px; color:#8FA6BF; margin-top:3px; }
.tagline { color:#A9BED3; font-style:italic; font-size:15px; flex:1; border-left:1px solid #1B3A5C; padding-left:22px; }
.pill { background:#0D2540; border:1px solid #1B3A5C; border-radius:8px; padding:7px 14px; font-size:13px; color:#E6EEF7; white-space:nowrap; }
.avatar { width:34px; height:34px; border-radius:50%; background:#1B3A5C; display:grid; place-items:center; }
.badge-demo { display:inline-block; background:#5A3A0E; color:#FFC266; border:1px solid #9A6A1E; border-radius:10px; padding:1px 8px; font-size:10px; font-weight:700; margin-left:8px; vertical-align:middle; }

/* panneaux (containers bordés) */
div[data-testid="stVerticalBlockBorderWrapper"] { background:#0D2540; border:1px solid #1B3A5C !important; border-radius:12px; }
.ptitle { font-size:16px; font-weight:700; color:#fff; margin:0 0 2px 0; }
.psub { color:#8FA6BF; font-size:12px; font-weight:400; margin-left:6px; }
.muted { color:#8FA6BF; font-size:12px; }

/* détails commune */
.crumb { display:flex; margin:6px 0 8px 0; border:1px solid #1B3A5C; border-radius:6px; overflow:hidden; font-size:13px; }
.crumb span { padding:6px 12px; }
.crumb .l { color:#8FA6BF; background:#0A1F36; }
.crumb .r { flex:1; background:#17407A; color:#fff; font-weight:600; }
.banner { height:74px; border-radius:8px; margin-bottom:8px; position:relative;
  background: linear-gradient(160deg,#2d5a3d 0%,#27506f 55%,#7a5a3a 100%); overflow:hidden; }
.banner svg { position:absolute; bottom:0; left:0; width:100%; height:44px; }
.cards { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin:6px 0 12px 0; }
.kcard { border-radius:8px; padding:9px 11px; border:1px solid; }
.kcard .l { font-size:12px; color:#E6EEF7; }
.kcard .v { font-size:23px; font-weight:800; color:#fff; line-height:1.15; }
.kcard .s { font-size:12px; font-weight:600; }
.kc1 { background:rgba(224,57,45,.24); border-color:#A83232; }
.kc2 { background:rgba(245,138,46,.22); border-color:#B3732A; }
.kc3 { background:rgba(245,194,66,.20); border-color:#A88A2A; }
.kc4 { background:rgba(46,184,92,.24); border-color:#2A8A4A; }
.fact { padding:5px 0; color:#CFE0F2; font-size:13px; }

/* indicateurs mensuels */
.krow { display:grid; grid-template-columns:1.5fr .8fr 1fr; align-items:center; padding:7px 8px; background:#0A1F36; border-radius:8px; margin-bottom:6px; }
.krow .n { font-size:12px; color:#CFE0F2; }
.krow .v { font-size:17px; font-weight:700; color:#fff; }
.neg { color:#FF6B5E; font-weight:600; font-size:13px; }
.pos { color:#5FD38A; font-weight:600; font-size:13px; }
.nd { color:#8FA6BF; font-size:13px; }

/* actions */
.act { display:flex; gap:12px; align-items:center; margin:10px 0; }
.act .n { flex:0 0 30px; height:30px; border-radius:50%; display:grid; place-items:center; font-weight:800; color:#fff; }
.act .t { font-size:13px; color:#fff; }
.act .d { font-size:11px; color:#8FA6BF; }

/* onglets graphiques */
div[data-baseweb="tab-list"] { gap:6px; background:#0A1F36; padding:4px; border-radius:8px; }
button[data-baseweb="tab"] { background:transparent; border-radius:6px; padding:4px 14px; height:auto; }
button[data-baseweb="tab"][aria-selected="true"] { background:#1B4F8F; }
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] { display:none; }

/* boutons */
.stButton > button { background:#1B63C8; color:#fff; border:0; border-radius:8px; font-weight:600; }
.stButton > button:hover { background:#2F7DE1; color:#fff; }

.footer { border-top:1px solid #1B3A5C; margin-top:10px; padding:10px 6px; color:#8FA6BF; font-size:12px; display:flex; justify-content:space-between; }
.footer .dot { color:#2EB85C; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# -------------------- CHARGEMENT DES DONNEES --------------------

@st.cache_data
def charger_limites():
    if not FICHIER_LIMITES.exists():
        raise FileNotFoundError(f"Fichier territorial introuvable : {FICHIER_LIMITES}")

    gdf = gpd.read_file(FICHIER_LIMITES)
    if gdf.empty:
        raise ValueError("Le fichier territorial ne contient aucune entité.")
    for colonne in ("code", "name_fr", "geometry"):
        if colonne not in gdf.columns:
            raise ValueError(f"Colonne obligatoire absente : {colonne}")

    gdf["code"] = gdf["code"].astype(str)
    gdf["name_fr"] = gdf["name_fr"].fillna("Commune non renseignée").astype(str)
    if "type" not in gdf.columns:
        gdf["type"] = "Non renseigné"

    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[gdf.geometry.is_valid].copy()
    gdf = gdf.drop_duplicates(subset="code").copy()
    gdf = gdf.to_crs(4326)

    # centroïde de chaque commune (pour rattacher la cellule ERA5-Land la plus proche)
    centres = gdf.to_crs(3857).geometry.centroid.to_crs(4326)
    gdf["lat"] = centres.y.values
    gdf["lon"] = centres.x.values
    return gdf


@st.cache_data
def charger_climat():
    if not FICHIER_CLIMAT.exists():
        raise FileNotFoundError(f"Fichier climatique introuvable : {FICHIER_CLIMAT}")

    with xr.open_dataset(FICHIER_CLIMAT) as ds:
        if "t2m" not in ds or "tp" not in ds:
            raise ValueError("Les variables t2m et tp sont nécessaires.")
        nom_temps = "time" if "time" in ds.coords else (
            "valid_time" if "valid_time" in ds.coords else None
        )
        if nom_temps is None:
            raise ValueError("Coordonnée temporelle introuvable.")

        donnees = ds[["t2m", "tp"]].to_dataframe().reset_index()
        if nom_temps != "time":
            donnees = donnees.rename(columns={nom_temps: "time"})

        donnees["time"] = pd.to_datetime(donnees["time"])
        donnees["temperature_c"] = donnees["t2m"] - 273.15
        donnees["tp_mm"] = donnees["tp"] * 1000
        donnees = donnees.replace([np.inf, -np.inf], np.nan)
    return donnees


def colonnes_geo(df):
    cl = next((c for c in ("latitude", "lat") if c in df.columns), None)
    cn = next((c for c in ("longitude", "lon") if c in df.columns), None)
    return cl, cn


def extraire_cellule(df, lat, lon):
    """Retourne les données de la cellule ERA5-Land la plus proche du point."""
    cl, cn = colonnes_geo(df)
    if cl is None or cn is None or lat is None:
        return df
    cellules = df[[cl, cn]].drop_duplicates()
    lon_ref = lon if cellules[cn].min() < 0 else lon % 360
    d = (cellules[cl] - lat) ** 2 + ((cellules[cn] - lon_ref) * np.cos(np.radians(lat))) ** 2
    meilleure = cellules.loc[d.idxmin()]
    return df[(df[cl] == meilleure[cl]) & (df[cn] == meilleure[cn])]


def preparer_series_climatiques(df):
    horaire = (
        df.groupby("time", as_index=False)
        .agg(temperature_c=("temperature_c", "mean"), precipitation_mm=("tp_mm", "mean"))
    )

    temperature_jour = (
        horaire.assign(date=horaire["time"].dt.floor("D"))
        .groupby("date", as_index=False)
        .agg(
            temperature_c=("temperature_c", "mean"),
            tmin=("temperature_c", "min"),
            tmax=("temperature_c", "max"),
        )
    )

    # ERA5-Land tp à 00 UTC = cumul de la journée précédente.
    minuit = horaire[horaire["time"].dt.hour == 0].copy()
    minuit["date"] = (minuit["time"] - pd.Timedelta(days=1)).dt.floor("D")
    pluie_jour = minuit[["date", "precipitation_mm"]].copy()
    debut = horaire["time"].min().floor("D")
    fin = horaire["time"].max().floor("D")
    pluie_jour = pluie_jour[(pluie_jour["date"] >= debut) & (pluie_jour["date"] < fin)]
    return horaire, temperature_jour, pluie_jour


# -------------------- VALEURS ILLUSTRATIVES (MODE DEMO) --------------------

def classe(v):
    return next(c for c in CLASSES if v < c[0])


def indices_demo(code):
    """Valeurs pseudo-aléatoires reproductibles. NE SONT PAS des mesures."""
    rng = np.random.default_rng(zlib.crc32(str(code).encode()))
    expo, stress, vuln = rng.uniform(0.15, 0.95, 3)
    risque = 0.4 * expo + 0.3 * stress + 0.3 * vuln
    walk = lambda base, n=30, s=0.03: np.clip(base + np.cumsum(rng.normal(0, s, n)), 0, 1)
    return {
        "risque": round(float(risque), 2),
        "stress": round(float(stress), 2),
        "expo": round(float(expo), 2),
        "vuln": round(float(vuln), 2),
        "soil": round(float(rng.uniform(0.18, 0.40)), 2),
        "ndvi": round(float(rng.uniform(0.30, 0.70)), 2),
        "d_temp": round(float(rng.uniform(0.4, 1.6)), 1),
        "d_prec": -int(rng.integers(8, 40)),
        "d_soil": -int(rng.integers(5, 25)),
        "d_ndvi": -int(rng.integers(3, 18)),
        "pop": int(rng.integers(8, 120)) * 1000,
        "agri": int(rng.integers(10, 70)),
        "acces": int(rng.integers(10, 60)),
        "spark_soil": walk(0.5),
        "spark_ndvi": walk(0.5),
    }


# -------------------- OUTILS D'AFFICHAGE --------------------

def titre_panel(icone, titre, sous="", demo=False):
    badge = '<span class="badge-demo">DÉMO · valeurs illustratives</span>' if demo else ""
    st.markdown(
        f'<div class="ptitle">{icone} {titre}'
        f'{f"<span class=psub>{sous}</span>" if sous else ""}{badge}</div>',
        unsafe_allow_html=True,
    )


def spark(values, couleur, w=96, h=30):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return ""
    idx = np.linspace(0, len(v) - 1, min(len(v), 40)).astype(int)
    v = v[idx]
    lo, hi = v.min(), v.max()
    amp = (hi - lo) or 1.0
    pts = " ".join(
        f"{i * (w - 2) / (len(v) - 1) + 1:.1f},{h - 2 - (x - lo) / amp * (h - 4):.1f}"
        for i, x in enumerate(v)
    )
    return (f'<svg width="{w}" height="{h}"><polyline points="{pts}" fill="none" '
            f'stroke="{couleur}" stroke-width="1.7"/></svg>')


def ligne_kpi(nom, valeur, delta, delta_neg, svg):
    cls_delta = "nd" if delta in ("—", "") else ("neg" if delta_neg else "pos")
    return (
        f'<div class="krow"><div><div class="n">{nom}</div><div class="v">{valeur}</div></div>'
        f'<div class="{cls_delta}">{delta}</div><div style="text-align:right">{svg}</div></div>'
    )


def style_figure(fig, hauteur=215):
    fig.update_layout(
        height=hauteur,
        margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="#0D2540",
        plot_bgcolor="#0D2540",
        font=dict(color="#E6EEF7", family="Inter", size=11),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="left", x=0, font=dict(size=10)),
        xaxis=dict(showgrid=False, zeroline=False, color="#8FA6BF"),
        yaxis=dict(showgrid=True, gridcolor="#1B3A5C", zeroline=False, color="#8FA6BF"),
    )
    return fig


def graphique_temperature(t, hauteur=215):
    if t.empty:
        st.info("Aucune série de température disponible.")
        return
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t["date"], y=t["tmax"], line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(
        x=t["date"], y=t["tmin"], fill="tonexty", fillcolor="rgba(224,57,45,0.30)",
        line=dict(width=0), name="Min–max journalier",
    ))
    fig.add_trace(go.Scatter(
        x=t["date"], y=t["temperature_c"], line=dict(color="#FF5A4D", width=2.4),
        name="T° moyenne journalière",
    ))
    fig.update_yaxes(title_text="Température (°C)")
    style_figure(fig, hauteur)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def graphique_precipitations(p, hauteur=215):
    if p.empty:
        st.info("Aucun cumul journalier exploitable dans la période disponible.")
        return
    fig = go.Figure(go.Bar(x=p["date"], y=p["precipitation_mm"], marker_color="#2F7DE1", name="Précipitations"))
    fig.update_yaxes(title_text="Précipitations (mm)")
    style_figure(fig, hauteur)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# -------------------- CARTE --------------------

def legende_html():
    lignes = "".join(
        f'<div style="margin:3px 0"><span style="display:inline-block;width:16px;height:16px;'
        f'background:{c[2]};border-radius:2px;margin-right:8px;vertical-align:middle"></span>{c[1]}</div>'
        for c in CLASSES
    )
    return (
        '<div style="position:absolute;top:10px;right:10px;z-index:9999;background:rgba(0,0,0,.82);'
        'color:#fff;padding:10px 14px;border-radius:8px;font:12px Inter,sans-serif;'
        'border:1px solid #1B3A5C"><b style="display:block;margin-bottom:6px">'
        f'Indice de vulnérabilité territoriale</b>{lignes}</div>'
    )


def etiquette(carte, nom, lat, lon, ville=True):
    if ville:
        folium.CircleMarker([lat, lon], radius=4, color="#000", weight=1.5,
                            fill=True, fill_color="#fff", fill_opacity=1).add_to(carte)
    style = ("font:600 13px Inter,sans-serif;color:#fff;text-shadow:0 0 4px #000,0 0 4px #000;"
             "white-space:nowrap;" + ("" if ville else "font-style:italic;font-weight:500;color:#DDE8F2;"))
    off = "transform:translate(8px,-9px);" if ville else "transform:translate(-50%,-50%);"
    folium.Marker(
        [lat, lon],
        icon=folium.DivIcon(html=f'<div style="{style}{off}">{nom}</div>', icon_size=(0, 0)),
    ).add_to(carte)


def construire_carte(gdf, demo, nom_selection=None):
    carte_gdf = gdf[["code", "name_fr", "type", "geometry"]].copy()
    carte_gdf["geometry"] = carte_gdf.geometry.simplify(0.0008, preserve_topology=True)
    if demo:
        risques = carte_gdf["code"].map(lambda c: indices_demo(c)["risque"])
        carte_gdf["risque_txt"] = risques.map(lambda r: f"{r:.2f} ({classe(r)[1]}) · DÉMO")
        carte_gdf["couleur"] = risques.map(lambda r: classe(r)[2])
    else:
        carte_gdf["risque_txt"] = "Indice non calculé"
        carte_gdf["couleur"] = GRIS_NEUTRE

    b = gdf.total_bounds
    carte = folium.Map(
        location=[(b[1] + b[3]) / 2, (b[0] + b[2]) / 2],
        zoom_start=8, tiles=None, control_scale=True, prefer_canvas=True, zoom_control=True,
    )
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles © Esri — Source: Esri, Maxar, Earthstar Geographics",
        name="Imagerie satellite", overlay=False, control=True,
    ).add_to(carte)

    def style_feature(feature):
        p = feature["properties"]
        sel = nom_selection is not None and p.get("name_fr") == nom_selection
        return {
            "fillColor": p.get("couleur", GRIS_NEUTRE),
            "color": "#FFFFFF" if sel else "#F0F7FC",
            "weight": 2.8 if sel else 0.6,
            "fillOpacity": 0.80 if sel else 0.68,
        }

    folium.GeoJson(
        data=json.loads(carte_gdf.to_json()),
        name="Communes de TTA",
        style_function=style_feature,
        highlight_function=lambda f: {"weight": 2.5, "color": "#FFFFFF", "fillOpacity": 0.85},
        tooltip=folium.GeoJsonTooltip(
            fields=["name_fr", "type", "risque_txt"],
            aliases=["Commune :", "Type :", "Indice de risque :"],
            sticky=True,
            style="background-color:#0D2540;color:#EAF4FC;border:1px solid #2F7DE1;border-radius:6px;padding:8px;",
        ),
    ).add_to(carte)

    for nom, (la, lo) in VILLES.items():
        etiquette(carte, nom, la, lo, ville=True)
    for nom, (la, lo) in VOISINS.items():
        etiquette(carte, nom, la, lo, ville=False)

    MiniMap(tile_layer="CartoDB dark_matter", position="bottomright", toggle_display=True,
            zoom_level_fixed=4, width=150, height=140).add_to(carte)

    if demo:
        carte.get_root().html.add_child(folium.Element(legende_html()))

    carte.fit_bounds([[b[1], b[0]], [b[3], b[2]]])
    return carte


# -------------------- COMPOSANTS DU TABLEAU DE BORD --------------------

def entete(periode, demo):
    badge = '<span class="badge-demo" style="margin-right:6px">MODE DÉMO</span>' if demo else ""
    st.markdown(
        f"""
        <div class="topbar">
          <div style="display:flex;align-items:center;gap:12px">
            <div class="logo">🌍</div>
            <div><div class="brand-name">CLARITY</div>
            <div class="brand-sub">Climate Risk &amp; Impact Intelligence for Territories</div></div>
          </div>
          <div class="tagline">From climate signals to territorial priorities.</div>
          {badge}
          <div class="pill">📍 &nbsp;Tanger-Tétouan-Al Hoceïma &nbsp;⌄</div>
          <div class="pill">📅 &nbsp;{periode} &nbsp;⌄</div>
          <div class="avatar">👤</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def panneau_details(nom, info, demo):
    d = indices_demo(info["code"] if info is not None else "REGION") if demo else None

    st.markdown(
        '<div class="ptitle" style="display:flex;justify-content:space-between">'
        '<span>📍 Détails de la commune</span><span style="color:#8FA6BF">✕</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="crumb"><span class="l">← Commune</span><span class="r">{nom}</span></div>'
        '<div class="banner"><svg viewBox="0 0 300 44" preserveAspectRatio="none">'
        '<path d="M0,44 L0,30 L40,12 L80,28 L130,6 L180,26 L230,10 L300,30 L300,44 Z" '
        'fill="rgba(7,24,43,.55)"/></svg></div>',
        unsafe_allow_html=True,
    )
    badge = '<span class="badge-demo">DÉMO</span>' if demo else ""
    st.markdown(f'<div class="ptitle" style="font-size:15px">Résumé {badge}</div>', unsafe_allow_html=True)

    def carte(css, label, valeur):
        if d is None:
            return (f'<div class="kcard {css}"><div class="l">{label}</div><div class="v">N/D</div>'
                    '<div class="s" style="color:#8FA6BF">● À calculer</div></div>')
        c = classe(valeur)
        return (f'<div class="kcard {css}"><div class="l">{label}</div><div class="v">{valeur:.2f}</div>'
                f'<div class="s" style="color:{c[2]}">● {c[1]}</div></div>')

    st.markdown(
        '<div class="cards">'
        + carte("kc1", "Indice de risque", d["risque"] if d else None)
        + carte("kc2", "Stress climatique", d["stress"] if d else None)
        + carte("kc3", "Exposition", d["expo"] if d else None)
        + carte("kc4", "Vulnérabilité", d["vuln"] if d else None)
        + "</div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="ptitle" style="font-size:15px">Principaux facteurs de risque</div>', unsafe_allow_html=True)
    if d is None:
        st.markdown(
            '<div class="muted">Facteurs à documenter après intégration des données HCP, '
            'Sentinel-2 et d’une climatologie de référence.</div>',
            unsafe_allow_html=True,
        )
    else:
        pop = f"{d['pop']:,}".replace(",", " ")
        facteurs = [
            f"💧 Déficit pluviométrique ({d['d_prec']} %)",
            f"🌱 Baisse de l'humidité du sol ({d['d_soil']} %)",
            f"🌾 Forte dépendance agricole ({d['agri']} %)",
            f"👥 Population exposée ({pop} hab.)",
            f"⚠️ Accessibilité limitée ({d['acces']} min vers le centre urbain)",
        ]
        st.markdown("".join(f'<div class="fact">{f}</div>' for f in facteurs), unsafe_allow_html=True)

    st.button("Voir le détail de l'analyse  →", key="btn_detail", use_container_width=True,
              on_click=lambda: st.session_state.update(page="Vulnérabilité"))


def panneau_priorites(demo):
    titre_panel("🎯", "Priorités d'action", demo=demo)
    if not demo:
        st.markdown(
            '<div class="muted">Les priorités seront dérivées des indicateurs validés. '
            'Aucune commune n’est classée à ce stade.</div>',
            unsafe_allow_html=True,
        )
        return
    actions = [
        ("#E0392D", "Renforcer la gestion de l'eau agricole", "Risque de stress hydrique élevé"),
        ("#F48A1C", "Protéger les zones agricoles vulnérables", "Baisse du NDVI et de l'humidité du sol"),
        ("#F4C21C", "Améliorer l'accès aux services essentiels", "Temps d'accès supérieur à la moyenne"),
        ("#1FAE4F", "Surveiller les risques d'inondation", "Zones à forte accumulation des précipitations"),
    ]
    html = "".join(
        f'<div class="act"><div class="n" style="background:{c}">{i}</div>'
        f'<div><div class="t">{t}</div><div class="d">{s}</div></div></div>'
        for i, (c, t, s) in enumerate(actions, 1)
    )
    st.markdown(html, unsafe_allow_html=True)


def panneau_indicateurs(horaire, temperature_jour, pluie_jour, info, demo, nom):
    titre_panel("📊", "Indicateurs mensuels", demo=False)
    d = indices_demo(info["code"] if info is not None else "REGION") if demo else None

    t_moy = horaire["temperature_c"].mean()
    p_tot = pluie_jour["precipitation_mm"].sum() if not pluie_jour.empty else np.nan

    delta = lambda v, u: (f"{v:+.1f} {u}" if u == "°C" else f"{v:+d} {u}") if d else "—"
    lignes = [
        ligne_kpi("Température moyenne (°C)", f"{t_moy:.1f}" if pd.notna(t_moy) else "N/D",
                  delta(d["d_temp"], "°C") if d else "—", True,
                  spark(temperature_jour["temperature_c"], "#FF6B5E")),
        ligne_kpi("Précipitations (mm, période)", f"{p_tot:.1f}" if pd.notna(p_tot) else "N/D",
                  delta(d["d_prec"], "%") if d else "—", True,
                  spark(pluie_jour["precipitation_mm"], "#5AA9FF")),
        ligne_kpi("Humidité du sol (m³/m³)" + (" · démo" if d else ""),
                  f"{d['soil']:.2f}" if d else "N/D",
                  delta(d["d_soil"], "%") if d else "—", True,
                  spark(d["spark_soil"], "#5AA9FF") if d else ""),
        ligne_kpi("NDVI (végétation)" + (" · démo" if d else ""),
                  f"{d['ndvi']:.2f}" if d else "N/D",
                  delta(d["d_ndvi"], "%") if d else "—", True,
                  spark(d["spark_ndvi"], "#7FD88A") if d else ""),
    ]
    st.markdown("".join(lignes), unsafe_allow_html=True)
    st.caption("Température et précipitations : ERA5-Land (réel). Variations : nécessitent une climatologie de référence.")


# -------------------- APPLICATION --------------------

def main():
    try:
        gdf = charger_limites()
        df = charger_climat()
    except Exception as erreur:
        st.error("CLARITY n'a pas pu charger ses données.")
        st.exception(erreur)
        st.stop()

    # --- état initial et clic carte (appliqué AVANT l'instanciation des widgets)
    noms_tous = sorted(gdf["name_fr"].dropna().unique().tolist())
    if "commune" not in st.session_state:
        st.session_state["commune"] = "Tétouan" if "Tétouan" in noms_tous else "Tout"
    if "page" not in st.session_state:
        st.session_state["page"] = "Tableau de bord"
    pending = st.session_state.pop("pending_commune", None)
    if pending:
        st.session_state["commune"] = pending
        if "province" in st.session_state:
            st.session_state["province"] = "Toutes"

    date_min, date_max = df["time"].min(), df["time"].max()
    periode = f"{date_min:%d/%m/%Y} – {date_max:%d/%m/%Y}"

    # ---------------- SIDEBAR ----------------
    with st.sidebar:
        st.radio(
            "Navigation", [p[0] for p in PAGES], key="page",
            format_func=lambda n: f"{ICONES[n]}   {n}", label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown('<div class="side-title">Sélection du territoire</div>', unsafe_allow_html=True)
        st.selectbox("Région", ["Tanger-Tétouan-Al Hoceïma"], disabled=True)

        col_prov = next((c for c in ["province", "province_name", "province_fr", "prefecture"]
                         if c in gdf.columns), None)
        if col_prov:
            provinces = ["Toutes"] + sorted(gdf[col_prov].dropna().astype(str).unique().tolist())
            province = st.selectbox("Province / préfecture", provinces, key="province")
            sous_gdf = gdf if province == "Toutes" else gdf[gdf[col_prov].astype(str) == province]
        else:
            st.selectbox("Province / préfecture", ["Tout"], disabled=True)
            sous_gdf = gdf

        options = ["Tout"] + sorted(sous_gdf["name_fr"].dropna().unique().tolist())
        if st.session_state["commune"] not in options:
            st.session_state["commune"] = "Tout"
        choix = st.selectbox("Commune", options, key="commune")

        st.markdown("---")
        demo = st.toggle("Mode démonstration (valeurs illustratives)", value=True, key="demo")
        st.caption(
            "Activé : les éléments de la maquette sans donnée réelle (indices, NDVI, sol, actions) "
            "sont remplis avec des valeurs fictives, badgées DÉMO."
        )
        st.markdown(
            '<div class="side-brand"><svg width="150" height="46" viewBox="0 0 150 46">'
            '<path d="M5,40 L35,12 L55,28 L80,6 L110,30 L130,18 L145,40" fill="none" '
            'stroke="#2F7DE1" stroke-width="1.5"/></svg>'
            '<b>CLARITY</b>Une vision territoriale<br>pour un avenir résilient</div>',
            unsafe_allow_html=True,
        )

    page = st.session_state["page"]
    ligne = gdf[gdf["name_fr"] == choix].iloc[0] if choix != "Tout" else None
    nom_affiche = choix if choix != "Tout" else "Région TTA"

    # série climatique de la sélection (cellule ERA5-Land la plus proche, sinon région)
    df_sel = extraire_cellule(df, float(ligne["lat"]), float(ligne["lon"])) if ligne is not None else df
    horaire, temperature_jour, pluie_jour = preparer_series_climatiques(df_sel)

    entete(periode, demo)

    # ---------------- TABLEAU DE BORD ----------------
    if page == "Tableau de bord":
        gauche, droite = st.columns([2.35, 1], gap="small")

        with gauche:
            with st.container(border=True):
                titre_panel("🗺️", "Vue territoriale",
                            "Carte de vulnérabilité climatique – Région Tanger-Tétouan-Al Hoceïma"
                            if demo else "Limites communales – Région Tanger-Tétouan-Al Hoceïma",
                            demo=demo)
                retour = st_folium(
                    construire_carte(gdf, demo, choix if choix != "Tout" else None),
                    height=440, use_container_width=True,
                    returned_objects=["last_active_drawing"], key="carte_tta",
                )
                clic = None
                if retour and retour.get("last_active_drawing"):
                    clic = retour["last_active_drawing"].get("properties", {}).get("name_fr")
                if clic and clic != st.session_state.get("dernier_clic"):
                    st.session_state["dernier_clic"] = clic
                    if clic != st.session_state["commune"] and clic in noms_tous:
                        st.session_state["pending_commune"] = clic
                        st.rerun()

            b1, b2 = st.columns(2, gap="small")
            with b1:
                with st.container(border=True):
                    titre_panel("📈", "Évolution climatique", f"(commune de {nom_affiche})")
                    t1, t2, t3, t4 = st.tabs(["Température", "Précipitations", "Humidité du sol", "NDVI"])
                    with t1:
                        graphique_temperature(temperature_jour)
                    with t2:
                        graphique_precipitations(pluie_jour)
                    with t3:
                        st.info("Humidité du sol : source complémentaire à intégrer.")
                    with t4:
                        st.info("NDVI : Sentinel-2 à intégrer.")
            with b2:
                with st.container(border=True):
                    panneau_indicateurs(horaire, temperature_jour, pluie_jour, ligne, demo, nom_affiche)

        with droite:
            with st.container(border=True):
                panneau_details(nom_affiche, ligne, demo)
            with st.container(border=True):
                panneau_priorites(demo)

    # ---------------- AUTRES PAGES ----------------
    elif page == "Climat":
        titre_panel("🌡️", "Climate Intelligence", f"Données ERA5-Land disponibles : {periode} · {nom_affiche}")
        a, b, c = st.columns(3)
        a.metric("Température moyenne", f"{horaire['temperature_c'].mean():.1f} °C")
        b.metric("Température minimale", f"{horaire['temperature_c'].min():.1f} °C")
        c.metric("Température maximale", f"{horaire['temperature_c'].max():.1f} °C")
        g1, g2 = st.columns(2)
        with g1:
            graphique_temperature(temperature_jour, 300)
        with g2:
            graphique_precipitations(pluie_jour, 300)
        st.info("Le fichier intégré couvre janvier 2020 uniquement : pas encore de climatologie 2016–2026 ni d'anomalies.")

    elif page == "Ressources naturelles":
        titre_panel("🌿", "Ressources naturelles", "Eau, végétation et milieux naturels")
        x1, x2, x3 = st.columns(3)
        x1.metric("NDVI", "Non disponible", "Sentinel-2 à intégrer")
        x2.metric("NDWI", "Non disponible", "Sentinel-2 à intégrer")
        x3.metric("Humidité du sol", "Non disponible", "Source à intégrer")

    elif page == "Territoire":
        titre_panel("🧭", "Intelligence territoriale", "Référentiel géographique actuel")
        st.metric("Entités dans le fichier OSM", len(gdf))
        st.dataframe(gdf[["code", "name_fr", "type"]].sort_values("name_fr"),
                     use_container_width=True, hide_index=True)

    elif page == "Vulnérabilité":
        titre_panel("🛡️", "Vulnérabilité territoriale", "Méthode à établir avant toute cartographie de classes")
        st.warning("L'indice de vulnérabilité n'est pas encore calculé : les valeurs de la maquette sont illustratives (mode démo).")
        st.markdown(
            """
            **Structure méthodologique envisagée :**
            1. Exposition : aléas climatiques et environnementaux documentés.
            2. Sensibilité : dépendance agricole, population, caractéristiques socio-économiques.
            3. Capacité d'adaptation : accès aux ressources, infrastructures et services.

            Variables, pondérations, normalisations et tests de sensibilité à documenter avant tout indice composite.
            """
        )

    elif page == "Priorités d'action":
        titre_panel("🎯", "Priorités d'action", "Dérivées des résultats validés")
        st.info("Page alimentée après calcul et validation des indicateurs.")

    elif page == "Jeu de données":
        titre_panel("🗃️", "Jeu de données", "Sources connectées au prototype")
        st.markdown(f"**Limites territoriales :** `{FICHIER_LIMITES.relative_to(ROOT)}`")
        st.markdown(f"**Données climatiques :** `{FICHIER_CLIMAT.relative_to(ROOT)}`")
        st.markdown(f"**Période ERA5-Land :** {periode} · **Entités :** {len(gdf)}")
        h_all, _, _ = preparer_series_climatiques(df)
        with st.expander("Aperçu des observations climatiques"):
            st.dataframe(h_all.head(100), use_container_width=True, hide_index=True)
        st.download_button("Télécharger la série climatique agrégée (CSV)",
                           data=h_all.to_csv(index=False).encode("utf-8"),
                           file_name="clarity_era5land_tta_horaire.csv", mime="text/csv")

    elif page == "À propos":
        titre_panel("🌍", "À propos de CLARITY", "Integrated Environmental & Territorial Intelligence")
        st.markdown(
            "CLARITY intègre statistiques officielles, observations satellitaires et données climatiques "
            "pour mieux comprendre les risques environnementaux et vulnérabilités territoriales de la région "
            "Tanger-Tétouan-Al Hoceïma.\n\n**Principe :** chaque indicateur réel est relié à une source, "
            "une période, une résolution et une méthode."
        )

    # ---------------- FOOTER ----------------
    maj = datetime.fromtimestamp(FICHIER_CLIMAT.stat().st_mtime).strftime("%d/%m/%Y %H:%M")
    st.markdown(
        f"""
        <div class="footer">
          <span>Sources de données : &nbsp; ERA5-Land &nbsp;|&nbsp; Sentinel-2 &nbsp;|&nbsp; Sentinel-1
          &nbsp;|&nbsp; HCP &nbsp;|&nbsp; OpenStreetMap</span>
          <span>Dernière mise à jour : {maj} <span class="dot">●</span></span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()