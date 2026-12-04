
from pathlib import Path

import streamlit as st
import xarray as xr
import numpy as np
import pandas as pd
import geopandas as gpd
import plotly.graph_objects as go
import plotly.express as px


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

FICHIER_CLIMAT = (
    ROOT / "data" / "processed" / "climate"
    / "era5land_tta_2020_01.nc"
)

FICHIER_LIMITES = (
    ROOT / "data" / "boundaries"
    / "tta_communes_osm.geojson"
)

st.set_page_config(
    page_title="CLARITY | Climate Explorer",
    page_icon="🌦️",
    layout="wide"
)


# ==========================================
# STYLE
# ==========================================

st.markdown("""
<style>
.stApp {
    background: #0B1120;
    color: #E5E7EB;
}

[data-testid="stSidebar"] {
    background: #111B2E;
}

.main .block-container {
    max-width: 1450px;
    padding-top: 2rem;
}

h1, h2, h3 {
    color: #F1F5F9 !important;
}

.metric-card {
    background: #152238;
    border: 1px solid #263B56;
    border-radius: 13px;
    padding: 18px;
}

.metric-label {
    color: #94A3B8;
    font-size: 12px;
}

.metric-value {
    color: #5EEAD4;
    font-size: 27px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# CHARGEMENT DES DONNEES
# ==========================================

@st.cache_data
def charger_donnees():

    with xr.open_dataset(FICHIER_CLIMAT) as ds:

        temperatures = (
            ds["t2m"].values.astype(float) - 273.15
        )

        masque = ds["analysis_mask"].values.astype(bool)

        dates = pd.DatetimeIndex(
            pd.to_datetime(ds["valid_time"].values)
        )

        latitudes = ds["latitude"].values
        longitudes = ds["longitude"].values

    return temperatures, masque, dates, latitudes, longitudes


@st.cache_data
def charger_geojson():

    gdf = gpd.read_file(FICHIER_LIMITES)

    return gdf, gdf.to_json()


# ==========================================
# VERIFICATION
# ==========================================

st.title("🌦️ Climate Explorer")

st.write(
    "Explorez la distribution spatiale des températures "
    "et leur évolution dans la région Tanger-Tétouan-Al Hoceïma."
)

if not FICHIER_CLIMAT.exists():
    st.error("Le fichier climatique préparé est introuvable.")
    st.stop()

if not FICHIER_LIMITES.exists():
    st.error("Le fichier des limites territoriales est introuvable.")
    st.stop()


temperatures, masque, dates, latitudes, longitudes = charger_donnees()
communes, geojson = charger_geojson()


# ==========================================
# SELECTION TEMPORELLE
# ==========================================

st.divider()

st.subheader("⏱️ Exploration temporelle")

col_date, col_heure = st.columns(2)

with col_date:

    date_selectionnee = st.date_input(
        "Choisir une date",
        value=dates[0].date(),
        min_value=dates[0].date(),
        max_value=dates[-1].date()
    )

with col_heure:

    heure = st.slider(
        "Heure UTC",
        min_value=0,
        max_value=23,
        value=12
    )


date_cible = pd.Timestamp(
    date_selectionnee
) + pd.Timedelta(hours=heure)

indice = dates.get_indexer([date_cible])[0]

if indice == -1:
    st.error("Date ou heure indisponible.")
    st.stop()


# ==========================================
# CONSTRUCTION DES POINTS
# ==========================================

valeurs = temperatures[indice]

lats, lons = np.meshgrid(
    latitudes,
    longitudes,
    indexing="ij"
)

selection = (
    masque
    & np.isfinite(valeurs)
)

df = pd.DataFrame({
    "Latitude": lats[selection],
    "Longitude": lons[selection],
    "Temperature": valeurs[selection]
})


# ==========================================
# INDICATEURS
# ==========================================

moyenne = df["Temperature"].mean()
minimum = df["Temperature"].min()
maximum = df["Temperature"].max()

st.subheader("📊 Situation climatique à l'instant sélectionné")

a, b, c, d = st.columns(4)

with a:
    st.metric("Température moyenne", f"{moyenne:.2f} °C")

with b:
    st.metric("Température minimale", f"{minimum:.2f} °C")

with c:
    st.metric("Température maximale", f"{maximum:.2f} °C")

with d:
    st.metric("Mailles disponibles", len(df))


# ==========================================
# CARTE INTERACTIVE
# ==========================================

st.divider()

st.subheader("🗺️ Distribution spatiale de la température")

fig = go.Figure()

# Limites communales

fig.add_trace(
    go.Choropleth(
        geojson=geojson,
        locations=communes["code"],
        z=np.ones(len(communes)),
        featureidkey="properties.code",
        colorscale=[
            [0, "#18384B"],
            [1, "#18384B"]
        ],
        showscale=False,
        marker_line_color="#52758B",
        marker_line_width=0.5,
        opacity=0.28,
        hoverinfo="skip"
    )
)

# Mailles climatiques

fig.add_trace(
    go.Scattergeo(
        lat=df["Latitude"],
        lon=df["Longitude"],
        mode="markers",
        marker=dict(
            size=10,
            color=df["Temperature"],
            colorscale="Turbo",
            cmin=float(df["Temperature"].min()),
            cmax=float(df["Temperature"].max()),
            colorbar=dict(
                title="Température<br>°C",
                thickness=15,
                len=0.75
            ),
            line=dict(
                width=0.6,
                color="#FFFFFF"
            )
        ),
        customdata=df[["Temperature"]].values,
        hovertemplate=(
            "<b>Maille climatique</b><br>"
            "Latitude : %{lat:.2f}°<br>"
            "Longitude : %{lon:.2f}°<br>"
            "Température : %{customdata[0]:.2f} °C"
            "<extra></extra>"
        )
    )
)

fig.update_geos(
    projection_type="mercator",
    fitbounds="locations",
    visible=False,
    bgcolor="#152238"
)

fig.update_layout(
    height=600,
    paper_bgcolor="#0B1120",
    plot_bgcolor="#152238",
    font=dict(color="#E2E8F0"),
    margin=dict(l=0, r=0, t=15, b=0)
)

st.plotly_chart(
    fig,
    width="stretch"
)

st.caption(
    "Chaque point représente une maille ERA5-Land de 0,1° environ. "
    "Les couleurs représentent la température à l'heure choisie. "
    "Les limites administratives proviennent d'OpenStreetMap."
)


# ==========================================
# EXPLORATION D'UNE MAILLE
# ==========================================

st.divider()

st.subheader("🔎 Explorer une maille climatique")

positions = list(zip(*np.where(masque)))

def formater_maille(position):

    i, j = position

    return (
        f"Latitude {latitudes[i]:.1f}° | "
        f"Longitude {longitudes[j]:.1f}°"
    )


maille = st.selectbox(
    "Sélectionner une maille",
    options=positions,
    format_func=formater_maille
)

i, j = maille

serie = pd.Series(
    temperatures[:, i, j],
    index=dates
)

serie_journaliere = serie.resample("D").mean()

df_serie = pd.DataFrame({
    "Date": serie_journaliere.index,
    "Température": serie_journaliere.values
})

fig_serie = px.line(
    df_serie,
    x="Date",
    y="Température",
    markers=True
)

fig_serie.update_traces(
    line=dict(color="#20B8C4", width=3),
    marker=dict(size=6)
)

fig_serie.update_layout(
    height=350,
    paper_bgcolor="#0B1120",
    plot_bgcolor="#152238",
    font=dict(color="#CBD5E1"),
    xaxis_title="Date",
    yaxis_title="Température (°C)",
    yaxis=dict(gridcolor="#263B56"),
    xaxis=dict(showgrid=False)
)

st.plotly_chart(
    fig_serie,
    width="stretch"
)

st.caption(
    "Evolution de la température moyenne journalière "
    "dans la maille sélectionnée."
)


# ==========================================
# INFORMATIONS SCIENTIFIQUES
# ==========================================

with st.expander("À propos des données et des limites"):

    st.markdown("""
    **Source :** Copernicus ERA5-Land.

    **Variable :** température à 2 mètres (`t2m`).

    **Unité :** degrés Celsius après conversion depuis Kelvin.

    **Résolution spatiale :** environ 9 km (0,1°).

    **Période disponible :** janvier 2020.

    **Méthode :** sélection des mailles dont le centre appartient
    à l'emprise géographique de TTA et dont les données sont disponibles.

    **Limite :** une maille climatique ne représente pas directement
    une commune. Les valeurs affichées ne constituent pas des mesures
    météorologiques directes au niveau communal.
    """)


# ==========================================
# PIED DE PAGE
# ==========================================

st.divider()

st.caption(
    "CLARITY | Climate Risk Intelligence | HCP Datathon 2026"
)
