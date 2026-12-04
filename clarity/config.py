"""Configuration centrale de CLARITY : chemins, mode de fonctionnement, hypothèses.

Trois modes :
- "real"          : limites communales + série climatique mensuelle présentes -> données réelles
- "needs_climate" : limites présentes mais pas encore de série climatique -> instructions affichées
- "demo"          : aucun fichier -> jeu SYNTHÉTIQUE de démonstration (toujours signalé dans l'interface)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

PATHS = {
    "boundaries": DATA / "boundaries" / "tta_communes_osm.geojson",
    "hcp": DATA / "hcp" / "hcp_communes.csv",
    "climate": DATA / "processed" / "climate_monthly.csv",
    "ndvi": DATA / "external" / "ndvi_monthly.csv",
    "fires": DATA / "external" / "fires_monthly.csv",
    "chirps": DATA / "external" / "chirps_monthly.csv",
    "hcp_detail": DATA / "hcp" / "hcp_detail.csv",
    "osm": DATA / "external" / "osm_features.csv",
    "landcover": DATA / "external" / "landcover.csv",
    "cache": DATA / "cache" / "openmeteo",
    "outputs": DATA / "processed" / "outputs",
}

HORIZONS = (1, 2, 3)   # mois


def detect_mode() -> str:
    forced = os.environ.get("CLARITY_MODE")
    if forced in ("demo", "real"):
        return forced
    has_b = PATHS["boundaries"].exists()
    has_c = PATHS["climate"].exists()
    if has_b and has_c:
        return "real"
    if has_b:
        return "needs_climate"
    return "demo"


# Paramètres du module de décision. Chaque paramètre porte : une valeur centrale, une plage (low-high) utilisée pour
# l'analyse de sensibilité, un statut et sa source. Statuts :
#   « sourcé »              valeur lue dans une publication ou une base officielle ;
#   « dérivé »              calculé à partir de valeurs sourcées (calcul indiqué) ;
#   « levier de décision »  choix du décideur, pas une donnée ;
#   « à valider »           valeur typique de la littérature ou du marché, plage de sensibilité ; à confirmer avec les
#                           services compétents (ORMVA, agences de bassin, ONEE) avant toute conclusion publique.
ASSUMPTIONS = {
    "coverage": dict(value=0.25, low=0.10, high=0.50, unit="", label="Part des surfaces irriguées couverte par l'action",
                     status="levier de décision", note="Choix du décideur (curseur), pas une donnée.",
                     source="Choix du décideur"),
    "irrigated_region_ha": dict(value=85291.0, low=70000.0, high=100000.0, unit="ha",
                                label="Surface irriguée de la région TTA", status="dérivé",
                                note="12 % de la SAU (710 760 ha) en 2018. Répartie entre communes selon les surfaces cultivées "
                                     "(WorldCover) et la verdeur estivale (NDVI MODIS).",
                                source="HCP, Monographie de la région Tanger-Tétouan-Al Hoceïma, éd. 2020 (SAU 2018 et part irriguée 12 %)"),
    "kc_annual": dict(value=0.70, low=0.50, high=0.90, unit="", label="Coefficient cultural moyen annuel (Kc)",
                      status="à valider", note="ETc = Kc × ET0 (FAO-56). Moyenne annuelle d'un assolement irrigué mixte.",
                      source="Allen et al. 1998, FAO Irrigation and Drainage Paper 56 (plage des cultures irriguées)"),
    "irrigation_eff_surface": dict(value=0.60, low=0.50, high=0.70, unit="", label="Efficience d'application, irrigation de surface",
                                   status="à valider", note="Part de l'eau apportée réellement utilisée par la culture.",
                                   source="FAO, Irrigation Water Management: Irrigation Methods, Training Manual 5 (Brouwer et al. 1989)"),
    "irrigation_eff_drip": dict(value=0.90, low=0.80, high=0.95, unit="", label="Efficience d'application, goutte-à-goutte",
                                status="à valider", note="L'économie d'eau du goutte-à-goutte en découle : 1 − eff. surface / eff. goutte-à-goutte.",
                                source="FAO, Irrigation Water Management: Irrigation Methods, Training Manual 5 (Brouwer et al. 1989)"),
    "drip_cost_mad_per_ha": dict(value=22000.0, low=15000.0, high=30000.0, unit="MAD/ha", label="Coût du goutte-à-goutte",
                                 status="dérivé", note="12,3 MMDH investis pour 560 000 ha équipés = environ 22 000 MAD/ha.",
                                 source="Bilan chiffré du Plan Maroc Vert (PNEEI), Médias24, 19/12/2018 (calcul)"),
    "pv_cost_mad_per_kwc": dict(value=11000.0, low=8000.0, high=25000.0, unit="MAD/kWc", label="Coût du photovoltaïque de pompage",
                                status="à valider", note="Plage : de l'ordre du solaire de grande taille à l'estimation FAO de 2014 "
                                                         "(2 500-3 000 USD/kW). Valeur centrale non sourcée localement.",
                                source="FAO / GACSA, Practice brief Solar Irrigation (Lazard 2014) ; à confirmer par devis"),
    "pv_performance_ratio": dict(value=0.75, low=0.70, high=0.85, unit="", label="Ratio de performance PV",
                                 status="à valider", note="Pertes système (câbles, température, onduleur, salissure).",
                                 source="IEA PVPS Task 13 (plage typique) ; 0,746 mesuré en simulation d'un système de pompage"),
    "pv_tilt_gain": dict(value=1.10, low=1.05, high=1.15, unit="", label="Gain d'inclinaison des panneaux",
                         status="à valider", note="Rapport production inclinée / horizontale à ces latitudes.",
                         source="Transposition du rayonnement (Duffie & Beckman) ; à vérifier avec PVGIS"),
    "pump_head_m": dict(value=60.0, low=30.0, high=90.0, unit="m", label="Hauteur manométrique totale",
                        status="à valider", note="Dépend de la profondeur de la nappe de chaque site.",
                        source="FAO / GACSA : hauteurs usuelles jusqu'à environ 70 m ; à fixer avec les agences de bassin"),
    "pump_efficiency": dict(value=0.45, low=0.35, high=0.55, unit="", label="Rendement de la chaîne de pompage",
                            status="à valider", note="Électrique vers hydraulique.",
                            source="Fiches techniques des groupes motopompes ; à confirmer par devis"),
    "domestic_l_per_cap_day": dict(value=100.0, low=80.0, high=120.0, unit="L/hab/j", label="Consommation domestique urbaine",
                                   status="sourcé", note="Plage 80-120 L/hab/j, milieu urbain, données de 2014.",
                                   source="Banque mondiale (2017), Urban water scarcity in Morocco, §4.2"),
    "network_loss_frac": dict(value=0.27, low=0.17, high=0.45, unit="", label="Pertes physiques du réseau d'eau potable",
                              status="sourcé", note="Moyenne urbaine nationale 27 % ; de 17 % (Salé) à 45 % (Fès).",
                              source="Banque mondiale (2017), Urban water scarcity in Morocco, §4.2"),
    "leak_reduction_frac": dict(value=0.26, low=0.15, high=0.40, unit="", label="Part des pertes récupérée",
                                status="dérivé", note="Objectif national : eau non facturée de 20 % en 2030. (27 − 20) / 27 = 26 %.",
                                source="Plan national de l'eau 2015, cité par la Banque mondiale (2017) ; calcul"),
    "leak_cost_mad_per_m3_year": dict(value=10.0, low=10.0, high=27.0, unit="MAD/(m³/an)", label="Investissement de réduction des fuites",
                                      status="dérivé", note="Marrakech : 100 MMAD pour 10 Mm³/an en 2030 = 10 MAD par m³/an ; "
                                                            "avec les investissements continus jusqu'en 2050, jusqu'à environ 27.",
                                      source="Banque mondiale (2017), Urban water scarcity in Morocco, §5.2.1 (calcul)"),
    "water_value_mad_m3": dict(value=4.5, low=3.5, high=9.0, unit="MAD/m³", label="Valeur de l'eau économisée",
                               status="sourcé", note="Coût évité d'approvisionnement : tarif urbain 4,5 (central, prudent), "
                                                     "vente en gros ONEE 3,5, dessalement 9,0 MAD/m³.",
                               source="Banque mondiale (2017), Urban water scarcity in Morocco, §3 et §5.3"),
    "energy_value_mad_kwh": dict(value=1.2, low=0.8, high=2.0, unit="MAD/kWh", label="Valeur de l'énergie de pompage évitée",
                                 status="à valider", note="Coût évité du gasoil, du butane ou du réseau pour pomper. "
                                                          "Le coût de pompage par m³ au Maroc va de 0,74 (réseau) à 1,59 (gasoil) MAD/m³.",
                                 source="PNUD / FEM (2016), cité par CIRAD ; tarif agricole ONEE à confirmer"),
    "grid_emission_kg_kwh": dict(value=0.612, low=0.551, high=0.612, unit="kgCO2/kWh", label="Facteur d'émission évité par le solaire",
                                 status="sourcé", note="Marge combinée du réseau marocain : 0,551 (énergies pilotables), "
                                                       "0,612 (énergies intermittentes dont le solaire).",
                                 source="Harmonized Grid Emission Factor Data Set v2.0, UNFCCC / institutions financières internationales (juillet 2019)"),
}


def assumption_values(overrides=None) -> dict:
    vals = {k: v["value"] for k, v in ASSUMPTIONS.items()}
    if overrides:
        vals.update({k: float(v) for k, v in overrides.items() if k in vals})
    # économie d'eau du goutte-à-goutte : déduite des efficiences d'application (FAO), pas supposée
    vals["drip_water_saving"] = 1.0 - vals["irrigation_eff_surface"] / vals["irrigation_eff_drip"]
    return vals
