# AquaNexus TTA

Plateforme d'aide à la décision sur le **stress hydrique**, les **risques climatiques** et les **énergies renouvelables** pour la région **Tanger-Tétouan-Al Hoceïma** (148 communes, 8 provinces et préfectures).

Projet de l'équipe **CLARITY** pour le Datathon Data-Territoires 2026 (HCP).

## Ce que fait la plateforme

- **Tableau de bord** : indicateurs par commune (sécheresse, stress hydrique, risque d'incendie, dégradation des terres).
- **Prévisions** : prévision par IA (LightGBM quantile + calibration conforme CQR) avec intervalles d'incertitude.
- **Nexus eau-énergie** : besoin en irrigation (FAO-56) et potentiel solaire/éolien.
- **Arbitrage** : choix des actions sous contrainte de budget (optimisation MILP, part minimale de renouvelable).
- **Priorités et robustesse** : classement des communes sur 13+ critères, stabilité testée par 2000 tirages de pondérations.
- **Fiche de décision** : note de synthèse par commune.
- **Méthode et données** : sources, formules, paramètres et leur statut (sourcé, dérivé, levier de décision, à valider).

## Données

| Source | Usage |
|---|---|
| HCP, RGPH 2024 | population, indicateurs socio-économiques |
| ERA5-Land (Google Earth Engine) | température, pluie, humidité du sol, ET0 |
| CHIRPS | pluie (validation croisée avec ERA5-Land) |
| MODIS MOD13Q1 | NDVI |
| NASA FIRMS | feux actifs |
| ESA WorldCover 2021 | occupation du sol |
| OpenStreetMap | limites communales, barrages, cours d'eau, routes |

Période : 01/2000 à 10/2026. Les fichiers de données ne sont pas versionnés (voir `.gitignore`) ; un jeu de données exporté est fourni séparément.

## Méthodes principales

- Stress = Φ(−z), z standardisé par mois calendaire (McKee 1993) ; SPI, SPEI-3, humidité du sol.
- ET0 : Hargreaves-Samani (FAO-56). Besoin d'irrigation : ETc = Kc × ET0, pluie efficace USDA-SCS.
- Priorité : moyenne des rangs sur 3 groupes (aléa, exposition, vulnérabilité) à poids égaux.
- Validation : rétro-test sur sécheresses passées, corrélations ρ = −0,79 (CHIRPS), −0,72 (NDVI), −0,89 (pluie ERA5).

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
streamlit run dashboard/app.py
```

Sans les données, définir `CLARITY_MODE=demo` pour lancer le mode démonstration.

## Reconstruire les données et mettre à jour

```bash
python scripts/build_all.py          # construction complète (nécessite un compte Google Earth Engine)
python scripts/update_all.py         # mise à jour
python scripts/export_dataset.py     # export du jeu de données
```

Base de données : SQLite par défaut ; PostgreSQL/PostGIS via la variable `CLARITY_DB_URL`. Déploiement : voir `README_DEPLOIEMENT.md` (Docker, non testé sur serveur).

## Tests

```bash
pytest
```

## Limites

- Prévision utile surtout à 1 mois (gain d'environ 15 % sur la climatologie) ; peu de gain à 2-3 mois.
- Certains paramètres sont marqués « à valider » avec les ORMVA, l'ONEE et les agences de bassin.
- La commune d'Assilah est exclue (limites OSM non reconstituables).

## Équipe

CLARITY, Datathon Data-Territoires 2026.
