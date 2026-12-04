# Déploiement de la plateforme

## Démonstration (un seul PC, sans serveur de base de données)
    uv run streamlit run dashboard/app.py          # base SQLite : data/clarity.db
    uv run python scripts/update_all.py --project clarity-tta     # mise à jour manuelle

## Serveur (Docker : application + PostgreSQL/PostGIS + mise à jour mensuelle)
1. Installer Docker sur le serveur ; copier le projet (dont `data/`).
2. Créer un compte de service Earth Engine (Google Cloud > IAM > Comptes de service), l'enregistrer pour Earth Engine,
   télécharger sa clé JSON dans `secrets/ee-key.json`.
3. Copier `.env.example` en `.env` et le remplir.
4. `docker compose up -d --build` puis ouvrir http://serveur:8501
5. Le conteneur `updater` lance `update_all.py` chaque mois (le 5). Journal : table `update_log` de la base.

## Ce qui n'est PAS automatique
- Données HCP (population légale, etc.) : à remplacer dans `data/hcp/` à chaque nouvelle publication, puis `build_hcp.py`.
- Limites communales (OpenStreetMap) : à reprendre en cas de nouveau découpage.
- Vérifier les conditions d'usage d'Earth Engine pour un déploiement institutionnel.

## Autre moteur de base de données
Définir `CLARITY_DB_URL`, par exemple `mysql+pymysql://root:@127.0.0.1:3306/clarity` (WAMP).
