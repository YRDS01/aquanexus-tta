"""Connexion à Google Earth Engine : compte personnel (poste de travail) ou compte de service (serveur, sans intervention).

Serveur : définir GEE_SERVICE_ACCOUNT (adresse du compte de service) et GEE_KEY_FILE (chemin de sa clé JSON).
"""
import os


def init_ee(project: str):
    import ee
    sa, key = os.environ.get("GEE_SERVICE_ACCOUNT"), os.environ.get("GEE_KEY_FILE")
    if sa and key:
        ee.Initialize(ee.ServiceAccountCredentials(sa, key), project=project)
    else:
        ee.Initialize(project=project)
    return ee
