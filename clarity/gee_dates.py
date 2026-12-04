"""Dernier mois COMPLET disponible dans une collection Earth Engine (évite les moyennes/sommes sur un mois partiel)."""
import pandas as pd


def last_complete_month(collection, slack_days=0) -> pd.Timestamp:
    """Premier jour du dernier mois entièrement couvert par la collection.

    slack_days : pour les composites (MODIS 16 jours), l'horodatage est le DÉBUT du composite : on tolère ce décalage.
    """
    ms = collection.aggregate_max("system:time_start").getInfo()
    last = pd.Timestamp(ms, unit="ms").normalize()
    month = last.to_period("M")
    month_end = month.to_timestamp(how="end").normalize()
    if last + pd.Timedelta(days=slack_days) < month_end:
        month = month - 1
    today = pd.Timestamp.today().normalize()
    month = min(month, today.to_period("M") - 1)          # jamais le mois en cours
    return month.to_timestamp()
