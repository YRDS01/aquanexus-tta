
# CLARITY — Contrôle qualité des données ERA5-Land

## Source
ERA5-Land hourly data

## Fichier testé
data/raw/climate/era5land_2020_01.nc

## Variable
- Nom : tp
- Signification : Total precipitation
- Unité originale : m
- Type : accumulation
- Résolution temporelle : horaire

## Méthode de conversion
Les cumuls horaires sont reconstruits par différences
successives des accumulations.

Pour 01:00 UTC :
P(h) = tp(h) * 1000

Pour les autres heures :
P(h) = [tp(h) - tp(h-1)] * 1000

Le cumul journalier est obtenu à partir de
la valeur tp à 00:00 UTC du jour suivant.

## Contrôle effectué
Comparaison entre :
- cumul journalier brut ERA5-Land ;
- somme des 24 précipitations horaires reconstruites.

## Résultat
Validation réussie sur le point de grille étudié
(latitude proche de 35.7, longitude proche de -5.9),
pour les journées du 1er au 30 janvier 2020.

Les écarts observés sont de l'ordre de 10^-7 mm
au maximum.

## Limites
- Un seul point de grille a été testé.
- Le cumul du 31 janvier nécessite la donnée du
  1er février à 00:00 UTC.
- La validation météorologique et spatiale reste à faire.
