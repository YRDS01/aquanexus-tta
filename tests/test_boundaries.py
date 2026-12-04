import geopandas as gpd

fichier = "data/boundaries/tta_communes_osm.geojson"

communes = gpd.read_file(fichier)

print("\n--- IDENTIFICATION ---")

print("Nombre de territoires :", len(communes))
print("Codes uniques :", communes["code"].nunique())
print("Noms uniques :", communes["name_fr"].nunique())

print("\n--- QUALITE ---")

print("Geometries vides :", communes.geometry.is_empty.sum())
print("Geometries invalides :", (~communes.geometry.is_valid).sum())
print("Codes dupliques :", communes["code"].duplicated().sum())

print("\n--- SURFACES ---")

communes = communes.to_crs("EPSG:32630")

communes["surface_km2"] = communes.geometry.area / 1e6

print("Surface minimale :", communes["surface_km2"].min())
print("Surface maximale :", communes["surface_km2"].max())
print("Surface moyenne :", communes["surface_km2"].mean())

print("\n--- ETENDUE GEOGRAPHIQUE ---")

print(communes.total_bounds)

print("\nControle termine.")