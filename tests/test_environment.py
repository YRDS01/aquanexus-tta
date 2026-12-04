
import geopandas as gpd
import xarray as xr
import numpy as np

from shapely.geometry import box
from sklearn.linear_model import LinearRegression


# 1. Test GeoPandas
g = gpd.GeoDataFrame(
    {"territoire": ["Test"]},
    geometry=[box(-5, 34, -4.9, 34.1)],
    crs="EPSG:4326"
)

p = g.to_crs("EPSG:32630")

print("GeoPandas :", p.crs)
print("Surface projetee :", round(p.geometry.area.iloc[0], 2), "m2")


# 2. Test Xarray
d = xr.DataArray(
    np.array([[12, 15], [18, 20]]),
    dims=["latitude", "longitude"]
)

print("Xarray :", d.shape)


# 3. Test Machine Learning
m = LinearRegression()

m.fit(
    [[1], [2], [3]],
    [2, 4, 6]
)

prediction = m.predict([[4]])

print("IA - prediction :", prediction[0])


# 4. Resultat
print("\nTous les tests fonctionnels sont reussis !")
