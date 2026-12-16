"""Small geometry helpers shared by every script."""
import numpy as np

EARTH_RADIUS_KM = 6371.0088


def latlon_to_xyz(lat, lon):
    """Degrees -> unit vectors on the sphere, shape (N, 3)."""
    lat = np.radians(np.asarray(lat, dtype=np.float64))
    lon = np.radians(np.asarray(lon, dtype=np.float64))
    return np.stack([np.cos(lat) * np.cos(lon),
                     np.cos(lat) * np.sin(lon),
                     np.sin(lat)], axis=-1)


def xyz_to_latlon(xyz):
    """Vectors (any length) -> (lat, lon) in degrees."""
    xyz = np.asarray(xyz, dtype=np.float64)
    xyz = xyz / np.clip(np.linalg.norm(xyz, axis=-1, keepdims=True), 1e-12, None)
    lat = np.degrees(np.arcsin(np.clip(xyz[..., 2], -1, 1)))
    lon = np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0]))
    return lat, lon


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. Works element-wise with broadcasting."""
    lat1, lon1, lat2, lon2 = map(lambda a: np.radians(np.asarray(a, dtype=np.float64)),
                                 (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def geoscore(dist_km):
    """GeoGuessr-style score used in the OSV-5M paper: 5000 * exp(-d / 1492.7)."""
    return 5000.0 * np.exp(-np.asarray(dist_km) / 1492.7)


# Accuracy thresholds in km: street, city, region, country, continent.
THRESHOLDS_KM = [1, 25, 200, 750, 2500]
