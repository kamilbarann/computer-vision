"""Mapowanie z panoramy cylindrycznej do obrazu kamery EVK4."""

import numpy as np


PANORAMA_WIDTH = 1280
PANORAMA_HEIGHT = 720
HORIZONTAL_FOV_DEG = 185.0
DEFAULT_HALF_HEIGHT = np.radians(105.0) / 2


def cylindrical_lut(K, D, half_height=DEFAULT_HALF_HEIGHT, *, inverted=False):
    """Wysokość jest współrzędną na walcu o promieniu 1."""
    azimuth = (np.arange(PANORAMA_WIDTH) / PANORAMA_WIDTH - 0.5) * np.radians(HORIZONTAL_FOV_DEG)
    height = (2 * np.arange(PANORAMA_HEIGHT) / PANORAMA_HEIGHT - 1) * half_height
    x, z = np.sin(azimuth), np.cos(azimuth)
    y = (-height if inverted else height)[:, None]
    rho = np.maximum(np.hypot(x, y), 1e-8)
    theta = np.arctan2(rho, z)
    k1, k2, k3, k4 = D.flatten()
    theta_sq = theta ** 2
    radial = theta * (1 + theta_sq * (k1 + theta_sq * (k2 + theta_sq * (k3 + theta_sq * k4)))) / rho
    map_x = K[0, 0] * radial * x + K[0, 2]
    map_y = K[1, 1] * radial * y + K[1, 2]
    return map_x.astype(np.float32), map_y.astype(np.float32)


def inside_sensor(map_x, map_y, image_size):
    width, height = image_size
    return (map_x >= 0) & (map_x <= width - 1) & (map_y >= 0) & (map_y <= height - 1)


def fit_vertical_range(K, D, image_size):
    """Zachowuje azymut i skraca panoramę w pionie, jeśli wychodzi poza matrycę."""
    high = DEFAULT_HALF_HEIGHT
    maps = cylindrical_lut(K, D, high)
    if inside_sensor(*maps, image_size).all():
        return maps, high

    low = 0.0
    maps = cylindrical_lut(K, D, low)
    if not inside_sensor(*maps, image_size).all():
        raise ValueError("Nawet środkowy wiersz panoramy 185° wykracza poza obraz wejściowy")

    for _ in range(14):
        mid = (low + high) / 2
        candidate = cylindrical_lut(K, D, mid)
        if inside_sensor(*candidate, image_size).all():
            low, maps = mid, candidate
        else:
            high = mid
    return maps, low
