"""Geographic distance and temporal proximity scoring helpers."""

import math
from datetime import datetime, timezone

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * (math.sin(d_lambda / 2.0) ** 2)
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return round(EARTH_RADIUS_KM * c, 4)


def location_proximity_score(distance_km: float, scale_km: float = 10.0) -> float:
    """Convert distance in km to a proximity score in [0.0, 1.0].

    Uses exponential decay so 0 km -> 1.0, ~7 km -> 0.5, and distant items decay smoothly.
    """
    if distance_km < 0:
        raise ValueError("distance_km must be non-negative")
    if scale_km <= 0:
        raise ValueError("scale_km must be positive")
    score = math.exp(-distance_km / scale_km)
    return round(min(1.0, max(0.0, score)), 4)


def hours_between(dt1: datetime, dt2: datetime) -> float:
    """Return absolute hours between two datetimes (naive assumed UTC)."""
    t1 = dt1 if dt1.tzinfo is not None else dt1.replace(tzinfo=timezone.utc)
    t2 = dt2 if dt2.tzinfo is not None else dt2.replace(tzinfo=timezone.utc)
    return round(abs((t1 - t2).total_seconds()) / 3600.0, 4)


def time_proximity_score(
    dt1: datetime, dt2: datetime, max_window_days: int = 30
) -> float:
    """Convert time separation to a proximity score in [0.0, 1.0].

    Returns 0.0 if separated by more than max_window_days.
    """
    if max_window_days <= 0:
        raise ValueError("max_window_days must be positive")
    hours = hours_between(dt1, dt2)
    max_hours = max_window_days * 24.0
    if hours > max_hours:
        return 0.0
    # Smooth decay: 24h apart -> ~0.82, 72h -> ~0.55, 168h (7d) -> ~0.25
    score = math.exp(-hours / 120.0) * (1.0 - (hours / (max_hours * 1.5)))
    return round(min(1.0, max(0.0, score)), 4)

