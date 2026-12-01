"""Aeolus dataset schema, strict cutoff allowlists, UTC alignment, and loaders.

Grounded in Xu et al., "Aeolus: A Multi-structural Flight Delay Dataset"
(NeurIPS 2025, Flnny/Delay-data, Kaggle: flnny123/mfddmulti-modal-flight-delay-dataset).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np


# Columns strictly observable for target flight f at t_cut = sched_dep - 60 min
TARGET_ALLOWED_SCHEDULE_COLS = [
    "FL_DATE",
    "OP_CARRIER",
    "OP_CARRIER_FL_NUM",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
    "O_LATITUDE",
    "O_LONGITUDE",
    "D_LATITUDE",
    "D_LONGITUDE",
]

# Optional weather columns (excluded by default for strict cutoff purity; toggleable ablation)
OPTIONAL_WEATHER_COLS = [
    "O_TEMP",
    "O_PRCP",
    "O_WSPD",
    "D_TEMP",
    "D_PRCP",
    "D_WSPD",
]

# Columns FORBIDDEN as target flight inputs (post-cutoff outcomes);
# DEP_DELAY and ARR_DELAY are used ONLY for causal historical bins whose
# actual_dep_utc / actual_arr_utc <= bin_boundary_utc, and ARR_DELAY as label.
POST_CUTOFF_COLS = [
    "DEP_TIME",
    "DEP_DELAY",
    "TAXI_OUT",
    "WHEELS_OFF",
    "WHEELS_ON",
    "TAXI_IN",
    "ARR_TIME",
    "ARR_DELAY",
    "ACTUAL_ELAPSED_TIME",
    "AIR_TIME",
]

# Exact standard UTC offsets (hours) for major U.S. airports; fallback uses longitude.
MAJOR_US_AIRPORT_STD_UTC_OFFSET: Dict[str, int] = {
    # Eastern (UTC-5)
    "ATL": -5, "BOS": -5, "BWI": -5, "CLT": -5, "CVG": -5, "DCA": -5,
    "DTW": -5, "EWR": -5, "FLL": -5, "IAD": -5, "IND": -5, "JFK": -5,
    "LGA": -5, "MCO": -5, "MIA": -5, "PHL": -5, "PIT": -5, "RDU": -5,
    "TPA": -5, "CLE": -5, "CMH": -5, "JAX": -5, "RSW": -5, "PBI": -5,
    # Central (UTC-6)
    "AUS": -6, "BNA": -6, "DAL": -6, "DFW": -6, "HOU": -6, "IAH": -6,
    "MCI": -6, "MDW": -6, "MEM": -6, "MKE": -6, "MSP": -6, "MSY": -6,
    "ORD": -6, "SAT": -6, "STL": -6, "OKC": -6, "OMA": -6, "TUL": -6,
    # Mountain (UTC-7)
    "ABQ": -7, "BOI": -7, "DEN": -7, "ELP": -7, "PHX": -7, "SLC": -7, "TUS": -7,
    # Pacific (UTC-8)
    "BUR": -8, "LAS": -8, "LAX": -8, "OAK": -8, "ONT": -8, "PDX": -8,
    "SAN": -8, "SEA": -8, "SFO": -8, "SJC": -8, "SMF": -8, "SNA": -8,
    # Alaska / Hawaii
    "ANC": -9, "FAI": -9, "JNU": -9, "HNL": -10, "OGG": -10, "KOA": -10, "LIH": -10,
    # Puerto Rico / USVI
    "SJU": -4, "STT": -4,
}


def estimate_utc_offset_minutes(
    airport_codes: np.ndarray,
    longitudes: np.ndarray,
    months: np.ndarray,
) -> np.ndarray:
    """Estimate local-to-UTC offset in minutes (UTC = local - offset).

    Uses exact standard offset for major U.S. hubs and longitude-band fallback
    for smaller airports, plus approximate U.S. DST (+60 min in Apr-Oct,
    excluding AZ/HI/PR).
    """
    n = len(airport_codes)
    std_hours = np.empty(n, dtype=np.float32)
    no_dst_airports = {"PHX", "TUS", "HNL", "OGG", "KOA", "LIH", "SJU", "STT"}
    is_no_dst = np.zeros(n, dtype=bool)

    unique_codes, inv = np.unique(airport_codes, return_inverse=True)
    # Compute mean longitude per unique code for fallback
    code_std = np.empty(len(unique_codes), dtype=np.float32)
    code_no_dst = np.zeros(len(unique_codes), dtype=bool)
    for i, code in enumerate(unique_codes):
        c_str = str(code)
        if c_str in MAJOR_US_AIRPORT_STD_UTC_OFFSET:
            code_std[i] = float(MAJOR_US_AIRPORT_STD_UTC_OFFSET[c_str])
        else:
            lon = float(np.nanmedian(longitudes[inv == i]))
            if np.isnan(lon):
                code_std[i] = -6.0
            else:
                code_std[i] = float(np.clip(np.round(lon / 15.0), -10.0, -4.0))
        if c_str in no_dst_airports:
            code_no_dst[i] = True

    std_hours = code_std[inv]
    is_no_dst = code_no_dst[inv]
    # Approximate US DST (April through October; exact 2nd Sun Mar - 1st Sun Nov is close)
    dst_hours = np.where((months >= 4) & (months <= 10) & (~is_no_dst), 1.0, 0.0)
    return ((std_hours + dst_hours) * 60.0).astype(np.float64)


def haversine_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Vectorized Haversine distance in kilometers."""
    r = 6371.0
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


@dataclass
class RawFlightRecords:
    """Columnar NumPy representation of a year's Aeolus flights (pandas-free core)."""

    carrier: np.ndarray          # str (N,)
    origin: np.ndarray           # str (N,)
    dest: np.ndarray             # str (N,)
    sched_dep_utc: np.ndarray    # float64 UTC epoch minutes (N,)
    sched_arr_utc: np.ndarray    # float64 UTC epoch minutes (N,)
    actual_dep_utc: np.ndarray   # float64 UTC epoch minutes, NaN if missing (N,)
    actual_arr_utc: np.ndarray   # float64 UTC epoch minutes, NaN if missing (N,)
    dep_delay: np.ndarray        # float32 minutes, NaN if missing (N,)
    arr_delay: np.ndarray        # float32 minutes, NaN if missing (N,)
    crs_elapsed: np.ndarray      # float32 minutes (N,)
    local_dep_min: np.ndarray    # float32 [0, 1440) (N,)
    local_arr_min: np.ndarray    # float32 [0, 1440) (N,)
    month: np.ndarray            # int16 1..12 (N,)
    day_of_week: np.ndarray      # int16 0..6 (N,)
    o_lat: np.ndarray            # float32 (N,)
    o_lon: np.ndarray            # float32 (N,)
    d_lat: np.ndarray            # float32 (N,)
    d_lon: np.ndarray            # float32 (N,)
    weather: Optional[np.ndarray] = None  # float32 (N, 6) if use_weather=True

    @property
    def num_flights(self) -> int:
        return len(self.carrier)


def _parse_hhmm_or_datetime_minutes(series) -> np.ndarray:
    """Parse Aeolus time columns which may be 'YYYY-MM-DD HH:MM:SS', 'HH:MM', or numeric HHMM."""
    import pandas as pd

    if pd.api.types.is_numeric_dtype(series):
        vals = series.fillna(0).astype(np.int64).to_numpy()
        hours = (vals // 100) % 24
        mins = vals % 100
        return (hours * 60 + mins).astype(np.float32)

    s = series.astype(str).str.strip()
    dt = pd.to_datetime(s, errors="coerce")
    if dt.notna().mean() > 0.5:
        return (dt.dt.hour.fillna(0) * 60 + dt.dt.minute.fillna(0)).to_numpy(dtype=np.float32)

    # Fallback: strip colons and parse HHMM
    digits = pd.to_numeric(s.str.replace(":", "", regex=False), errors="coerce").fillna(0).astype(np.int64).to_numpy()
    return (((digits // 100) % 24) * 60 + (digits % 100)).astype(np.float32)


def load_aeolus_csv(
    csv_path: str | Path,
    use_weather: bool = False,
    max_days: Optional[int] = None,
) -> RawFlightRecords:
    """Load an Aeolus `flight_with_weather_YYYY.csv` into RawFlightRecords.

    Handles both full timestamp strings and HHMM formats observed in Aeolus scripts.
    """
    import pandas as pd

    wanted = set(TARGET_ALLOWED_SCHEDULE_COLS + ["DEP_DELAY", "ARR_DELAY", "MONTH", "DAY_OF_WEEK"])
    if use_weather:
        wanted.update(OPTIONAL_WEATHER_COLS)

    # Inspect header first so we only read columns that exist in the file
    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    usecols = [c for c in header if c in wanted]

    df = pd.read_csv(csv_path, usecols=usecols, low_memory=False)
    df["FL_DATE"] = pd.to_datetime(df["FL_DATE"], errors="coerce")
    df = df.dropna(subset=["FL_DATE", "OP_CARRIER", "ORIGIN", "DEST", "CRS_DEP_TIME"]).reset_index(drop=True)

    if max_days is not None and len(df) > 0:
        min_date = df["FL_DATE"].min()
        cutoff_date = min_date + pd.Timedelta(days=max_days)
        df = df[df["FL_DATE"] < cutoff_date].reset_index(drop=True)

    local_dep_min = _parse_hhmm_or_datetime_minutes(df["CRS_DEP_TIME"])
    if "CRS_ARR_TIME" in df.columns:
        local_arr_min = _parse_hhmm_or_datetime_minutes(df["CRS_ARR_TIME"])
    else:
        local_arr_min = (local_dep_min + df["CRS_ELAPSED_TIME"].fillna(120.0).to_numpy(dtype=np.float32)) % 1440.0

    crs_elapsed = pd.to_numeric(df.get("CRS_ELAPSED_TIME", 120.0), errors="coerce").fillna(120.0).to_numpy(dtype=np.float32)
    crs_elapsed = np.clip(crs_elapsed, 15.0, 900.0)

    dep_delay = pd.to_numeric(df["DEP_DELAY"], errors="coerce").to_numpy(dtype=np.float32)
    arr_delay = pd.to_numeric(df["ARR_DELAY"], errors="coerce").to_numpy(dtype=np.float32)

    month = df["FL_DATE"].dt.month.to_numpy(dtype=np.int16)
    day_of_week = df["FL_DATE"].dt.dayofweek.to_numpy(dtype=np.int16)

    o_lat = pd.to_numeric(df.get("O_LATITUDE", 39.0), errors="coerce").fillna(39.0).to_numpy(dtype=np.float32)
    o_lon = pd.to_numeric(df.get("O_LONGITUDE", -95.0), errors="coerce").fillna(-95.0).to_numpy(dtype=np.float32)
    d_lat = pd.to_numeric(df.get("D_LATITUDE", 39.0), errors="coerce").fillna(39.0).to_numpy(dtype=np.float32)
    d_lon = pd.to_numeric(df.get("D_LONGITUDE", -95.0), errors="coerce").fillna(-95.0).to_numpy(dtype=np.float32)

    origin = df["ORIGIN"].astype(str).to_numpy()
    dest = df["DEST"].astype(str).to_numpy()
    carrier = df["OP_CARRIER"].astype(str).to_numpy()

    # Convert FL_DATE (midnight local) + local_dep_min -> UTC epoch minutes
    date_epoch_min = (df["FL_DATE"].astype("int64").to_numpy() // (60 * 10**9)).astype(np.float64)
    utc_offset_min = estimate_utc_offset_minutes(origin, o_lon, month)
    # UTC = local - utc_offset (since US offsets are negative, e.g. -300 -> UTC = local + 300)
    sched_dep_utc = date_epoch_min + local_dep_min.astype(np.float64) - utc_offset_min
    sched_arr_utc = sched_dep_utc + crs_elapsed.astype(np.float64)
    actual_dep_utc = sched_dep_utc + dep_delay.astype(np.float64)
    actual_arr_utc = sched_arr_utc + arr_delay.astype(np.float64)

    weather = None
    if use_weather:
        w_cols = []
        for col in OPTIONAL_WEATHER_COLS:
            if col in df.columns:
                w_cols.append(pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32))
            else:
                w_cols.append(np.zeros(len(df), dtype=np.float32))
        weather = np.stack(w_cols, axis=1)

    return RawFlightRecords(
        carrier=carrier,
        origin=origin,
        dest=dest,
        sched_dep_utc=sched_dep_utc,
        sched_arr_utc=sched_arr_utc,
        actual_dep_utc=actual_dep_utc,
        actual_arr_utc=actual_arr_utc,
        dep_delay=dep_delay,
        arr_delay=arr_delay,
        crs_elapsed=crs_elapsed,
        local_dep_min=local_dep_min,
        local_arr_min=local_arr_min,
        month=month,
        day_of_week=day_of_week,
        o_lat=o_lat,
        o_lon=o_lon,
        d_lat=d_lat,
        d_lon=d_lon,
        weather=weather,
    )


def generate_synthetic_aeolus(
    year: int = 2022,
    num_days: int = 14,
    num_airports: int = 20,
    num_carriers: int = 6,
    flights_per_day: int = 400,
    seed: int = 42,
    use_weather: bool = False,
) -> RawFlightRecords:
    """Generate realistic synthetic Aeolus data with airport + airline delay propagation.

    Includes:
      - Latent airport congestion waves propagating to neighboring airports
      - Latent airline operational shocks propagating along carrier hub flows
      - Realistic overdue departures, diurnal cycles, and arrival-delay correlation
    """
    rng = np.random.default_rng(seed + year)

    airports = np.array([
        "ATL", "ORD", "DFW", "DEN", "LAX", "JFK", "SFO", "SEA", "LAS", "MCO",
        "CLT", "MIA", "PHX", "EWR", "BOS", "MSP", "DTW", "PHL", "LGA", "BWI",
        "SLC", "DCA", "IAD", "SAN", "TPA", "BNA", "AUS", "MDW", "HNL", "PDX",
    ][:num_airports])
    carriers = np.array(["DL", "UA", "AA", "WN", "B6", "AS", "NK", "F9"][:num_carriers])

    # Spread airport coords across continental US
    apt_lat = rng.uniform(26.0, 47.0, size=num_airports).astype(np.float32)
    apt_lon = rng.uniform(-122.0, -71.0, size=num_airports).astype(np.float32)

    # Latent hourly airport & airline stress processes (AR(1) + spatial/hub coupling)
    n_hours = num_days * 24
    apt_stress = np.zeros((n_hours, num_airports), dtype=np.float32)
    air_stress = np.zeros((n_hours, num_carriers), dtype=np.float32)
    for h in range(1, n_hours):
        apt_stress[h] = 0.72 * apt_stress[h - 1] + rng.normal(0.0, 6.0, size=num_airports)
        # Occasional regional weather storm at 1-2 airports
        if rng.random() < 0.08:
            storm_apt = rng.integers(0, num_airports)
            apt_stress[h, storm_apt] += rng.uniform(20.0, 45.0)
        air_stress[h] = 0.75 * air_stress[h - 1] + rng.normal(0.0, 5.0, size=num_carriers)
        if rng.random() < 0.05:
            shock_car = rng.integers(0, num_carriers)
            air_stress[h, shock_car] += rng.uniform(18.0, 40.0)

    n_total = num_days * flights_per_day
    # Base epoch for Jan 1 of `year` in UTC minutes
    base_epoch_min = float((year - 1970) * 365 * 1440)

    day_idx = np.repeat(np.arange(num_days), flights_per_day)
    local_dep_min = rng.uniform(330.0, 1380.0, size=n_total).astype(np.float32)  # 05:30 - 23:00
    crs_elapsed = rng.uniform(60.0, 320.0, size=n_total).astype(np.float32)

    c_idx = rng.integers(0, num_carriers, size=n_total)
    # Give each carrier a preferred hub subset so carrier-airport cells are realistic
    o_idx = np.empty(n_total, dtype=np.int64)
    d_idx = np.empty(n_total, dtype=np.int64)
    for ci in range(num_carriers):
        mask = c_idx == ci
        m_cnt = int(mask.sum())
        # Hub-skewed weights for carrier ci
        w = np.ones(num_airports, dtype=np.float64)
        w[ci % num_airports] = 6.0
        w[(ci + 1) % num_airports] = 3.5
        w /= w.sum()
        o_idx[mask] = rng.choice(num_airports, size=m_cnt, p=w)
        d_idx[mask] = rng.choice(num_airports, size=m_cnt, p=w)
    same = o_idx == d_idx
    d_idx[same] = (d_idx[same] + 1) % num_airports

    month = np.clip(1 + (day_idx // 30), 1, 12).astype(np.int16)
    day_of_week = (day_idx % 7).astype(np.int16)

    sched_dep_utc = base_epoch_min + day_idx * 1440.0 + local_dep_min.astype(np.float64) + 300.0
    sched_arr_utc = sched_dep_utc + crs_elapsed.astype(np.float64)

    hour_idx = np.clip(((sched_dep_utc - base_epoch_min) // 60).astype(np.int64), 0, n_hours - 1)
    arr_hour_idx = np.clip(((sched_arr_utc - base_epoch_min) // 60).astype(np.int64), 0, n_hours - 1)

    # Generate delays driven by origin airport, dest airport, and carrier stress
    diurnal = 6.0 * np.sin((local_dep_min - 480.0) / 1440.0 * np.pi)
    dep_delay = (
        0.55 * apt_stress[hour_idx, o_idx]
        + 0.45 * air_stress[hour_idx, c_idx]
        + diurnal
        + rng.normal(2.0, 8.0, size=n_total)
    ).astype(np.float32)
    arr_delay = (
        0.75 * dep_delay
        + 0.35 * apt_stress[arr_hour_idx, d_idx]
        + 0.20 * air_stress[arr_hour_idx, c_idx]
        + rng.normal(-2.0, 7.0, size=n_total)
    ).astype(np.float32)

    # Simulate ~1.5% missing/cancelled flights (NaN delays)
    cancel_mask = rng.random(n_total) < 0.015
    dep_delay[cancel_mask] = np.nan
    arr_delay[cancel_mask] = np.nan

    actual_dep_utc = sched_dep_utc + dep_delay.astype(np.float64)
    actual_arr_utc = sched_arr_utc + arr_delay.astype(np.float64)

    weather = rng.normal(0.0, 1.0, size=(n_total, 6)).astype(np.float32) if use_weather else None

    return RawFlightRecords(
        carrier=carriers[c_idx],
        origin=airports[o_idx],
        dest=airports[d_idx],
        sched_dep_utc=sched_dep_utc,
        sched_arr_utc=sched_arr_utc,
        actual_dep_utc=actual_dep_utc,
        actual_arr_utc=actual_arr_utc,
        dep_delay=dep_delay,
        arr_delay=arr_delay,
        crs_elapsed=crs_elapsed,
        local_dep_min=local_dep_min,
        local_arr_min=(local_dep_min + crs_elapsed) % 1440.0,
        month=month,
        day_of_week=day_of_week,
        o_lat=apt_lat[o_idx],
        o_lon=apt_lon[o_idx],
        d_lat=apt_lat[d_idx],
        d_lon=apt_lon[d_idx],
        weather=weather,
    )
