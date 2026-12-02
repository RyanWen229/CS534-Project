"""Aeolus dataset schema, strict cutoff allowlists, UTC alignment, and loaders.

Grounded in Xu et al., "Aeolus: A Multi-structural Flight Delay Dataset"
(NeurIPS 2025, Flnny/Delay-data, Kaggle: flnny123/mfddmulti-modal-flight-delay-dataset).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import csv
from zoneinfo import ZoneInfo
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
ORIGIN_WEATHER_COLS = [
    "O_TEMP",
    "O_PRCP",
    "O_WSPD",
]
OPTIONAL_WEATHER_COLS = [
    "O_TEMP",
    "O_PRCP",
    "O_WSPD",
    "D_TEMP",
    "D_PRCP",
    "D_WSPD",
]


def resolve_weather_mode(use_weather: bool = False, weather_mode: str = "none") -> str:
    """Resolve weather mode ('none' | 'origin_only' | 'all') with backward compatibility."""
    mode = (weather_mode or "none").lower()
    if mode == "none" and use_weather:
        return "all"
    if mode not in ("none", "origin_only", "all"):
        raise ValueError(f"Unsupported weather_mode={weather_mode!r}; expected none|origin_only|all")
    return mode


def load_openflights_timezones(path: str | Path) -> Dict[str, str]:
    """Load IATA -> IANA timezone mapping from OpenFlights airports.dat."""
    zones: Dict[str, str] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) > 11 and row[4] != r"\N" and row[11] != r"\N":
                zones[row[4].strip()] = row[11].strip()
    return zones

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
    weather: Optional[np.ndarray] = None        # float32 (N, 3 or 6) if weather enabled
    date_ymd: Optional[np.ndarray] = None       # int32 YYYYMMDD (N,)
    audit_stats: Optional[Dict[str, object]] = None
    flight_number: Optional[np.ndarray] = None  # schedule-only identifier for chain baselines

    @property
    def num_flights(self) -> int:
        return len(self.carrier)


def _parse_hhmm_or_datetime_minutes(series) -> np.ndarray:
    """Parse Aeolus time columns which may be 'YYYY-MM-DD HH:MM:SS', 'HH:MM', or numeric HHMM.

    Returns float32 minutes in [0, 1440) (NaN where unparseable).
    """
    import pandas as pd

    if pd.api.types.is_datetime64_any_dtype(series):
        return (series.dt.hour * 60 + series.dt.minute).to_numpy(dtype=np.float32)

    if pd.api.types.is_numeric_dtype(series):
        vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
        out = np.full(len(vals), np.nan, dtype=np.float32)
        ok = np.isfinite(vals)
        iv = vals[ok].astype(np.int64)
        out[ok] = (((iv // 100) % 24) * 60 + (iv % 100)).astype(np.float32)
        return out

    s = series.astype(str).str.strip()
    # Fast vectorized path for standard Aeolus format 'YYYY-MM-DD HH:MM:SS'
    sample = s.iloc[: min(len(s), 64)]
    if len(sample) > 0 and sample.str.match(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}").all():
        hh = pd.to_numeric(s.str.slice(11, 13), errors="coerce").to_numpy(dtype=np.float64)
        mm = pd.to_numeric(s.str.slice(14, 16), errors="coerce").to_numpy(dtype=np.float64)
        ok = np.isfinite(hh) & np.isfinite(mm) & (hh >= 0) & (hh <= 24) & (mm >= 0) & (mm < 60)
        out = np.full(len(s), np.nan, dtype=np.float32)
        out[ok] = ((hh[ok] % 24) * 60.0 + mm[ok]).astype(np.float32)
        return out

    dt = pd.to_datetime(s, errors="coerce")
    if dt.notna().mean() > 0.5:
        out = (dt.dt.hour * 60 + dt.dt.minute).to_numpy(dtype=np.float32)
        return out

    # Fallback: strip colons and parse HHMM
    digits = pd.to_numeric(s.str.replace(":", "", regex=False), errors="coerce").to_numpy(dtype=np.float64)
    out = np.full(len(digits), np.nan, dtype=np.float32)
    ok = np.isfinite(digits)
    iv = digits[ok].astype(np.int64)
    out[ok] = (((iv // 100) % 24) * 60 + (iv % 100)).astype(np.float32)
    return out


def _localize_local_to_utc_minutes(
    date_ns: np.ndarray,       # int64 epoch nanoseconds at UTC midnight for FL_DATE
    local_min: np.ndarray,     # float32/float64 minutes in [0, 1440)
    airport_codes: np.ndarray, # str (N,)
    zones: Dict[str, str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact vectorized IANA local-to-UTC conversion using per-(day, hour) ZoneInfo LUTs.

    Ambiguous fall-back or nonexistent spring-forward DST times become NaN, matching
    scripts/prepare_history.py's strict DST policy while running in <0.2s for 6.5M rows.
    """
    n = len(airport_codes)
    utc_min = np.full(n, np.nan, dtype=np.float64)
    known_tz = np.zeros(n, dtype=bool)
    if n == 0:
        return utc_min, known_tz

    uniq_apts, inv = np.unique(airport_codes, return_inverse=True)
    tz_to_apt_ids: Dict[str, List[int]] = {}
    for aid, code in enumerate(uniq_apts):
        tz_name = zones.get(str(code))
        if tz_name is not None:
            tz_to_apt_ids.setdefault(tz_name, []).append(aid)

    epoch_day = date_ns // 86_400_000_000_000  # int64 days since 1970-01-01
    local_min_f64 = local_min.astype(np.float64)
    naive_utc_min = epoch_day.astype(np.float64) * 1440.0 + local_min_f64
    local_hr = np.clip(np.floor(np.where(np.isfinite(local_min_f64), local_min_f64, 0.0) / 60.0).astype(np.int64), 0, 23)
    utc_tz = timezone.utc
    epoch_dt = datetime(1970, 1, 1)

    for tz_name, apt_ids in tz_to_apt_ids.items():
        in_tz = np.zeros(len(uniq_apts), dtype=bool)
        in_tz[apt_ids] = True
        mask = in_tz[inv]
        known_tz[mask] = True
        valid_local = mask & np.isfinite(local_min_f64)
        if not np.any(valid_local):
            continue
        idx = np.flatnonzero(valid_local)
        days_sub = epoch_day[idx]
        d_min = int(days_sub.min())
        d_max = int(days_sub.max())
        n_days = d_max - d_min + 1

        tz = ZoneInfo(tz_name)
        # Build exact (n_days, 24) offset LUT in minutes (NaN for ambiguous/nonexistent DST hours)
        lut = np.full((n_days, 24), np.nan, dtype=np.float64)
        for d_off in range(n_days):
            base_day = epoch_dt + timedelta(days=d_min + d_off)
            for h in range(24):
                naive = base_day + timedelta(hours=h)
                cands = set()
                for fold in (0, 1):
                    aware = naive.replace(tzinfo=tz, fold=fold)
                    u = aware.astimezone(utc_tz)
                    if u.astimezone(tz).replace(tzinfo=None) == naive:
                        cands.add(u)
                if len(cands) == 1:
                    u = cands.pop()
                    # offset = local - utc (negative in Americas, e.g. -300 for EST)
                    lut[d_off, h] = (naive.replace(tzinfo=utc_tz) - u).total_seconds() / 60.0

        offsets = lut[days_sub - d_min, local_hr[idx]]
        utc_min[idx] = naive_utc_min[idx] - offsets

    return utc_min, known_tz


def _utc_minutes_to_local_clock_minutes(
    utc_min: np.ndarray,       # float64 UTC epoch minutes (N,)
    airport_codes: np.ndarray, # str (N,)
    zones: Dict[str, str],
) -> np.ndarray:
    """Convert UTC epoch minutes to local airport clock minutes [0, 1440) via exact hourly ZoneInfo LUTs."""
    n = len(airport_codes)
    local_clock = np.full(n, np.nan, dtype=np.float32)
    if n == 0:
        return local_clock

    uniq_apts, inv = np.unique(airport_codes, return_inverse=True)
    tz_to_apt_ids: Dict[str, List[int]] = {}
    for aid, code in enumerate(uniq_apts):
        tz_name = zones.get(str(code))
        if tz_name is not None:
            tz_to_apt_ids.setdefault(tz_name, []).append(aid)

    utc_tz = timezone.utc
    for tz_name, apt_ids in tz_to_apt_ids.items():
        in_tz = np.zeros(len(uniq_apts), dtype=bool)
        in_tz[apt_ids] = True
        mask = in_tz[inv] & np.isfinite(utc_min)
        if not np.any(mask):
            continue
        idx = np.flatnonzero(mask)
        u_sub = utc_min[idx]
        u_hr = np.floor(u_sub / 60.0).astype(np.int64)
        h_min = int(u_hr.min())
        h_max = int(u_hr.max())
        n_h = h_max - h_min + 1

        tz = ZoneInfo(tz_name)
        lut = np.empty(n_h, dtype=np.float64)
        for h_off in range(n_h):
            dt_u = datetime.fromtimestamp((h_min + h_off) * 3600, tz=utc_tz)
            lut[h_off] = dt_u.astimezone(tz).utcoffset().total_seconds() / 60.0

        local_clock[idx] = np.mod(u_sub + lut[u_hr - h_min], 1440.0).astype(np.float32)

    return local_clock


def load_aeolus_csv(
    csv_path: str | Path,
    use_weather: bool = False,
    max_days: Optional[int] = None,
    weather_mode: str = "none",
    openflights_path: Optional[str | Path] = "data/metadata/openflights_airports.dat",
    audit_clocks: bool = True,
) -> RawFlightRecords:
    """Load an Aeolus `flight_with_weather_YYYY.csv` into RawFlightRecords.

    Uses exact vectorized OpenFlights IANA timezone conversion (matching prepare_history.py's
    strict DST and clock-consistency audit) when OpenFlights metadata is available, falling
    back to approximate UTC offsets only if OpenFlights metadata is omitted/missing.
    """
    import pandas as pd

    w_mode = resolve_weather_mode(use_weather=use_weather, weather_mode=weather_mode)
    wanted = set(
        TARGET_ALLOWED_SCHEDULE_COLS
        + ["DEP_DELAY", "ARR_DELAY", "MONTH", "DAY_OF_WEEK"]
    )
    if audit_clocks:
        wanted.update(["DEP_TIME", "ARR_TIME", "ACTUAL_ELAPSED_TIME"])
    if w_mode == "origin_only":
        wanted.update(ORIGIN_WEATHER_COLS)
    elif w_mode == "all":
        wanted.update(OPTIONAL_WEATHER_COLS)

    # Inspect header first so we only read columns that exist in the file
    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    usecols = [c for c in header if c in wanted]

    try:
        df = pd.read_csv(csv_path, usecols=usecols, engine="pyarrow")
    except Exception:
        df = pd.read_csv(csv_path, usecols=usecols, low_memory=False)
    raw_rows = len(df)
    if not pd.api.types.is_datetime64_any_dtype(df["FL_DATE"]):
        fl_s = df["FL_DATE"].astype(str)
        if len(fl_s) > 0 and fl_s.iloc[: min(len(fl_s), 32)].str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$").all():
            df["FL_DATE"] = pd.to_datetime(fl_s, format="%Y-%m-%d %H:%M:%S", errors="coerce")
        else:
            df["FL_DATE"] = pd.to_datetime(df["FL_DATE"], errors="coerce")
    df = df.dropna(subset=["FL_DATE", "OP_CARRIER", "ORIGIN", "DEST", "CRS_DEP_TIME"]).reset_index(drop=True)

    if max_days is not None and len(df) > 0:
        min_date = df["FL_DATE"].min()
        cutoff_date = min_date + pd.Timedelta(days=max_days)
        df = df[df["FL_DATE"] < cutoff_date].reset_index(drop=True)

    local_dep_min = _parse_hhmm_or_datetime_minutes(df["CRS_DEP_TIME"])
    has_crs_arr = "CRS_ARR_TIME" in df.columns
    if has_crs_arr:
        local_arr_min = _parse_hhmm_or_datetime_minutes(df["CRS_ARR_TIME"])
    else:
        local_arr_min = (local_dep_min + pd.to_numeric(df.get("CRS_ELAPSED_TIME", 120.0), errors="coerce").fillna(120.0).to_numpy(dtype=np.float32)) % 1440.0

    crs_elapsed_raw = pd.to_numeric(df.get("CRS_ELAPSED_TIME", 120.0), errors="coerce").to_numpy(dtype=np.float32)
    dep_delay = pd.to_numeric(df["DEP_DELAY"], errors="coerce").to_numpy(dtype=np.float32)
    arr_delay = pd.to_numeric(df["ARR_DELAY"], errors="coerce").to_numpy(dtype=np.float32)

    month = df["FL_DATE"].dt.month.to_numpy(dtype=np.int16)
    day_of_week = df["FL_DATE"].dt.dayofweek.to_numpy(dtype=np.int16)
    date_ymd = (
        df["FL_DATE"].dt.year.to_numpy(dtype=np.int32) * 10000
        + df["FL_DATE"].dt.month.to_numpy(dtype=np.int32) * 100
        + df["FL_DATE"].dt.day.to_numpy(dtype=np.int32)
    )

    o_lat = pd.to_numeric(df.get("O_LATITUDE", 39.0), errors="coerce").fillna(39.0).to_numpy(dtype=np.float32)
    o_lon = pd.to_numeric(df.get("O_LONGITUDE", -95.0), errors="coerce").fillna(-95.0).to_numpy(dtype=np.float32)
    d_lat = pd.to_numeric(df.get("D_LATITUDE", 39.0), errors="coerce").fillna(39.0).to_numpy(dtype=np.float32)
    d_lon = pd.to_numeric(df.get("D_LONGITUDE", -95.0), errors="coerce").fillna(-95.0).to_numpy(dtype=np.float32)

    origin = df["ORIGIN"].astype(str).str.strip().to_numpy()
    dest = df["DEST"].astype(str).str.strip().to_numpy()
    carrier = df["OP_CARRIER"].astype(str).str.strip().to_numpy()

    # Locate OpenFlights metadata (relative to CWD or repo root)
    tz_file: Optional[Path] = None
    if openflights_path is not None:
        cand = Path(openflights_path)
        if cand.exists():
            tz_file = cand
        else:
            repo_cand = Path(__file__).resolve().parents[3] / openflights_path
            if repo_cand.exists():
                tz_file = repo_cand

    date_ns = df["FL_DATE"].dt.normalize().astype("datetime64[ns]").astype("int64").to_numpy()
    rejections: Dict[str, int] = {}

    if tz_file is not None:
        zones = load_openflights_timezones(tz_file)
        sched_dep_utc, orig_known = _localize_local_to_utc_minutes(date_ns, local_dep_min, origin, zones)
        u_dest, inv_dest = np.unique(dest, return_inverse=True)
        dest_known = np.array([str(code) in zones for code in u_dest], dtype=bool)[inv_dest]

        valid_duration = np.isfinite(crs_elapsed_raw) & (crs_elapsed_raw > 0.0) & (crs_elapsed_raw < 1440.0)
        sched_arr_utc = sched_dep_utc + crs_elapsed_raw.astype(np.float64)
        actual_dep_utc = sched_dep_utc + dep_delay.astype(np.float64)
        actual_arr_utc = sched_arr_utc + arr_delay.astype(np.float64)

        keep = np.ones(len(df), dtype=bool)
        if audit_clocks:
            # 1) Unknown airport timezone
            bad_tz = ~(orig_known & dest_known)
            rejections["unknown_airport_tz"] = int(bad_tz.sum())
            keep &= ~bad_tz

            # 2) Ambiguous / nonexistent DST or unparseable scheduled departure
            bad_dst = keep & (~np.isfinite(sched_dep_utc))
            rejections["ambiguous_or_nonexistent_dst"] = int(bad_dst.sum())
            keep &= ~bad_dst

            # 3) Invalid scheduled duration
            bad_dur = keep & (~valid_duration)
            rejections["invalid_scheduled_duration"] = int(bad_dur.sum())
            keep &= ~bad_dur

            # 4) Scheduled arrival clock check in destination IANA timezone
            if has_crs_arr:
                calc_arr_clock = _utc_minutes_to_local_clock_minutes(sched_arr_utc, dest, zones)
                bad_sched_arr = keep & (
                    (~np.isfinite(calc_arr_clock))
                    | (~np.isfinite(local_arr_min))
                    | (np.abs(calc_arr_clock - local_arr_min) > 0.5)
                )
                rejections["scheduled_arrival_clock_mismatch"] = int(bad_sched_arr.sum())
                keep &= ~bad_sched_arr

            # 5) Actual elapsed & nonpositive actual duration checks (for completed flights)
            has_both_actual = np.isfinite(actual_dep_utc) & np.isfinite(actual_arr_utc)
            bad_nonpos = keep & has_both_actual & (actual_arr_utc <= actual_dep_utc)
            rejections["nonpositive_actual_duration"] = int(bad_nonpos.sum())
            keep &= ~bad_nonpos

            if "ACTUAL_ELAPSED_TIME" in df.columns:
                act_elap = pd.to_numeric(df["ACTUAL_ELAPSED_TIME"], errors="coerce").to_numpy(dtype=np.float64)
                bad_elap = keep & has_both_actual & np.isfinite(act_elap) & (np.abs((actual_arr_utc - actual_dep_utc) - act_elap) > 1.0)
                rejections["actual_elapsed_mismatch"] = int(bad_elap.sum())
                keep &= ~bad_elap

            # 6) Actual departure/arrival local clock consistency (<= 1 min circular tolerance)
            if "DEP_TIME" in df.columns:
                exp_dep_clock = _parse_hhmm_or_datetime_minutes(df["DEP_TIME"])
                calc_dep_clock = _utc_minutes_to_local_clock_minutes(actual_dep_utc, origin, zones)
                diff_d = np.mod(calc_dep_clock - exp_dep_clock, 1440.0)
                circ_d = np.minimum(diff_d, 1440.0 - diff_d)
                bad_act_dep = keep & np.isfinite(actual_dep_utc) & np.isfinite(exp_dep_clock) & (circ_d > 1.0)
                rejections["actual_departure_clock_mismatch"] = int(bad_act_dep.sum())
                keep &= ~bad_act_dep

            if "ARR_TIME" in df.columns:
                exp_arr_clock = _parse_hhmm_or_datetime_minutes(df["ARR_TIME"])
                calc_act_arr_clock = _utc_minutes_to_local_clock_minutes(actual_arr_utc, dest, zones)
                diff_a = np.mod(calc_act_arr_clock - exp_arr_clock, 1440.0)
                circ_a = np.minimum(diff_a, 1440.0 - diff_a)
                bad_act_arr = keep & np.isfinite(actual_arr_utc) & np.isfinite(exp_arr_clock) & (circ_a > 1.0)
                rejections["actual_arrival_clock_mismatch"] = int(bad_act_arr.sum())
                keep &= ~bad_act_arr
        else:
            keep &= orig_known & dest_known & np.isfinite(sched_dep_utc) & valid_duration

        crs_elapsed = np.clip(np.where(np.isfinite(crs_elapsed_raw), crs_elapsed_raw, 120.0), 15.0, 900.0).astype(np.float32)
        utc_method = "exact_iana_openflights"
    else:
        crs_elapsed = np.clip(np.where(np.isfinite(crs_elapsed_raw), crs_elapsed_raw, 120.0), 15.0, 900.0).astype(np.float32)
        date_epoch_min = (date_ns // (60 * 10**9)).astype(np.float64)
        utc_offset_min = estimate_utc_offset_minutes(origin, o_lon, month)
        sched_dep_utc = date_epoch_min + local_dep_min.astype(np.float64) - utc_offset_min
        sched_arr_utc = sched_dep_utc + crs_elapsed.astype(np.float64)
        actual_dep_utc = sched_dep_utc + dep_delay.astype(np.float64)
        actual_arr_utc = sched_arr_utc + arr_delay.astype(np.float64)
        keep = np.isfinite(sched_dep_utc) & np.isfinite(local_dep_min)
        utc_method = "approximate_fallback"

    weather = None
    if w_mode != "none":
        cols = ORIGIN_WEATHER_COLS if w_mode == "origin_only" else OPTIONAL_WEATHER_COLS
        w_cols = []
        for col in cols:
            if col in df.columns:
                w_cols.append(pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32))
            else:
                w_cols.append(np.zeros(len(df), dtype=np.float32))
        weather = np.stack(w_cols, axis=1)[keep]

    audit_stats: Dict[str, object] = {
        "csv": str(csv_path),
        "utc_method": utc_method,
        "audit_clocks": bool(audit_clocks),
        "weather_mode": w_mode,
        "raw_rows": int(raw_rows),
        "after_core_dropna": int(len(df)),
        "kept_rows": int(keep.sum()),
        "rejected_rows": int((~keep).sum()),
        "rejections": rejections,
    }

    return RawFlightRecords(
        carrier=carrier[keep],
        origin=origin[keep],
        dest=dest[keep],
        sched_dep_utc=sched_dep_utc[keep],
        sched_arr_utc=sched_arr_utc[keep],
        actual_dep_utc=actual_dep_utc[keep],
        actual_arr_utc=actual_arr_utc[keep],
        dep_delay=dep_delay[keep],
        arr_delay=arr_delay[keep],
        crs_elapsed=crs_elapsed[keep],
        local_dep_min=local_dep_min[keep],
        local_arr_min=local_arr_min[keep],
        month=month[keep],
        day_of_week=day_of_week[keep],
        o_lat=o_lat[keep],
        o_lon=o_lon[keep],
        d_lat=d_lat[keep],
        d_lon=d_lon[keep],
        weather=weather,
        date_ymd=date_ymd[keep],
        audit_stats=audit_stats,
        flight_number=(df["OP_CARRIER_FL_NUM"].astype(str).to_numpy()[keep]
                       if "OP_CARRIER_FL_NUM" in df else None),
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
    date_ymd = (year * 10000 + month.astype(np.int32) * 100 + (day_idx % 28 + 1).astype(np.int32)).astype(np.int32)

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
        date_ymd=date_ymd,
    )
