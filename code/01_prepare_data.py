"""Clean the raw Citi Bike trip files and save small summary tables.

Reads the monthly zip files in data/raw/ (CSV parts are read straight from the
zip, nothing is extracted), cleans each month, and writes aggregated tables to
data/processed/. The figure script reads only those tables, so this script
needs to run once.

Usage (from the project root):
    python3 code/01_prepare_data.py

Cleaning rules, applied to each month in this order:
    1. Drop duplicate ride_id values.
    2. Drop trips that started outside the file's month (each file holds a few
       trips that started in the previous month).
    3. Drop trips with a duration under MIN_DURATION_MIN or over
       MAX_DURATION_MIN minutes.
    4. Drop trips with missing start coordinates.
The number of rows removed at each step is saved in cleaning_log.csv.

Outputs (data/processed/):
    cleaning_log.csv     rows removed and remaining after each cleaning step
    monthly_summary.csv  trips per month, rider group and bike type
    hourly.csv           trips per month, group, weekday and hour, with the
                         number of such weekdays in the month (for averages)
    daily.csv            trips per calendar day and group
    duration_hist.csv    trip counts in 1-minute duration bins
    duration_stats.csv   exact duration and distance statistics per month/group
    stations.csv         trips per start station, month and group, with
                         station coordinates
    trip_sample.csv.gz   seeded random sample of cleaned trips, for plots that
                         need individual trips (violin, box, scatter)
"""

import calendar
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- settings --

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUT_DIR = PROJECT_ROOT / "data" / "processed"

YEAR = 2026
MONTHS = [1, 4, 6, 9]  # January, April, June, September

MIN_DURATION_MIN = 1.0    # Citi Bike already removes trips under 60 seconds
MAX_DURATION_MIN = 180.0  # longer trips are mostly undocked or lost bikes

SAMPLE_PER_GROUP = 100_000  # sampled trips per month and rider group
RANDOM_SEED = 6934

COLUMNS = [
    "ride_id", "rideable_type", "started_at", "ended_at",
    "start_station_name", "start_station_id",
    "start_lat", "start_lng", "end_lat", "end_lng", "member_casual",
]
DTYPES = {
    "ride_id": "str",
    "rideable_type": "category",
    "start_station_name": "category",
    "start_station_id": "category",
    "start_lat": "float64",
    "start_lng": "float64",
    "end_lat": "float64",
    "end_lng": "float64",
    "member_casual": "category",
}
GROUPS = ["member", "casual"]


# ----------------------------------------------------------------- loading --

def load_month(month: int) -> pd.DataFrame:
    """Read every CSV part of one month's zip into a single DataFrame."""
    zip_path = RAW_DIR / f"{YEAR}{month:02d}-citibike-tripdata.zip"
    parts = []
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(n for n in zf.namelist() if n.endswith(".csv"))
        for name in names:
            with zf.open(name) as fh:
                parts.append(pd.read_csv(fh, usecols=COLUMNS, dtype=DTYPES))
            print(f"    read {name}: {len(parts[-1]):,} rows")
    df = pd.concat(parts, ignore_index=True)
    # Categories differ between parts, so re-categorise after concatenating.
    for col in ["rideable_type", "start_station_name", "start_station_id",
                "member_casual"]:
        df[col] = df[col].astype("category")
    return df


# ---------------------------------------------------------------- cleaning --

def clean_month(df: pd.DataFrame, month: int) -> tuple[pd.DataFrame, list]:
    """Apply the cleaning rules and return the cleaned frame and a log."""
    label = f"{YEAR}-{month:02d}"
    log = [(label, "raw", 0, len(df))]

    def record(step: str, keep: pd.Series) -> pd.DataFrame:
        removed = int((~keep).sum())
        log.append((label, step, removed, int(keep.sum())))
        return df.loc[keep].reset_index(drop=True)

    df = record("duplicate ride_id", ~df["ride_id"].duplicated())

    df["started_at"] = pd.to_datetime(df["started_at"], format="ISO8601")
    df["ended_at"] = pd.to_datetime(df["ended_at"], format="ISO8601")
    in_month = (df["started_at"].dt.year == YEAR) & (df["started_at"].dt.month == month)
    df = record("started outside month", in_month)

    df["duration_min"] = (df["ended_at"] - df["started_at"]).dt.total_seconds() / 60
    ok_duration = df["duration_min"].between(MIN_DURATION_MIN, MAX_DURATION_MIN)
    df = record(f"duration outside {MIN_DURATION_MIN:g}-{MAX_DURATION_MIN:g} min",
                ok_duration)

    df = record("missing start coordinates",
                df["start_lat"].notna() & df["start_lng"].notna())

    return df.drop(columns=["ride_id"]), log


def add_features(df: pd.DataFrame, month: int) -> pd.DataFrame:
    """Add time columns and straight-line trip distance."""
    df["month"] = f"{YEAR}-{month:02d}"
    df["date"] = df["started_at"].dt.date
    df["hour"] = df["started_at"].dt.hour.astype("int8")
    df["weekday"] = df["started_at"].dt.weekday.astype("int8")  # Monday = 0
    df["is_weekend"] = df["weekday"] >= 5
    df["distance_km"] = haversine_km(df["start_lat"], df["start_lng"],
                                     df["end_lat"], df["end_lng"])
    return df


def haversine_km(lat1, lng1, lat2, lng2) -> np.ndarray:
    """Great-circle distance in km. NaN where the end point is missing."""
    lat1, lng1, lat2, lng2 = (np.radians(np.asarray(a, dtype=float))
                              for a in (lat1, lng1, lat2, lng2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


# ------------------------------------------------------------- aggregation --

def weekday_counts(month: int) -> pd.DataFrame:
    """Number of Mondays, Tuesdays, ... in the month."""
    days = pd.date_range(f"{YEAR}-{month:02d}-01",
                         periods=calendar.monthrange(YEAR, month)[1])
    counts = days.weekday.value_counts().sort_index()
    return pd.DataFrame({"weekday": counts.index.astype("int8"),
                         "n_days": counts.values})


def summarise_month(df: pd.DataFrame, month: int) -> dict:
    """Build every summary table for one cleaned month."""
    label = f"{YEAR}-{month:02d}"
    n_days = calendar.monthrange(YEAR, month)[1]
    by = dict(observed=True)
    tables = {}

    monthly = (df.groupby(["member_casual", "rideable_type"], **by)
                 .size().rename("trips").reset_index())
    monthly.insert(0, "month", label)
    monthly["n_days"] = n_days
    tables["monthly_summary"] = monthly

    hourly = (df.groupby(["member_casual", "weekday", "hour"], **by)
                .size().rename("trips").reset_index())
    hourly = hourly.merge(weekday_counts(month), on="weekday")
    hourly.insert(0, "month", label)
    tables["hourly"] = hourly

    daily = (df.groupby(["date", "member_casual"], **by)
               .size().rename("trips").reset_index())
    daily["weekday"] = pd.to_datetime(daily["date"]).dt.weekday
    daily.insert(0, "month", label)
    tables["daily"] = daily

    edges = np.arange(0, MAX_DURATION_MIN + 1, 1.0)
    df["duration_bin"] = pd.cut(df["duration_min"], edges, right=False,
                                labels=edges[:-1])
    hist = (df.groupby(["member_casual", "duration_bin"], **by)
              .size().rename("trips").reset_index()
              .rename(columns={"duration_bin": "bin_start_min"}))
    hist.insert(0, "month", label)
    tables["duration_hist"] = hist
    df.drop(columns="duration_bin", inplace=True)

    q = [0.10, 0.25, 0.50, 0.75, 0.90]
    stats = []
    for group, g in df.groupby("member_casual", **by):
        dq = g["duration_min"].quantile(q).to_numpy()
        kq = g["distance_km"].quantile(q).to_numpy()
        stats.append({
            "month": label, "member_casual": group, "trips": len(g),
            "duration_mean": g["duration_min"].mean(),
            **{f"duration_p{int(p*100)}": v for p, v in zip(q, dq)},
            "distance_km_mean": g["distance_km"].mean(),
            **{f"distance_km_p{int(p*100)}": v for p, v in zip(q, kq)},
            "share_electric": (g["rideable_type"] == "electric_bike").mean(),
            "share_weekend": g["is_weekend"].mean(),
        })
    tables["duration_stats"] = pd.DataFrame(stats)

    # Electric bikes report GPS positions, so use the median per station as
    # the station's location.
    with_station = df.dropna(subset=["start_station_id"])
    coords = (with_station.groupby("start_station_id", **by)
                          .agg(lat=("start_lat", "median"),
                               lng=("start_lng", "median"),
                               start_station_name=("start_station_name",
                                                   lambda s: s.mode().iat[0])))
    stations = (with_station.groupby(["start_station_id", "member_casual"], **by)
                            .size().rename("trips").reset_index()
                            .merge(coords, left_on="start_station_id",
                                   right_index=True))
    stations.insert(0, "month", label)
    tables["stations"] = stations[["month", "member_casual", "start_station_id",
                                   "start_station_name", "lat", "lng", "trips"]]

    rng = np.random.default_rng(RANDOM_SEED + month)
    samples = []
    for group in GROUPS:
        idx = np.flatnonzero((df["member_casual"] == group).to_numpy())
        take = rng.choice(idx, size=min(SAMPLE_PER_GROUP, len(idx)),
                          replace=False)
        samples.append(df.iloc[np.sort(take)])
    tables["trip_sample"] = pd.concat(samples)[[
        "month", "member_casual", "rideable_type", "started_at",
        "duration_min", "distance_km", "hour", "weekday", "is_weekend",
        "start_lat", "start_lng", "end_lat", "end_lng",
    ]]

    return tables


# -------------------------------------------------------------------- main --

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_tables: dict[str, list] = {}
    all_logs = []

    for month in MONTHS:
        print(f"\n=== {YEAR}-{month:02d} ===")
        df = load_month(month)
        df, log = clean_month(df, month)
        all_logs.extend(log)
        for _, step, removed, remaining in log[1:]:
            print(f"    {step:<32} removed {removed:>9,}  left {remaining:>10,}")
        df = add_features(df, month)
        for name, table in summarise_month(df, month).items():
            all_tables.setdefault(name, []).append(table)
        del df

    log = pd.DataFrame(all_logs, columns=["month", "step", "rows_removed",
                                          "rows_remaining"])
    log.to_csv(OUT_DIR / "cleaning_log.csv", index=False)

    for name, parts in all_tables.items():
        table = pd.concat(parts, ignore_index=True)
        suffix = ".csv.gz" if name == "trip_sample" else ".csv"
        path = OUT_DIR / f"{name}{suffix}"
        table.to_csv(path, index=False, float_format="%.6g")
        print(f"wrote {path.relative_to(PROJECT_ROOT)} ({len(table):,} rows)")


if __name__ == "__main__":
    main()
