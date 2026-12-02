"""
Luminate chart-year helpers.

``YEAR`` on current_dev.data.marketshare_weekly / current_data_all.csv is the
authoritative chart year. It does not match calendar ``week.year`` on the
Jan 1–7 boundary (e.g. week ending 2026-01-01 is YEAR=2025; YEAR=2026 starts
2026-01-08).

Do not use datetime.now().year or Timestamp.year to pick the live board.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd

from model.marketshare_labels import CURRENT_DATA_ALL_CSV

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "model" / "data"
CURRENT_CSV = DATA_DIR / CURRENT_DATA_ALL_CSV
FROZEN_INDEX_CSV = DATA_DIR / "frozen_chart_years.csv"
CURRENT_WINDOW_WEEKS = 78

# First Thursday on/after this calendar day is the usual Luminate year start.
# Used only when a week is not yet in current_data_all (future remainder).
_YEAR_START_MD = (1, 8)

_lock = threading.Lock()
_week_year_cache: dict[tuple[int, int], dict[str, int]] = {}


def _normalize_year_col(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip().lstrip("\ufeff") for c in out.columns]
    for cand in ("YEAR", "Year", "year"):
        if cand in out.columns:
            if cand != "YEAR":
                out = out.rename(columns={cand: "YEAR"})
            out["YEAR"] = pd.to_numeric(out["YEAR"], errors="coerce")
            return out
    raise KeyError(f"{CURRENT_DATA_ALL_CSV} has no YEAR column")


def _load_year_weeks() -> pd.DataFrame:
    if not CURRENT_CSV.is_file():
        return pd.DataFrame(columns=["WEEK_ENDING_DATE", "YEAR"])
    header = [str(c).strip().lstrip("\ufeff") for c in pd.read_csv(CURRENT_CSV, nrows=0).columns]
    want = []
    for name in header:
        if name.upper() in {"WEEK_ENDING_DATE", "YEAR", "COUNTRY_CODE", "RELEASE_AGE"}:
            want.append(name)
    if not want:
        return pd.DataFrame(columns=["WEEK_ENDING_DATE", "YEAR"])
    df = pd.read_csv(CURRENT_CSV, usecols=want)
    df = _normalize_year_col(df)
    cols = {c.upper(): c for c in df.columns}
    wk_col = cols.get("WEEK_ENDING_DATE")
    if wk_col is None or "YEAR" not in df.columns:
        return pd.DataFrame(columns=["WEEK_ENDING_DATE", "YEAR"])
    if "COUNTRY_CODE" in cols:
        df = df.loc[df[cols["COUNTRY_CODE"]].astype(str).str.upper() == "US"]
    if "RELEASE_AGE" in cols:
        ra = df[cols["RELEASE_AGE"]].astype(str).str.strip().str.casefold()
        df = df.loc[ra == "current"]
    df["WEEK_ENDING_DATE"] = pd.to_datetime(df[wk_col], errors="coerce")
    df = df.loc[df["WEEK_ENDING_DATE"].notna() & df["YEAR"].notna()].copy()
    df["YEAR"] = df["YEAR"].astype(int)
    df["WEEK_ISO"] = df["WEEK_ENDING_DATE"].dt.strftime("%Y-%m-%d")
    return df[["WEEK_ISO", "WEEK_ENDING_DATE", "YEAR"]].drop_duplicates()


def _week_to_year_map() -> dict[str, int]:
    if not CURRENT_CSV.is_file():
        return {}
    st = CURRENT_CSV.stat()
    key = (st.st_mtime_ns, st.st_size)
    with _lock:
        hit = _week_year_cache.get(key)
        if hit is not None:
            return hit
    weeks = _load_year_weeks()
    mapping = {str(r.WEEK_ISO): int(r.YEAR) for r in weeks.itertuples(index=False)}
    with _lock:
        _week_year_cache.clear()
        _week_year_cache[key] = mapping
    return mapping


def clear_cache() -> None:
    with _lock:
        _week_year_cache.clear()


def available_years() -> list[int]:
    mapping = _week_to_year_map()
    return sorted(set(mapping.values()))


def latest_year() -> int:
    years = available_years()
    if years:
        return int(years[-1])
    raise FileNotFoundError(
        f"{CURRENT_DATA_ALL_CSV} missing or has no YEAR values; cannot derive Luminate year"
    )


def completed_years(latest: Optional[int] = None) -> list[int]:
    """Luminate YEARs strictly below the live YEAR (e.g. [2026] once 2027 lands)."""
    latest_y = int(latest) if latest is not None else latest_year()
    return [y for y in available_years() if y < latest_y]


def resolve_year(year: Optional[int] = None) -> int:
    if year is None:
        return latest_year()
    y = int(year)
    years = available_years()
    if years and y not in years and y != latest_year():
        raise ValueError(f"year={y} not in current_data_all YEAR {years[0]}…{years[-1]}")
    return y


def heuristic_year(week: pd.Timestamp) -> int:
    """Fallback when the Thursday is not yet in current_data_all."""
    wk = pd.Timestamp(week).normalize()
    jan8 = pd.Timestamp(year=int(wk.year), month=_YEAR_START_MD[0], day=_YEAR_START_MD[1])
    return int(wk.year) if wk >= jan8 else int(wk.year) - 1


def year_of_week(week: Any) -> Optional[int]:
    wk = pd.to_datetime(week, errors="coerce")
    if pd.isna(wk):
        return None
    iso = pd.Timestamp(wk).strftime("%Y-%m-%d")
    mapped = _week_to_year_map().get(iso)
    if mapped is not None:
        return int(mapped)
    return heuristic_year(pd.Timestamp(wk))


def year_series(weeks: pd.Series) -> pd.Series:
    """Vectorized ``year_of_week`` for a WEEK_ENDING_DATE series."""
    s = pd.to_datetime(weeks, errors="coerce")
    mapping = _week_to_year_map()
    iso = s.dt.strftime("%Y-%m-%d")
    mapped = iso.map(mapping)
    missing = mapped.isna() & s.notna()
    if missing.any():
        mapped = mapped.copy()
        mapped.loc[missing] = s.loc[missing].map(
            lambda v: heuristic_year(pd.Timestamp(v))
        )
    return pd.to_numeric(mapped, errors="coerce")


def year_of_street(street: Any) -> Optional[int]:
    """
    Street/first-sale date → Luminate YEAR of the chart week containing it.

    Chart weeks end Thursday. A Friday street is the first day of the week
    ending the following Thursday.
    """
    d = pd.to_datetime(street, errors="coerce")
    if pd.isna(d):
        return None
    d = pd.Timestamp(d).normalize()
    # Thursday = 3. Next Thursday on or after d.
    ahead = (3 - int(d.weekday())) % 7
    thursday = d + pd.Timedelta(days=int(ahead))
    return year_of_week(thursday)


def year_end_thursday(year: int) -> pd.Timestamp:
    """
    Last Thursday of Luminate year ``year``.

    Completed years: max WEEK_ENDING_DATE with YEAR=year in current_data_all.
    In-progress / future: last Thursday strictly before (year+1)-01-08.
    """
    weeks = _load_year_weeks()
    got = weeks.loc[weeks["YEAR"] == int(year), "WEEK_ENDING_DATE"]
    latest = latest_year() if weeks.empty is False and not weeks.empty else None
    if latest is not None and int(year) < int(latest) and not got.empty:
        return pd.Timestamp(got.max()).normalize()
    cutoff = pd.Timestamp(year=int(year) + 1, month=_YEAR_START_MD[0], day=_YEAR_START_MD[1])
    d = cutoff - pd.Timedelta(days=1)
    while int(d.weekday()) != 3:
        d -= pd.Timedelta(days=1)
    return d.normalize()


def year_start_thursday(year: int) -> pd.Timestamp:
    weeks = _load_year_weeks()
    got = weeks.loc[weeks["YEAR"] == int(year), "WEEK_ENDING_DATE"]
    if not got.empty:
        return pd.Timestamp(got.min()).normalize()
    jan8 = pd.Timestamp(year=int(year), month=_YEAR_START_MD[0], day=_YEAR_START_MD[1])
    ahead = (3 - int(jan8.weekday())) % 7
    return (jan8 + pd.Timedelta(days=int(ahead))).normalize()


def year_end_iso(year: int) -> str:
    return year_end_thursday(int(year)).strftime("%Y-%m-%d")


def weeks_in_year_mask(weeks: Iterable, year: int) -> pd.Series:
    s = pd.to_datetime(pd.Series(list(weeks) if not isinstance(weeks, pd.Series) else weeks), errors="coerce")
    y = int(year)
    mapping = _week_to_year_map()

    def _one(v: Any) -> bool:
        if pd.isna(v):
            return False
        iso = pd.Timestamp(v).strftime("%Y-%m-%d")
        mapped = mapping.get(iso)
        if mapped is not None:
            return int(mapped) == y
        return heuristic_year(pd.Timestamp(v)) == y

    return s.map(_one).astype(bool)


def tracker_thursdays(year: int) -> pd.DatetimeIndex:
    """Observed + remainder Thursdays for a Luminate year (forecast horizon)."""
    y = int(year)
    start = year_start_thursday(y)
    end = year_end_thursday(y)
    return pd.date_range(start=start, end=end, freq="W-THU")


def frozen_actuals_path(year: int) -> Path:
    return DATA_DIR / f"frozen_ytd_actuals_{int(year)}.csv"


def frozen_weekly_path(year: int) -> Path:
    return DATA_DIR / f"frozen_weekly_{int(year)}.csv"


def frozen_amg_l3_path(year: int) -> Path:
    return DATA_DIR / f"frozen_amg_l3_{int(year)}.csv"


def _frozen_index() -> pd.DataFrame:
    if not FROZEN_INDEX_CSV.is_file():
        return pd.DataFrame(columns=["YEAR", "FROZEN_AT", "LAST_ACTUAL_WEEK", "HAS_FORECAST", "HAS_AMG_L3"])
    df = pd.read_csv(FROZEN_INDEX_CSV)
    df.columns = [str(c).strip().upper() for c in df.columns]
    return df


def is_frozen(year: int) -> bool:
    idx = _frozen_index()
    if idx.empty or "YEAR" not in idx.columns:
        return False
    years = pd.to_numeric(idx["YEAR"], errors="coerce")
    return bool((years == int(year)).any())


def load_frozen_actuals(year: int) -> pd.DataFrame:
    path = frozen_actuals_path(year)
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_frozen_weekly(year: int) -> pd.DataFrame:
    path = frozen_weekly_path(year)
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_frozen_amg_l3(year: int) -> pd.DataFrame:
    path = frozen_amg_l3_path(year)
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


def release_on_year_board(
    street: Any,
    year: int,
    *,
    latest: Optional[int] = None,
    as_of: Optional[pd.Timestamp] = None,
    archive: Optional[bool] = None,
) -> bool:
    """
    Archive (year < latest, or archive=True): street maps to that Luminate YEAR.
    Main board (year == latest): street in that YEAR, or within 78-week Current window.
    """
    y = int(year)
    latest_y = int(latest) if latest is not None else latest_year()
    sy = year_of_street(street)
    is_archive = bool(archive) if archive is not None else (y != latest_y)
    if is_archive:
        return sy == y
    if sy == y:
        return True
    st = pd.to_datetime(street, errors="coerce")
    if pd.isna(st):
        return False
    as_of_ts = pd.Timestamp(as_of).normalize() if as_of is not None else pd.Timestamp.now().normalize()
    return pd.Timestamp(st).normalize() >= (as_of_ts - pd.Timedelta(weeks=CURRENT_WINDOW_WEEKS))


def _mark_frozen(year: int, *, last_actual: str, has_forecast: bool, has_amg_l3: bool) -> None:
    idx = _frozen_index()
    row = {
        "YEAR": int(year),
        "FROZEN_AT": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "LAST_ACTUAL_WEEK": last_actual,
        "HAS_FORECAST": int(bool(has_forecast)),
        "HAS_AMG_L3": int(bool(has_amg_l3)),
    }
    idx = pd.concat([idx, pd.DataFrame([row])], ignore_index=True)
    idx = idx.drop_duplicates(subset=["YEAR"], keep="last")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    idx.to_csv(FROZEN_INDEX_CSV, index=False)


def freeze_completed_chart_years() -> dict[str, Any]:
    """
    On the first weekly cron after YEAR advances (2026 → 2027), snapshot pie
    actuals / weekly / AMG L3 for every completed YEAR.

    Writes once; never overwrites. Not a frozen boot.json — archive 75k
    curves stay live SQLite street-year filter. Call after current_data_all
    is refreshed and before retraining.
    """
    summary: dict[str, Any] = {"frozen": [], "skipped": [], "year_flip": False}
    try:
        latest = latest_year()
    except FileNotFoundError as e:
        logger.warning("freeze_completed_chart_years: %s", e)
        return {"ok": False, "error": str(e)}

    years = completed_years(latest)
    pending = [y for y in years if not is_frozen(y)]
    summary["year_flip"] = bool(pending)
    if pending:
        logger.info(
            "freeze_completed_chart_years: YEAR flip latest=%s; pie freeze %s (no boot.json)",
            latest,
            pending,
        )
    if not years:
        return {"ok": True, "latest_year": latest, "frozen": [], "skipped": [], "year_flip": False}

    import marketshare_from_csv

    trained_year: Optional[int] = None
    meta_path = Path(__file__).resolve().parent / "model" / "artifacts_75k" / "metadata.json"
    if meta_path.is_file():
        try:
            trained_year = int(json.loads(meta_path.read_text(encoding="utf-8")).get("forecast_year"))
        except Exception:
            trained_year = None

    for y in years:
        if is_frozen(y):
            summary["skipped"].append({"year": y, "reason": "already_frozen"})
            continue
        actuals = marketshare_from_csv.ytd_actuals_for_year(y, use_freeze=False)
        weekly = marketshare_from_csv.weekly_actuals_for_year(y, use_freeze=False)
        last_actual = ""
        if not weekly.empty and "Week Ending Date" in weekly.columns:
            last_actual = str(pd.to_datetime(weekly["Week Ending Date"]).max().date())
        frozen_actuals_path(y).parent.mkdir(parents=True, exist_ok=True)
        actuals.to_csv(frozen_actuals_path(y), index=False)

        has_forecast = False
        unified = pd.DataFrame()
        if trained_year == y:
            try:
                import model_handler

                unified = model_handler.get_marketshare_forecasts(year=y, use_freeze=False)
                if not unified.empty:
                    unified.to_csv(frozen_weekly_path(y), index=False)
                    has_forecast = True
            except Exception:
                logger.exception("freeze_completed_chart_years: weekly forecast snapshot failed year=%s", y)
        if unified.empty and not weekly.empty:
            weekly.to_csv(frozen_weekly_path(y), index=False)

        has_l3 = False
        if trained_year == y:
            try:
                import model_handler

                l3 = model_handler.get_amg_l3_forecasts(year=y, use_freeze=False)
                if l3 is not None and not l3.empty:
                    l3.to_csv(frozen_amg_l3_path(y), index=False)
                    has_l3 = True
            except Exception:
                logger.exception("freeze_completed_chart_years: amg_l3 snapshot failed year=%s", y)

        _mark_frozen(
            y,
            last_actual=last_actual,
            has_forecast=has_forecast,
            has_amg_l3=has_l3,
        )
        summary["frozen"].append(
            {
                "year": y,
                "last_actual_week": last_actual,
                "has_forecast": has_forecast,
                "has_amg_l3": has_l3,
                "actuals_rows": int(len(actuals)),
            }
        )
        logger.info("froze Luminate YEAR=%s last_actual=%s forecast=%s l3=%s", y, last_actual, has_forecast, has_l3)

    summary["ok"] = True
    summary["latest_year"] = latest
    return summary
