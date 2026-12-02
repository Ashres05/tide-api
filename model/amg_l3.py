"""
AMG level-3 Current-US mix + inject sidecar.

Reads parent AMG weekly from GET /v1/marketshare/weekly (unchanged eight-owner
engine). Splits that AE across Atlantic Records / 10K Projects / 300
Entertainment / Other AMG.

Actual weeks: Luminate child rows (current_data_amg_l3.csv), market inverted
from the AMG parent in current_data_all.csv.

Forecast weeks: Prophet(yearly=2)+recency on residual mix of AMG, then
75k-book archetype excess AE bucketed by level_3. BOOK_GATE_AE stays 75_000.

Not imported by train_marketshare_artifacts. Does not write TARGET_LABELS.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from snowflake_conn import get_snowflake_connection, load_sql
import luminate_year

from .amg_l3_labels import (
    AMG_L3_CHILDREN,
    AMG_L3_OTHER,
    AMG_L3_OWNERS,
    AMG_L3_QUERY,
    AMG_L3_WEEKLY_PARQUET,
    AMG_PARENT,
    BOOK_GATE_AE,
    CURRENT_DATA_AMG_L3_CSV,
    EXPECTED_RELEASES_L3_CSV,
    EXPECTED_RELEASES_L3_QUERY,
    VOLUME_THRESHOLD_AE,
)

logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parent
DATA_DIR = MODEL_DIR / "data"
ARTIFACTS_DIR = MODEL_DIR / "artifacts_amg_l3"
PARENT_CSV = DATA_DIR / "current_data_all.csv"
L3_CSV = DATA_DIR / CURRENT_DATA_AMG_L3_CSV
L3_MAP_CSV = DATA_DIR / EXPECTED_RELEASES_L3_CSV
L3_WEEKLY_PATH = DATA_DIR / AMG_L3_WEEKLY_PARQUET
L3_WEEKLY_CSV = DATA_DIR / "amg_l3_weekly.csv"
ATTRIBUTION_CSV = DATA_DIR / "attribution_mrelg_weekly.csv"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

_COLD_START_MIN_WEEK = "2018-01-01"

_CACHE: Optional[pd.DataFrame] = None
_CACHE_LOCK = threading.Lock()


def clear_cache() -> None:
    global _CACHE
    with _CACHE_LOCK:
        _CACHE = None


def _recency_params() -> Tuple[int, float]:
    weeks_raw = os.environ.get("TIDE_CATALOG_RECENCY_WEEKS", "8").strip()
    alpha_raw = os.environ.get("TIDE_CATALOG_RECENCY_ALPHA", "0.5").strip()
    try:
        weeks = max(1, int(weeks_raw))
    except ValueError:
        weeks = 8
    try:
        alpha = float(alpha_raw)
    except ValueError:
        alpha = 0.5
    return weeks, min(1.0, max(0.0, alpha))


def _normalize_date_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            out[col] = s.dt.strftime("%Y-%m-%d")
            continue
        if s.dtype == object:
            non_null = s.dropna()
            if not non_null.empty and all(
                isinstance(v, date) and not isinstance(v, datetime) for v in non_null
            ):
                out[col] = s.map(
                    lambda v: v.strftime("%Y-%m-%d") if isinstance(v, date) else v
                )
    return out


def _append_and_write_csv(
    path: Path,
    new_df: pd.DataFrame,
    dedupe_subset: List[str],
    sort_by: List[str],
) -> int:
    if new_df is None or new_df.empty:
        return 0
    if path.exists():
        existing = pd.read_csv(path)
        existing.columns = [str(c).strip().lstrip("\ufeff") for c in existing.columns]
        before = len(existing)
        merged = pd.concat([existing, new_df], ignore_index=True)
    else:
        before = 0
        merged = new_df.copy()
    merged.columns = [str(c).strip().lstrip("\ufeff") for c in merged.columns]
    merged = merged.drop_duplicates(subset=dedupe_subset, keep="last")
    if sort_by:
        merged = merged.sort_values(sort_by).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(path, index=False)
    return len(merged) - before


def _min_week(path: Path, week_col: str) -> str:
    if not path.exists():
        return _COLD_START_MIN_WEEK
    try:
        df = pd.read_csv(path)
        df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
        if week_col not in df.columns or df.empty:
            return _COLD_START_MIN_WEEK
        max_wk = pd.to_datetime(df[week_col], errors="coerce").max()
        if pd.isna(max_wk):
            return _COLD_START_MIN_WEEK
        return max_wk.strftime("%Y-%m-%d")
    except (ValueError, KeyError, OSError):
        return _COLD_START_MIN_WEEK


def pull_l3_actuals_csv() -> Dict[str, Any]:
    """Incremental Snowflake pull into current_data_amg_l3.csv."""
    min_week = _min_week(L3_CSV, "WEEK_ENDING_DATE")
    sql = load_sql(AMG_L3_QUERY).replace("{MIN_WEEK_END_DATE}", min_week)
    with get_snowflake_connection() as sf:
        df = sf.query(sql)
    df = _normalize_date_columns(df)
    df.columns = [str(c).strip().lstrip("\ufeff").upper() for c in df.columns]
    added = _append_and_write_csv(
        L3_CSV,
        df,
        dedupe_subset=["WEEK_ENDING_DATE", "LABEL_NAME"],
        sort_by=["WEEK_ENDING_DATE", "LABEL_NAME"],
    )
    return {
        "csv": CURRENT_DATA_AMG_L3_CSV,
        "min_week": min_week,
        "rows_fetched": int(len(df)),
        "rows_added": int(added),
    }


def pull_expected_releases_l3_map(mrelg_ids: List[str]) -> Dict[str, Any]:
    """Snowflake mrelg → L3 map for ids already on EXPECTED_RELEASES."""
    ids = sorted({str(x).strip() for x in mrelg_ids if str(x).strip()})
    if not ids:
        return {"csv": EXPECTED_RELEASES_L3_CSV, "rows": 0, "skipped": True}
    quoted = ",".join("'" + i.replace("'", "''") + "'" for i in ids)
    sql = load_sql(EXPECTED_RELEASES_L3_QUERY).replace("{MRELG_IDS}", quoted)
    with get_snowflake_connection() as sf:
        df = sf.query(sql)
    df = _normalize_date_columns(df)
    df.columns = [str(c).strip().lstrip("\ufeff").upper() for c in df.columns]
    if df.empty:
        return {"csv": EXPECTED_RELEASES_L3_CSV, "rows": 0}
    L3_MAP_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(L3_MAP_CSV, index=False)
    return {"csv": EXPECTED_RELEASES_L3_CSV, "rows": int(len(df))}


def load_parent_market() -> pd.DataFrame:
    """AMG-inverted Current-US market AE by Thursday, from current_data_all."""
    if not PARENT_CSV.is_file():
        raise FileNotFoundError(f"Missing {PARENT_CSV}")
    current = pd.read_csv(PARENT_CSV)
    current.columns = [str(c).strip().lstrip("\ufeff").upper() for c in current.columns]
    if "COUNTRY_CODE" in current.columns:
        current = current.loc[current["COUNTRY_CODE"].astype(str).str.upper() == "US"]
    if "RELEASE_AGE" in current.columns:
        current = current.loc[
            current["RELEASE_AGE"].astype(str).str.strip().str.casefold() == "current"
        ]
    amg = current.loc[current["LABEL_NAME"].astype(str) == AMG_PARENT].copy()
    amg["WEEK_ENDING_DATE"] = pd.to_datetime(amg["WEEK_ENDING_DATE"], errors="coerce")
    amg["ALBUM_EQUIVALENT"] = pd.to_numeric(amg["ALBUM_EQUIVALENT"], errors="coerce")
    amg["ALBUM_EQUIVALENT_SHARE"] = pd.to_numeric(
        amg["ALBUM_EQUIVALENT_SHARE"], errors="coerce"
    )
    amg = amg.dropna(
        subset=["WEEK_ENDING_DATE", "ALBUM_EQUIVALENT", "ALBUM_EQUIVALENT_SHARE"]
    )
    amg = amg[amg["ALBUM_EQUIVALENT_SHARE"] > 0]
    amg["MARKET_AE"] = amg["ALBUM_EQUIVALENT"] * 100.0 / amg["ALBUM_EQUIVALENT_SHARE"]
    amg = amg.sort_values("WEEK_ENDING_DATE").drop_duplicates(
        subset=["WEEK_ENDING_DATE"], keep="last"
    )
    return amg[
        ["WEEK_ENDING_DATE", "MARKET_AE", "ALBUM_EQUIVALENT", "ALBUM_EQUIVALENT_SHARE"]
    ].rename(
        columns={
            "ALBUM_EQUIVALENT": "AMG_AE",
            "ALBUM_EQUIVALENT_SHARE": "AMG_SHARE_PCT",
        }
    )


def load_l3_actuals() -> pd.DataFrame:
    """Child actuals + Other AMG residual, market from parent invert."""
    if not L3_CSV.is_file():
        raise FileNotFoundError(f"Missing {L3_CSV}; run pull_l3_actuals_csv()")
    raw = pd.read_csv(L3_CSV)
    raw.columns = [str(c).strip().lstrip("\ufeff").upper() for c in raw.columns]
    raw = raw.loc[raw["LABEL_NAME"].astype(str).isin(AMG_L3_CHILDREN)].copy()
    raw["WEEK_ENDING_DATE"] = pd.to_datetime(raw["WEEK_ENDING_DATE"], errors="coerce")
    raw["AE_VOLUME"] = pd.to_numeric(raw["ALBUM_EQUIVALENT"], errors="coerce")
    raw = raw.dropna(subset=["WEEK_ENDING_DATE", "LABEL_NAME", "AE_VOLUME"])
    bu = (
        raw.dropna(subset=["BU_ID"])
        .drop_duplicates(subset=["LABEL_NAME"], keep="last")
        .set_index("LABEL_NAME")["BU_ID"]
        .astype(str)
        .to_dict()
        if "BU_ID" in raw.columns
        else {}
    )
    market = load_parent_market()
    wide = (
        raw.pivot_table(
            index="WEEK_ENDING_DATE",
            columns="LABEL_NAME",
            values="AE_VOLUME",
            aggfunc="last",
        )
        .reindex(columns=AMG_L3_CHILDREN)
        .fillna(0.0)
    )
    panel = wide.reset_index().merge(market, on="WEEK_ENDING_DATE", how="inner")
    child_sum = panel[AMG_L3_CHILDREN].sum(axis=1)
    panel[AMG_L3_OTHER] = (panel["AMG_AE"] - child_sum).clip(lower=0.0)
    rows = []
    for owner in AMG_L3_OWNERS:
        sl = panel[["WEEK_ENDING_DATE", "MARKET_AE", "AMG_AE", owner]].rename(
            columns={owner: "AE_VOLUME"}
        )
        sl["Owner"] = owner
        sl["bu_id"] = bu.get(owner, "")
        rows.append(sl)
    out = pd.concat(rows, ignore_index=True)
    out["Active_Share"] = np.where(
        out["MARKET_AE"] > 0, 100.0 * out["AE_VOLUME"] / out["MARKET_AE"], 0.0
    )
    denom = out["AMG_AE"].replace(0, np.nan)
    out["Mix_Share"] = 100.0 * out["AE_VOLUME"] / denom
    out["Mix_Share"] = out["Mix_Share"].fillna(0.0)
    out["Data_Type"] = "Actual"
    return out.sort_values(["Owner", "WEEK_ENDING_DATE"]).reset_index(drop=True)


def historical_75k_ae_by_l3() -> pd.DataFrame:
    """
    Per-week 75k-book AE by L3 from attribution_mrelg_weekly.csv.

    A title-week counts when OWNER is AMG, LEVEL_3 is a child, and AE >= BOOK_GATE
    that week (same HAVING as the parent alist SQL). Empty frame if the CSV is
    missing — mix then fits on raw child/AMG.
    """
    empty = pd.DataFrame(columns=["WEEK_ENDING_DATE", "Owner", "I_HIST"])
    if not ATTRIBUTION_CSV.is_file():
        logger.warning("amg_l3: %s missing; mix fits on raw ratios", ATTRIBUTION_CSV.name)
        return empty
    df = pd.read_csv(
        ATTRIBUTION_CSV,
        usecols=["WEEK_END_DATE", "AE", "OWNER_LABEL", "LEVEL_3_DISTRIBUTOR"],
    )
    df["WEEK_ENDING_DATE"] = pd.to_datetime(df["WEEK_END_DATE"], errors="coerce")
    df["AE"] = pd.to_numeric(df["AE"], errors="coerce")
    df["OWNER_LABEL"] = df["OWNER_LABEL"].astype(str).str.strip()
    df["LEVEL_3_DISTRIBUTOR"] = df["LEVEL_3_DISTRIBUTOR"].astype(str).str.strip()
    df = df.loc[
        (df["OWNER_LABEL"] == AMG_PARENT)
        & (df["LEVEL_3_DISTRIBUTOR"].isin(AMG_L3_CHILDREN))
        & (df["AE"] >= BOOK_GATE_AE)
    ]
    if df.empty:
        return empty
    g = (
        df.groupby(["WEEK_ENDING_DATE", "LEVEL_3_DISTRIBUTOR"], as_index=False)["AE"]
        .sum()
        .rename(columns={"LEVEL_3_DISTRIBUTOR": "Owner", "AE": "I_HIST"})
    )
    return g


def residual_mix_history(actuals: pd.DataFrame, i_hist: pd.DataFrame) -> pd.DataFrame:
    """π_base = (child_ae - I_hist) / (amg_ae - Σ I_hist), percent 0–100."""
    hist = actuals.copy()
    if i_hist is not None and not i_hist.empty:
        hist = hist.merge(i_hist, on=["WEEK_ENDING_DATE", "Owner"], how="left")
    else:
        hist["I_HIST"] = 0.0
    hist["I_HIST"] = hist["I_HIST"].fillna(0.0)
    hist["AE_RES"] = (hist["AE_VOLUME"] - hist["I_HIST"]).clip(lower=0.0)
    week_i = hist.groupby("WEEK_ENDING_DATE")["I_HIST"].transform("sum")
    amg_res = (hist["AMG_AE"] - week_i).clip(lower=1e-9)
    hist["Mix_Share"] = 100.0 * hist["AE_RES"] / amg_res
    return hist


def _fit_prophets(mix_hist: pd.DataFrame) -> Dict[str, Any]:
    from prophet import Prophet

    models: Dict[str, Any] = {}
    for owner in AMG_L3_CHILDREN:
        sub = mix_hist.loc[mix_hist["Owner"] == owner, ["WEEK_ENDING_DATE", "Mix_Share"]]
        sub = sub.dropna().sort_values("WEEK_ENDING_DATE")
        if len(sub) < 8:
            logger.warning("amg_l3: skip Prophet for %s (n=%d)", owner, len(sub))
            continue
        train = sub.rename(columns={"WEEK_ENDING_DATE": "ds", "Mix_Share": "y"})
        m = Prophet(
            yearly_seasonality=2,
            weekly_seasonality=False,
            daily_seasonality=False,
        )
        m.fit(train)
        models[owner] = m
    return models


def _recency_means(mix_hist: pd.DataFrame, weeks: int) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for owner in AMG_L3_OWNERS:
        sub = mix_hist.loc[mix_hist["Owner"] == owner].sort_values("WEEK_ENDING_DATE")
        if sub.empty:
            out[owner] = 0.0
            continue
        out[owner] = float(sub.tail(weeks)["Mix_Share"].mean())
    return out


def forecast_mix(
    models: Dict[str, Any],
    recency: Dict[str, float],
    future_weeks: pd.DatetimeIndex,
    alpha: float,
) -> pd.DataFrame:
    rows = []
    for ds in future_weeks:
        raw: Dict[str, float] = {}
        for owner in AMG_L3_CHILDREN:
            yhat = recency.get(owner, 0.0)
            if owner in models:
                pred = models[owner].predict(pd.DataFrame({"ds": [ds]}))
                yhat = (1.0 - alpha) * float(pred["yhat"].iloc[0]) + alpha * recency.get(
                    owner, 0.0
                )
            raw[owner] = max(0.0, yhat)
        child_sum = sum(raw.values())
        other = max(0.0, 100.0 - child_sum)
        if child_sum + other <= 0:
            raw = {o: 0.0 for o in AMG_L3_CHILDREN}
            other = 0.0
        else:
            scale = 100.0 / (child_sum + other)
            raw = {k: v * scale for k, v in raw.items()}
            other *= scale
        for owner, mix in raw.items():
            rows.append(
                {
                    "WEEK_ENDING_DATE": ds,
                    "Owner": owner,
                    "Mix_Share": mix,
                }
            )
        rows.append(
            {
                "WEEK_ENDING_DATE": ds,
                "Owner": AMG_L3_OTHER,
                "Mix_Share": other,
            }
        )
    return pd.DataFrame(rows)


def _load_l3_map() -> Dict[str, str]:
    if not L3_MAP_CSV.is_file():
        return {}
    df = pd.read_csv(L3_MAP_CSV)
    df.columns = [str(c).strip().lstrip("\ufeff").upper() for c in df.columns]
    if "MRELG_ID" not in df.columns or "LEVEL_3_DISTRIBUTOR" not in df.columns:
        return {}
    out: Dict[str, str] = {}
    for _, r in df.iterrows():
        mid = str(r["MRELG_ID"]).strip()
        lab = str(r["LEVEL_3_DISTRIBUTOR"]).strip()
        if not mid:
            continue
        out[mid] = lab if lab in AMG_L3_OWNERS else AMG_L3_OTHER
    return out


def load_l3_map() -> Dict[str, str]:
    """Public mrelg → AMG L3 map for boot.releases.items (AMG expected only)."""
    return _load_l3_map()


def level_3_distributor_for_expected(
    mrelg_id: str | None,
    label_name: str | None,
    l3_map: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """
    AMG-only L3 for an EXPECTED_RELEASES row. None for Warner/IGA/etc.

    Map hit wins. If LABEL_NAME is already a child, use that. AMG parent with
    no map row stays None (unmapped) — not Other AMG.
    """
    label = str(label_name or "").strip()
    if label not in {AMG_PARENT, *AMG_L3_CHILDREN, AMG_L3_OTHER}:
        return None
    mid = str(mrelg_id or "").strip()
    mp = l3_map if l3_map is not None else _load_l3_map()
    if mid and mid in mp:
        return mp[mid]
    if label in AMG_L3_CHILDREN or label == AMG_L3_OTHER:
        return label
    return None


def _resolve_release_l3(release: dict, l3_map: Dict[str, str]) -> Optional[str]:
    label = str(release.get("label") or "").strip()
    if label not in {AMG_PARENT, *AMG_L3_CHILDREN, AMG_L3_OTHER}:
        return None
    mid = str(release.get("mrelg_id") or "").strip()
    if mid and mid in l3_map:
        return l3_map[mid]
    if label in AMG_L3_CHILDREN:
        return label
    return AMG_L3_OTHER


def inject_by_l3(
    parent: pd.DataFrame,
    releases: List[dict],
    l3_map: Dict[str, str],
) -> pd.DataFrame:
    """
    Future-week 75k excess AE by L3. Copies parent inject rules:
    peak >= BOOK_GATE_AE, max(0, curve - VOLUME_THRESHOLD_AE), after last Actual.
    """
    from model.marketshare_75k_simulation import (
        NUM_WEEKS,
        generate_archetype_decay_curve,
        release_peak_w1_vol,
    )

    empty = pd.DataFrame(columns=["WEEK_ENDING_DATE", "Owner", "I_FORECAST"])
    fc = parent.loc[parent["Data_Type"].astype(str) == "Forecast"]
    ac = parent.loc[parent["Data_Type"].astype(str) == "Actual"]
    if fc.empty or ac.empty:
        return empty
    max_hist = pd.to_datetime(ac["Week Ending Date"]).max()
    fut_dates = pd.to_datetime(fc["Week Ending Date"]).sort_values().unique()
    try:
        import model_handler

        eng = model_handler.get_engine()
    except Exception:
        logger.exception("amg_l3: get_engine failed; inject=0")
        return empty

    buckets = {d: {o: 0.0 for o in AMG_L3_OWNERS} for d in fut_dates}
    n_book = 0
    for rel in releases:
        owner = _resolve_release_l3(rel, l3_map)
        if owner is None:
            continue
        drop = pd.to_datetime(rel.get("date"), errors="coerce")
        if pd.isna(drop):
            continue
        try:
            peak = float(release_peak_w1_vol(rel))
        except Exception:
            peak = 0.0
        if peak < BOOK_GATE_AE:
            continue
        try:
            curve = generate_archetype_decay_curve(
                rel,
                eng.artifacts_streams,
                eng.artifacts_sales,
                eng.artifacts_songs,
                NUM_WEEKS,
                artifacts_streams_singles=getattr(eng, "artifacts_streams_singles", None),
                artifacts_sales_singles=getattr(eng, "artifacts_sales_singles", None),
                artifacts_songs_singles=getattr(eng, "artifacts_songs_singles", None),
            )
        except Exception:
            logger.exception("amg_l3: decay curve failed for %s", rel.get("title"))
            continue
        n_book += 1
        for current_date in fut_dates:
            days_since = (pd.Timestamp(current_date) - drop).days
            if days_since < 0 or days_since >= NUM_WEEKS * 7:
                continue
            week_idx = days_since // 7
            if week_idx >= len(curve):
                continue
            if pd.Timestamp(current_date) <= max_hist:
                continue
            excess = max(0.0, float(curve[week_idx]) - float(VOLUME_THRESHOLD_AE))
            if excess > 0:
                buckets[current_date][owner] += excess
    rows = []
    for d, by_o in buckets.items():
        for owner, vol in by_o.items():
            if vol:
                rows.append(
                    {
                        "WEEK_ENDING_DATE": pd.Timestamp(d),
                        "Owner": owner,
                        "I_FORECAST": vol,
                    }
                )
    logger.info("amg_l3: inject book titles=%d rows=%d", n_book, len(rows))
    return pd.DataFrame(rows) if rows else empty


def _parent_amg_frame(parent_weekly: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    if parent_weekly is None:
        import model_handler

        parent_weekly = model_handler.get_marketshare_forecasts()
    df = parent_weekly.copy()
    df["Week Ending Date"] = pd.to_datetime(df["Week Ending Date"], errors="coerce")
    amg = df.loc[df["Owner"].astype(str) == AMG_PARENT].copy()
    if amg.empty:
        raise RuntimeError("Parent weekly has no Atlantic Music Group rows")
    return amg.sort_values("Week Ending Date").reset_index(drop=True)


def _expected_release_maps() -> List[dict]:
    import model_handler

    rows = model_handler._get_all_release_rows()
    out = []
    for row in rows:
        try:
            out.append(model_handler._sqlite_row_to_release_map(row))
        except Exception:
            logger.exception("amg_l3: skip EXPECTED_RELEASES row")
    return out


def conformal_e80(
    actuals: pd.DataFrame,
    models: Dict[str, Any],
    recency: Dict[str, float],
    alpha: float,
) -> float:
    """In-sample mix Prophet vs actual mix, converted to child share points."""
    a = actuals.copy()
    fy = luminate_year.latest_year()
    a = a.loc[luminate_year.weeks_in_year_mask(a["WEEK_ENDING_DATE"], fy)]
    a = a.loc[a["Owner"].isin(AMG_L3_CHILDREN)]
    if a.empty or not models:
        return 0.82
    errs: List[float] = []
    for owner, g in a.groupby("Owner"):
        if owner not in models:
            continue
        g = g.sort_values("WEEK_ENDING_DATE")
        pred = models[owner].predict(
            pd.DataFrame({"ds": g["WEEK_ENDING_DATE"].to_list()})
        )
        yhat = (1.0 - alpha) * pred["yhat"].to_numpy() + alpha * recency.get(owner, 0.0)
        mix_err = (g["Mix_Share"].to_numpy() - yhat) / 100.0
        parent_share = np.where(
            g["MARKET_AE"] > 0, 100.0 * g["AMG_AE"].to_numpy() / g["MARKET_AE"].to_numpy(), 0.0
        )
        errs.extend(np.abs(mix_err * parent_share).tolist())
    if not errs:
        return 0.82
    return float(np.percentile(np.asarray(errs, dtype=float), 80))


def _add_ytd(df: pd.DataFrame, e_score: float) -> pd.DataFrame:
    out = df.sort_values(["Owner", "Week Ending Date"]).copy()
    out["Active_Share"] = pd.to_numeric(out["Active_Share"], errors="coerce").fillna(0.0)
    out["Total_Market_AE_Volume"] = pd.to_numeric(
        out["Total_Market_AE_Volume"], errors="coerce"
    ).fillna(0.0)
    out["Weighted_Numerator"] = out["Active_Share"] * out["Total_Market_AE_Volume"]
    out["Cum_Numerator"] = out.groupby("Owner", sort=False)["Weighted_Numerator"].cumsum()
    out["Cum_Denominator"] = out.groupby("Owner", sort=False)[
        "Total_Market_AE_Volume"
    ].cumsum()
    den = out["Cum_Denominator"].replace(0, np.nan)
    out["Unified_YTD_Share"] = (out["Cum_Numerator"] / den).round(4)
    fc = out["Data_Type"].astype(str) == "Forecast"
    out["YTD_Share_Upper"] = out["Unified_YTD_Share"]
    out["YTD_Share_Lower"] = out["Unified_YTD_Share"]
    out.loc[fc, "YTD_Share_Upper"] = out.loc[fc, "Unified_YTD_Share"] + e_score
    out.loc[fc, "YTD_Share_Lower"] = out.loc[fc, "Unified_YTD_Share"] - e_score
    return out


def build_panel(
    actuals: pd.DataFrame,
    parent_amg: pd.DataFrame,
    mix_fc: pd.DataFrame,
    inject: pd.DataFrame,
    e_score: float,
    recency: Dict[str, float],
) -> pd.DataFrame:
    parent_amg = parent_amg.copy()
    parent_amg["_wk"] = pd.to_datetime(parent_amg["Week Ending Date"])
    parent_amg["Total_Market_AE_Volume"] = pd.to_numeric(
        parent_amg["Total_Market_AE_Volume"], errors="coerce"
    )
    parent_amg["Active_Share"] = pd.to_numeric(parent_amg["Active_Share"], errors="coerce")
    parent_amg["AMG_AE"] = parent_amg["Active_Share"] / 100.0 * parent_amg[
        "Total_Market_AE_Volume"
    ]

    actuals = actuals.copy()
    actuals["_wk"] = pd.to_datetime(actuals["WEEK_ENDING_DATE"])
    parent_weeks = set(parent_amg["_wk"].dropna())
    act = actuals.loc[actuals["_wk"].isin(parent_weeks)].copy()

    act_rows = pd.DataFrame(
        {
            "Week Ending Date": act["_wk"],
            "Owner": act["Owner"],
            "Total_Market_AE_Volume": act["MARKET_AE"],
            "Active_Share": act["Active_Share"],
            "Data_Type": "Actual",
            "parent_owner": AMG_PARENT,
            "bu_id": act["bu_id"],
            "Mix_Share": act["Mix_Share"],
        }
    )

    fc_parent = parent_amg.loc[parent_amg["Data_Type"].astype(str) == "Forecast"]
    if fc_parent.empty:
        panel = act_rows.copy()
        panel["Week Ending Date"] = pd.to_datetime(panel["Week Ending Date"])
        return _add_ytd(panel, e_score)

    inj = inject.copy() if inject is not None and not inject.empty else pd.DataFrame(
        columns=["WEEK_ENDING_DATE", "Owner", "I_FORECAST"]
    )
    if not inj.empty:
        inj["WEEK_ENDING_DATE"] = pd.to_datetime(inj["WEEK_ENDING_DATE"])
    mix_fc = mix_fc.copy()
    mix_fc["WEEK_ENDING_DATE"] = pd.to_datetime(mix_fc["WEEK_ENDING_DATE"])

    bu_lookup = (
        actuals.dropna(subset=["bu_id"])
        .drop_duplicates("Owner")
        .set_index("Owner")["bu_id"]
        .to_dict()
    )
    fc_rows = []
    for _, prow in fc_parent.iterrows():
        wk = prow["_wk"]
        market = float(prow["Total_Market_AE_Volume"] or 0.0)
        amg_ae = float(prow["AMG_AE"] or 0.0)
        mix_w = mix_fc.loc[mix_fc["WEEK_ENDING_DATE"] == wk]
        inj_w = (
            inj.loc[inj["WEEK_ENDING_DATE"] == wk]
            if not inj.empty
            else pd.DataFrame(columns=["Owner", "I_FORECAST"])
        )
        i_map = (
            inj_w.set_index("Owner")["I_FORECAST"].to_dict() if not inj_w.empty else {}
        )
        inject_sum = float(sum(float(i_map.get(o, 0.0) or 0.0) for o in AMG_L3_OWNERS))
        a_base = max(0.0, amg_ae - inject_sum)
        raw_pi: Dict[str, float] = {}
        for owner in AMG_L3_OWNERS:
            if not mix_w.empty and (mix_w["Owner"] == owner).any():
                raw_pi[owner] = float(
                    mix_w.loc[mix_w["Owner"] == owner, "Mix_Share"].iloc[0]
                )
            else:
                raw_pi[owner] = float(recency.get(owner, 0.0))
        s = sum(max(0.0, v) for v in raw_pi.values())
        if s <= 0:
            pi = {o: (100.0 / len(AMG_L3_OWNERS)) for o in AMG_L3_OWNERS}
        else:
            pi = {o: 100.0 * max(0.0, v) / s for o, v in raw_pi.items()}
        ae_map = {
            o: (pi[o] / 100.0) * a_base + float(i_map.get(o, 0.0) or 0.0)
            for o in AMG_L3_OWNERS
        }
        ae_sum = sum(ae_map.values())
        if ae_sum > 0 and abs(ae_sum - amg_ae) > 1e-6:
            scale = amg_ae / ae_sum
            ae_map = {o: v * scale for o, v in ae_map.items()}
        for owner in AMG_L3_OWNERS:
            ae = ae_map[owner]
            fc_rows.append(
                {
                    "Week Ending Date": wk,
                    "Owner": owner,
                    "Total_Market_AE_Volume": market,
                    "Active_Share": (100.0 * ae / market) if market > 0 else 0.0,
                    "Data_Type": "Forecast",
                    "parent_owner": AMG_PARENT,
                    "bu_id": bu_lookup.get(owner, ""),
                    "Mix_Share": pi[owner],
                }
            )
    panel = pd.concat([act_rows, pd.DataFrame(fc_rows)], ignore_index=True)
    panel["Week Ending Date"] = pd.to_datetime(panel["Week Ending Date"])
    return _add_ytd(panel, e_score)


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    out = df.copy()
    out["Week Ending Date"] = pd.to_datetime(out["Week Ending Date"]).dt.strftime(
        "%Y-%m-%d"
    )
    out.to_parquet(tmp, index=False)
    tmp.replace(path)
    # CSV copy so S3 csv scope (model/data/*.csv) picks this up without s3_pull edits.
    csv_tmp = L3_WEEKLY_CSV.with_suffix(".csv.tmp")
    out.to_csv(csv_tmp, index=False)
    csv_tmp.replace(L3_WEEKLY_CSV)


def _additivity_report(panel: pd.DataFrame, parent_amg: pd.DataFrame) -> Dict[str, Any]:
    p = panel.copy()
    p["_wk"] = pd.to_datetime(p["Week Ending Date"])
    child_ae = (
        p.groupby("_wk", as_index=False)
        .agg(child_share=("Active_Share", "sum"), data_type=("Data_Type", "first"))
    )
    amg = parent_amg.copy()
    amg["_wk"] = pd.to_datetime(amg["Week Ending Date"])
    m = child_ae.merge(
        amg[["_wk", "Active_Share"]].rename(columns={"Active_Share": "amg_share"}),
        on="_wk",
        how="inner",
    )
    m["gap"] = (m["child_share"] - m["amg_share"]).abs()
    last_act = m.loc[m["data_type"] == "Actual"].sort_values("_wk")
    last_fc = m.loc[m["data_type"] == "Forecast"].sort_values("_wk")
    return {
        "max_abs_gap_pp": float(m["gap"].max()) if not m.empty else None,
        "last_actual_week": last_act["_wk"].max().strftime("%Y-%m-%d")
        if not last_act.empty
        else None,
        "last_actual_gap_pp": float(last_act["gap"].iloc[-1]) if not last_act.empty else None,
        "first_forecast_week": last_fc["_wk"].min().strftime("%Y-%m-%d")
        if not last_fc.empty
        else None,
        "first_forecast_gap_pp": float(last_fc["gap"].iloc[0]) if not last_fc.empty else None,
    }


def refresh(parent_weekly: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Pull L3 CSV, fit mix, split 75k inject, write parquet. Parent is source of truth."""
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {"book_gate_ae": BOOK_GATE_AE, "volume_threshold_ae": VOLUME_THRESHOLD_AE}
    try:
        summary["pull_actuals"] = pull_l3_actuals_csv()
    except Exception as e:
        logger.exception("amg_l3: pull_l3_actuals_csv failed")
        summary["pull_actuals"] = {"ok": False, "error": str(e)}
        if not L3_CSV.is_file():
            raise

    try:
        from model.amg_l3_titles import pull_title_weeks

        summary["pull_title_weeks"] = pull_title_weeks()
    except Exception as e:
        logger.exception("amg_l3: pull_title_weeks failed")
        summary["pull_title_weeks"] = {"ok": False, "error": str(e)}

    actuals = load_l3_actuals()
    i_hist = historical_75k_ae_by_l3()
    mix_hist = residual_mix_history(actuals, i_hist)
    recency_weeks, recency_alpha = _recency_params()
    models = _fit_prophets(mix_hist)
    recency = _recency_means(mix_hist, recency_weeks)
    e_score = conformal_e80(mix_hist, models, recency, recency_alpha)

    try:
        parent_amg = _parent_amg_frame(parent_weekly)
        summary["parent"] = "weekly_engine"
    except Exception as e:
        logger.exception("amg_l3: parent weekly unavailable; actuals-only panel")
        summary["parent"] = {"ok": False, "error": str(e)}
        mkt = load_parent_market()
        fy = luminate_year.latest_year()
        mkt = mkt.loc[luminate_year.weeks_in_year_mask(mkt["WEEK_ENDING_DATE"], fy)]
        parent_amg = pd.DataFrame(
            {
                "Week Ending Date": mkt["WEEK_ENDING_DATE"],
                "Owner": AMG_PARENT,
                "Total_Market_AE_Volume": mkt["MARKET_AE"],
                "Active_Share": mkt["AMG_SHARE_PCT"],
                "Data_Type": "Actual",
            }
        )
    fut = parent_amg.loc[parent_amg["Data_Type"].astype(str) == "Forecast"]
    future_weeks = pd.DatetimeIndex(pd.to_datetime(fut["Week Ending Date"]).unique())
    mix_fc = (
        forecast_mix(models, recency, future_weeks, recency_alpha)
        if len(future_weeks)
        else pd.DataFrame(columns=["WEEK_ENDING_DATE", "Owner", "Mix_Share"])
    )

    releases = _expected_release_maps()
    amg_labels = {AMG_PARENT, *AMG_L3_CHILDREN, AMG_L3_OTHER}
    mrelg_ids = [
        str(r.get("mrelg_id") or "").strip()
        for r in releases
        if str(r.get("label") or "").strip() in amg_labels
    ]
    try:
        summary["pull_l3_map"] = pull_expected_releases_l3_map(mrelg_ids)
    except Exception as e:
        logger.exception("amg_l3: L3 map pull failed; inject uses label fallback")
        summary["pull_l3_map"] = {"ok": False, "error": str(e)}
    l3_map = _load_l3_map()
    inject = inject_by_l3(parent_amg, releases, l3_map)

    panel = build_panel(actuals, parent_amg, mix_fc, inject, e_score, recency)
    _atomic_parquet(panel, L3_WEEKLY_PATH)
    add = _additivity_report(panel, parent_amg)
    meta = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "recency_weeks": recency_weeks,
        "recency_alpha": recency_alpha,
        "e_score": e_score,
        "book_gate_ae": BOOK_GATE_AE,
        "volume_threshold_ae": VOLUME_THRESHOLD_AE,
        "n_actual_rows": int((panel["Data_Type"] == "Actual").sum()),
        "n_forecast_rows": int((panel["Data_Type"] == "Forecast").sum()),
        "recency_mix_pct": recency,
        "additivity": add,
        "prophet_owners": list(models.keys()),
        "l3_map_rows": int(len(l3_map)),
        "inject_rows": int(len(inject)),
    }
    METADATA_PATH.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    clear_cache()
    with _CACHE_LOCK:
        global _CACHE
        _CACHE = panel.copy()
    summary.update(
        {
            "ok": True,
            "e_score": e_score,
            "additivity": add,
            "parquet": str(L3_WEEKLY_PATH),
            "n_rows": int(len(panel)),
            "inject_rows": int(len(inject)),
        }
    )
    logger.info("amg_l3.refresh: %s", {k: summary[k] for k in ("ok", "e_score", "additivity", "n_rows")})
    return summary


def _read_parquet() -> pd.DataFrame:
    if L3_WEEKLY_PATH.is_file():
        return pd.read_parquet(L3_WEEKLY_PATH)
    if L3_WEEKLY_CSV.is_file():
        return pd.read_csv(L3_WEEKLY_CSV)
    return pd.DataFrame()


def get_amg_l3_forecasts(
    week_ending_date: str | None = None,
    year: int | None = None,
    *,
    use_freeze: bool = True,
) -> pd.DataFrame:
    """Served L3 panel. Same date filter as get_marketshare_forecasts."""
    y = luminate_year.resolve_year(year) if year is not None else luminate_year.latest_year()
    if use_freeze and luminate_year.is_frozen(y):
        frozen = luminate_year.load_frozen_amg_l3(y)
        if not frozen.empty:
            out = frozen.copy()
            if week_ending_date is not None:
                wk = str(week_ending_date).strip()[:10]
                mask = out["Week Ending Date"].astype(str).str[:10] == wk
                return out.loc[mask].copy()
            return out

    global _CACHE
    with _CACHE_LOCK:
        cached = None if _CACHE is None else _CACHE.copy()
    if cached is None:
        cached = _read_parquet()
        if cached.empty:
            return cached
        with _CACHE_LOCK:
            _CACHE = cached.copy()
    out = cached.copy()
    if "Week Ending Date" in out.columns:
        mask_year = luminate_year.weeks_in_year_mask(out["Week Ending Date"], y)
        out = out.loc[mask_year].copy()
    if week_ending_date is not None:
        wk = str(week_ending_date).strip()[:10]
        mask = out["Week Ending Date"].astype(str).str[:10] == wk
        return out.loc[mask].copy()
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summary = refresh()
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
