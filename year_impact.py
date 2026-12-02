"""
Most-impactful Current-US titles for one Luminate YEAR (option B).

Rank = share of the inverted Current pie:
    share_pts = 100 * Σ(title AE in YEAR weeks) / Σ(market AE in YEAR weeks)

Universe is the attribution floor (≥2,500 AE) after the 18-month Current-age
cut in ``prep_mrelg``. Independents / unmapped owners stay on the list.

Rebuild while ``year == latest_year()``. The first weekly cron after YEAR
flips (2026 → 2027) rewrites the completed year's highlights + weekly
Actual AE once and marks finalized; later jobs skip it. Does not write
boot.json — archive 75k curves stay a live street-year SQLite filter.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

import change_attribution
import luminate_year
from model.amg_l3_labels import BOOK_GATE_AE
from model.marketshare_labels import CURRENT_DATA_ALL_CSV, MARKET_ANCHOR_LABEL, TARGET_LABELS

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "model" / "data"
INDEX_CSV = DATA_DIR / "year_impact_index.csv"
CURRENT_CSV = DATA_DIR / CURRENT_DATA_ALL_CSV

TOP_N_STORE = 100
DEFAULT_SERVE_N = 50
RANK_METRIC = "fy_ae_share_pts"
RANK_METRIC_NOTE = (
    "100 * title FY Current AE / inverted Current-US market AE in that Luminate YEAR"
)

CSV_COLS = [
    "rank",
    "mrelg_id",
    "title",
    "artist",
    "owner_label",
    "level_2_distributor",
    "level_3_distributor",
    "first_sale_date",
    "fw_week_end_date",
    "fw_ae",
    "fy_ae",
    "peak_ae",
    "n_weeks",
    "share_pts",
    "abs_delta_ae",
    "in_75k_book",
    "on_75k_board",
    "in_panel",
    "is_amg",
    "is_new_in_year",
    "fw_streams",
    "fw_songs",
    "fw_sales",
    "fy_vol",
]

WEEKS_COLS = ["mrelg_id", "week_end_date", "ae", "owner_label"]


def impact_csv_path(year: int) -> Path:
    return DATA_DIR / f"year_impact_releases_{int(year)}.csv"


def impact_weeks_path(year: int) -> Path:
    return DATA_DIR / f"year_impact_weeks_{int(year)}.csv"


def _index() -> pd.DataFrame:
    if not INDEX_CSV.is_file():
        return pd.DataFrame(
            columns=[
                "YEAR",
                "FINALIZED",
                "BUILT_AT",
                "LAST_ACTUAL_WEEK",
                "N_TITLES",
                "YEAR_MARKET_AE",
                "RANK_METRIC",
            ]
        )
    df = pd.read_csv(INDEX_CSV)
    df.columns = [str(c).strip().upper() for c in df.columns]
    return df


def is_finalized(year: int) -> bool:
    idx = _index()
    if idx.empty or "YEAR" not in idx.columns:
        return False
    years = pd.to_numeric(idx["YEAR"], errors="coerce")
    hit = idx.loc[years == int(year)]
    if hit.empty or "FINALIZED" not in hit.columns:
        return False
    val = hit.iloc[-1]["FINALIZED"]
    return bool(int(val)) if pd.notna(val) else False


def _archive_artifacts_complete(year: int) -> bool:
    """Finalized highlights + weekly Actual AE CSVs both on disk."""
    return (
        is_finalized(year)
        and impact_csv_path(year).is_file()
        and impact_weeks_path(year).is_file()
    )


def _mark_index(
    year: int,
    *,
    finalized: bool,
    last_actual: str,
    n_titles: int,
    year_market_ae: float,
) -> None:
    idx = _index()
    row = {
        "YEAR": int(year),
        "FINALIZED": int(bool(finalized)),
        "BUILT_AT": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "LAST_ACTUAL_WEEK": last_actual,
        "N_TITLES": int(n_titles),
        "YEAR_MARKET_AE": float(year_market_ae),
        "RANK_METRIC": RANK_METRIC,
    }
    idx = pd.concat([idx, pd.DataFrame([row])], ignore_index=True)
    idx = idx.drop_duplicates(subset=["YEAR"], keep="last")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    idx.to_csv(INDEX_CSV, index=False)


def _index_row(year: int) -> dict[str, Any]:
    idx = _index()
    if idx.empty or "YEAR" not in idx.columns:
        return {}
    years = pd.to_numeric(idx["YEAR"], errors="coerce")
    hit = idx.loc[years == int(year)]
    if hit.empty:
        return {}
    return hit.iloc[-1].to_dict()


def _street_year_series(streets: pd.Series) -> pd.Series:
    d = pd.to_datetime(streets, errors="coerce")
    weekday = d.dt.weekday
    ahead = (3 - weekday) % 7
    thu = d + pd.to_timedelta(ahead, unit="D")
    return luminate_year.year_series(thu)


def _invert_market_ae() -> pd.DataFrame:
    """AMG-inverted Current-US market AE, one row per Thursday."""
    if not CURRENT_CSV.is_file():
        return pd.DataFrame(columns=["WEEK_END_DATE", "MARKET_AE"])
    header = [
        str(c).strip().lstrip("\ufeff")
        for c in pd.read_csv(CURRENT_CSV, nrows=0).columns
    ]
    cols = {c.upper(): c for c in header}
    need = ("WEEK_ENDING_DATE", "LABEL_NAME", "ALBUM_EQUIVALENT", "ALBUM_EQUIVALENT_SHARE")
    if any(k not in cols for k in need):
        return pd.DataFrame(columns=["WEEK_END_DATE", "MARKET_AE"])
    usecols = [cols[k] for k in need]
    extra = []
    if "COUNTRY_CODE" in cols:
        extra.append(cols["COUNTRY_CODE"])
    if "RELEASE_AGE" in cols:
        extra.append(cols["RELEASE_AGE"])
    df = pd.read_csv(CURRENT_CSV, usecols=usecols + extra)
    df.columns = [str(c).strip().upper() for c in df.columns]
    if "COUNTRY_CODE" in df.columns:
        df = df.loc[df["COUNTRY_CODE"].astype(str).str.upper() == "US"]
    if "RELEASE_AGE" in df.columns:
        ra = df["RELEASE_AGE"].astype(str).str.strip().str.casefold()
        df = df.loc[ra == "current"]
    df = df.loc[df["LABEL_NAME"].astype(str).str.strip() == MARKET_ANCHOR_LABEL]
    ae = pd.to_numeric(df["ALBUM_EQUIVALENT"], errors="coerce")
    share = change_attribution._share_to_frac(df["ALBUM_EQUIVALENT_SHARE"])
    df = df.loc[(share > 0) & ae.notna()].copy()
    df["MARKET_AE"] = ae.loc[df.index] / share.loc[df.index]
    df["WEEK_END_DATE"] = pd.to_datetime(df["WEEK_ENDING_DATE"], errors="coerce")
    df = df.loc[df["WEEK_END_DATE"].notna()]
    out = (
        df[["WEEK_END_DATE", "MARKET_AE"]]
        .sort_values("WEEK_END_DATE")
        .drop_duplicates("WEEK_END_DATE", keep="last")
        .reset_index(drop=True)
    )
    return out


def _year_market(year: int) -> pd.DataFrame:
    mkt = _invert_market_ae()
    if mkt.empty:
        try:
            weeks = change_attribution.load_week_market()
        except FileNotFoundError:
            return pd.DataFrame(columns=["WEEK_END_DATE", "MARKET_AE"])
        if weeks.empty:
            return pd.DataFrame(columns=["WEEK_END_DATE", "MARKET_AE"])
        weeks = weeks.rename(
            columns={"week_end_date": "WEEK_END_DATE", "market_ae": "MARKET_AE"}
        )
        weeks["WEEK_END_DATE"] = pd.to_datetime(weeks["WEEK_END_DATE"], errors="coerce")
        weeks["MARKET_AE"] = pd.to_numeric(weeks["MARKET_AE"], errors="coerce")
        mkt = weeks[["WEEK_END_DATE", "MARKET_AE"]]
    years = luminate_year.year_series(mkt["WEEK_END_DATE"])
    return mkt.loc[years == int(year)].copy()


def _expected_fw_fy() -> pd.DataFrame:
    empty = pd.DataFrame(
        columns=["mrelg_id", "fw_streams", "fw_songs", "fw_sales", "fy_vol"]
    )
    try:
        from sqlite_handler import ensure_expected_releases_fw_columns, sqlite_connect

        with sqlite_connect() as conn:
            ensure_expected_releases_fw_columns(conn)
            df = pd.read_sql_query(
                """
                SELECT TRIM(MRELG_ID) AS mrelg_id,
                       FW_STREAMS AS fw_streams,
                       FW_SONGS AS fw_songs,
                       FW_SALES AS fw_sales,
                       FY_VOL AS fy_vol
                FROM EXPECTED_RELEASES
                WHERE MRELG_ID IS NOT NULL AND TRIM(MRELG_ID) != ''
                """,
                conn,
            )
    except Exception:
        logger.exception("year_impact: EXPECTED_RELEASES join skipped")
        return empty
    if df.empty:
        return empty
    df["mrelg_id"] = df["mrelg_id"].astype(str)
    for col in ("fw_streams", "fw_songs", "fw_sales", "fy_vol"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.drop_duplicates("mrelg_id", keep="last")


def _metrics_at_fw(rows: pd.DataFrame) -> pd.DataFrame:
    """STREAMING / SONGS / SALES at the floor first-week, when booked in SQLite."""
    empty = pd.DataFrame(
        columns=["mrelg_id", "fw_week_end_date", "fw_streams", "fw_songs", "fw_sales"]
    )
    if rows.empty:
        return empty
    ids = [str(x) for x in rows["mrelg_id"].tolist() if str(x)]
    if not ids:
        return empty
    try:
        from sqlite_handler import sqlite_connect

        placeholders = ",".join("?" * len(ids))
        with sqlite_connect() as conn:
            df = pd.read_sql_query(
                f"""
                SELECT TRIM(MRELG_ID) AS mrelg_id,
                       WEEK_ENDING_DATE AS fw_week_end_date,
                       STREAMING_EQUIVALENT AS fw_streams,
                       SONG_SALE_EQUIVALENT AS fw_songs,
                       PRODUCT_SALES AS fw_sales
                FROM MARKETSHARE_RELEASE_METRICS
                WHERE MRELG_ID IS NOT NULL AND TRIM(MRELG_ID) IN ({placeholders})
                """,
                conn,
                params=ids,
            )
    except Exception:
        logger.debug("year_impact: MARKETSHARE_RELEASE_METRICS join skipped", exc_info=True)
        return empty
    if df.empty:
        return empty
    df["mrelg_id"] = df["mrelg_id"].astype(str)
    df["fw_week_end_date"] = pd.to_datetime(df["fw_week_end_date"], errors="coerce").dt.strftime(
        "%Y-%m-%d"
    )
    want = rows[["mrelg_id", "fw_week_end_date"]].copy()
    want["fw_week_end_date"] = pd.to_datetime(want["fw_week_end_date"], errors="coerce").dt.strftime(
        "%Y-%m-%d"
    )
    merged = want.merge(df, on=["mrelg_id", "fw_week_end_date"], how="left")
    for col in ("fw_streams", "fw_songs", "fw_sales"):
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    return merged


def build_year_impact(year: int, *, finalized: bool) -> dict[str, Any]:
    y = int(year)
    floor = change_attribution.load_prepped_mrelg()
    if floor.empty:
        raise FileNotFoundError("attribution floor is empty; cannot rank year impact")
    floor["YEAR"] = luminate_year.year_series(floor["WEEK_END_DATE"])
    df = floor.loc[floor["YEAR"] == y].copy()
    if df.empty:
        raise ValueError(f"no Current-floor weeks for Luminate YEAR={y}")

    market = _year_market(y)
    if market.empty:
        raise ValueError(f"no inverted market AE for Luminate YEAR={y}")
    year_market_ae = float(pd.to_numeric(market["MARKET_AE"], errors="coerce").sum())
    if year_market_ae <= 0:
        raise ValueError(f"inverted market AE is 0 for Luminate YEAR={y}")

    last_actual = pd.to_datetime(df["WEEK_END_DATE"]).max().strftime("%Y-%m-%d")
    first = df.sort_values(["MRELG_ID", "WEEK_END_DATE"]).drop_duplicates(
        "MRELG_ID", keep="first"
    )
    fw = first[["MRELG_ID", "WEEK_END_DATE", "AE"]].rename(
        columns={"WEEK_END_DATE": "fw_week_end_date", "AE": "fw_ae", "MRELG_ID": "mrelg_id"}
    )

    g = df.groupby("MRELG_ID", sort=False)
    agg = g.agg(
        title=("TITLE", "last"),
        artist=("ARTIST", "last"),
        owner_label=("OWNER_LABEL", "last"),
        level_2_distributor=("LEVEL_2_DISTRIBUTOR", "last"),
        level_3_distributor=("LEVEL_3_DISTRIBUTOR", "last"),
        first_sale_date=("FIRST_SALE_DATE", "min"),
        fy_ae=("AE", "sum"),
        peak_ae=("AE", "max"),
        n_weeks=("WEEK_END_DATE", "nunique"),
        abs_delta_ae=("DELTA_AE", lambda s: float(np.nansum(np.abs(s)))),
        in_panel=("IN_PANEL", "max"),
        is_amg=("IS_AMG", "max"),
    ).reset_index()
    agg = agg.rename(columns={"MRELG_ID": "mrelg_id"})
    agg["mrelg_id"] = agg["mrelg_id"].astype(str)
    fw["mrelg_id"] = fw["mrelg_id"].astype(str)
    agg = agg.merge(fw, on="mrelg_id", how="left")
    agg["share_pts"] = 100.0 * pd.to_numeric(agg["fy_ae"], errors="coerce") / year_market_ae
    agg["in_75k_book"] = pd.to_numeric(agg["peak_ae"], errors="coerce") >= float(BOOK_GATE_AE)
    agg["is_new_in_year"] = _street_year_series(agg["first_sale_date"]) == y
    agg["in_panel"] = agg["in_panel"].fillna(False).astype(bool)
    agg["is_amg"] = agg["is_amg"].fillna(False).astype(bool)

    ranked = agg.sort_values(
        ["share_pts", "fy_ae", "peak_ae"], ascending=False, kind="mergesort"
    ).reset_index(drop=True)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    stored = ranked.head(TOP_N_STORE).copy()

    stored["first_sale_date"] = pd.to_datetime(
        stored["first_sale_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    stored["fw_week_end_date"] = pd.to_datetime(
        stored["fw_week_end_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")

    extras = _expected_fw_fy()
    if not extras.empty:
        stored = stored.merge(extras, on="mrelg_id", how="left")
    else:
        stored["fw_streams"] = np.nan
        stored["fw_songs"] = np.nan
        stored["fw_sales"] = np.nan
        stored["fy_vol"] = np.nan

    metrics = _metrics_at_fw(stored[["mrelg_id", "fw_week_end_date"]])
    if not metrics.empty:
        stored = stored.merge(
            metrics,
            on=["mrelg_id", "fw_week_end_date"],
            how="left",
            suffixes=("", "_m"),
        )
        for col in ("fw_streams", "fw_songs", "fw_sales"):
            alt = f"{col}_m"
            if alt in stored.columns:
                stored[col] = stored[col].where(stored[col].notna(), stored[alt])
                stored = stored.drop(columns=[alt])
    for col in ("fw_ae", "fy_ae", "peak_ae", "abs_delta_ae"):
        stored[col] = pd.to_numeric(stored[col], errors="coerce").round(1)
    stored["share_pts"] = pd.to_numeric(stored["share_pts"], errors="coerce").round(4)
    for col in ("fw_streams", "fw_songs", "fw_sales", "fy_vol"):
        stored[col] = pd.to_numeric(stored[col], errors="coerce")
        stored.loc[stored[col] <= 0, col] = np.nan
    stored["in_75k_book"] = stored["in_75k_book"].astype(int)
    if extras.empty:
        stored["on_75k_board"] = 0
    else:
        stored["on_75k_board"] = stored["mrelg_id"].isin(
            set(extras["mrelg_id"].astype(str))
        ).astype(int)
    stored["in_panel"] = stored["in_panel"].astype(int)
    stored["is_amg"] = stored["is_amg"].astype(int)
    stored["is_new_in_year"] = stored["is_new_in_year"].fillna(False).astype(int)
    stored["n_weeks"] = pd.to_numeric(stored["n_weeks"], errors="coerce").fillna(0).astype(int)
    stored["rank"] = stored["rank"].astype(int)
    for col in ("title", "artist", "owner_label", "level_2_distributor", "level_3_distributor"):
        stored[col] = stored[col].fillna("").astype(str)

    out = stored[CSV_COLS]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = impact_csv_path(y)
    out.to_csv(path, index=False)
    _write_year_weeks(y, df, stored["mrelg_id"].astype(str).tolist())
    _mark_index(
        y,
        finalized=finalized,
        last_actual=last_actual,
        n_titles=int(len(out)),
        year_market_ae=year_market_ae,
    )
    summary = {
        "year": y,
        "finalized": bool(finalized),
        "rows": int(len(out)),
        "last_actual_week": last_actual,
        "year_market_ae": round(year_market_ae, 1),
        "path": path.name,
    }
    logger.info("year_impact: %s", summary)
    return summary


def _write_year_weeks(year: int, floor_year: pd.DataFrame, mrelg_ids: list[str]) -> Path:
    """Persist YEAR-week Actual AE for stored titles so archive popups can freeze."""
    ids = {str(x) for x in mrelg_ids if str(x).strip()}
    path = impact_weeks_path(year)
    if not ids or floor_year.empty:
        pd.DataFrame(columns=WEEKS_COLS).to_csv(path, index=False)
        return path
    w = floor_year.loc[floor_year["MRELG_ID"].astype(str).isin(ids)].copy()
    if w.empty:
        pd.DataFrame(columns=WEEKS_COLS).to_csv(path, index=False)
        return path
    w["mrelg_id"] = w["MRELG_ID"].astype(str)
    w["week_end_date"] = pd.to_datetime(w["WEEK_END_DATE"], errors="coerce").dt.strftime(
        "%Y-%m-%d"
    )
    w["ae"] = pd.to_numeric(w["AE"], errors="coerce").round(1)
    w["owner_label"] = w["OWNER_LABEL"].fillna("").astype(str)
    w = w.loc[w["week_end_date"].notna() & w["ae"].notna()]
    w = w[WEEKS_COLS].sort_values(["mrelg_id", "week_end_date"]).reset_index(drop=True)
    w.to_csv(path, index=False)
    return path


def _load_year_weeks(year: int) -> dict[str, list[dict[str, Any]]]:
    path = impact_weeks_path(year)
    if not path.is_file():
        return {}
    w = pd.read_csv(path)
    if w.empty:
        return {}
    w.columns = [str(c).strip().lower() for c in w.columns]
    if "mrelg_id" not in w.columns or "week_end_date" not in w.columns:
        return {}
    w["mrelg_id"] = w["mrelg_id"].astype(str)
    w["week_end_date"] = pd.to_datetime(w["week_end_date"], errors="coerce").dt.strftime(
        "%Y-%m-%d"
    )
    w["ae"] = pd.to_numeric(w["ae"], errors="coerce")
    w = w.loc[w["week_end_date"].notna() & w["ae"].notna()]
    out: dict[str, list[dict[str, Any]]] = {}
    for mid, g in w.sort_values("week_end_date").groupby("mrelg_id", sort=False):
        out[str(mid)] = [
            {
                "week_end_date": str(r.week_end_date),
                "ae": round(float(r.ae), 1),
                "data_type": "Actual",
            }
            for r in g.itertuples(index=False)
        ]
    return out


def _pie_owner(owner_label: str) -> str:
    lab = str(owner_label or "").strip()
    if lab in TARGET_LABELS:
        return lab
    return "Other"


def refresh_year_impact_lists() -> dict[str, Any]:
    """
    Weekly cron: rebuild the live YEAR as YTD (finalized=False).

    YEAR-flip: when current_data_all first contains a newer YEAR (e.g. 2027
    on the first Monday after 2027-01-08), rewrite each prior year's
    highlights + weekly Actual AE once, mark finalized, then never
    overwrite. Does not write boot.json.
    """
    try:
        latest = luminate_year.latest_year()
    except FileNotFoundError as e:
        logger.warning("year_impact: %s", e)
        return {"ok": False, "error": str(e)}

    prior = luminate_year.completed_years(latest)
    pending = [y for y in prior if not _archive_artifacts_complete(y)]
    summary: dict[str, Any] = {
        "ok": True,
        "latest_year": latest,
        "year_flip": bool(pending),
        "built": [],
        "frozen": [],
        "skipped": [],
    }
    try:
        summary["built"].append(build_year_impact(latest, finalized=False))
    except Exception as e:
        logger.exception("year_impact: latest YEAR=%s failed", latest)
        summary["ok"] = False
        summary["error"] = str(e)
        summary["skipped"].append({"year": latest, "reason": "build_failed"})

    if pending:
        logger.info(
            "year_impact: YEAR flip latest=%s; freeze archive+AE for %s (no boot.json)",
            latest,
            pending,
        )
    for y in prior:
        if _archive_artifacts_complete(y):
            summary["skipped"].append({"year": y, "reason": "finalized"})
            continue
        try:
            built = build_year_impact(y, finalized=True)
            summary["frozen"].append(built)
            summary["built"].append(built)
        except Exception:
            logger.exception("year_impact: freeze YEAR=%s failed", y)
            summary["skipped"].append({"year": y, "reason": "freeze_failed"})
    return summary


def _row_to_record(row: pd.Series) -> dict[str, Any]:
    def _num(key: str) -> Optional[float]:
        v = row.get(key)
        if v is None or (isinstance(v, float) and pd.isna(v)) or pd.isna(v):
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    def _bool(key: str) -> bool:
        v = row.get(key)
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return False
        try:
            return bool(int(v))
        except (TypeError, ValueError):
            return bool(v)

    def _str(key: str) -> str:
        v = row.get(key)
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return ""
        return str(v)

    return {
        "rank": int(row.get("rank") or 0),
        "mrelg_id": _str("mrelg_id"),
        "title": _str("title"),
        "artist": _str("artist"),
        "owner_label": _str("owner_label"),
        "level_2_distributor": _str("level_2_distributor"),
        "level_3_distributor": _str("level_3_distributor"),
        "first_sale_date": _str("first_sale_date") or None,
        "fw_week_end_date": _str("fw_week_end_date") or None,
        "fw_ae": _num("fw_ae"),
        "fy_ae": _num("fy_ae"),
        "peak_ae": _num("peak_ae"),
        "n_weeks": int(row.get("n_weeks") or 0),
        "share_pts": _num("share_pts"),
        "abs_delta_ae": _num("abs_delta_ae"),
        "in_75k_book": _bool("in_75k_book"),
        "on_75k_board": _bool("on_75k_board"),
        "in_panel": _bool("in_panel"),
        "is_amg": _bool("is_amg"),
        "is_new_in_year": _bool("is_new_in_year"),
        "pie_owner": _pie_owner(_str("owner_label")),
        "fw_streams": _num("fw_streams"),
        "fw_songs": _num("fw_songs"),
        "fw_sales": _num("fw_sales"),
        "fy_vol": _num("fy_vol"),
    }


def serve(
    year: Optional[int] = None,
    *,
    limit: Optional[int] = None,
    include_weekly: bool = False,
) -> dict[str, Any]:
    y = luminate_year.resolve_year(year)
    path = impact_csv_path(y)
    if not path.is_file():
        raise FileNotFoundError(
            f"year_impact_releases_{y}.csv not found; run refresh_year_impact_lists"
        )
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    n = DEFAULT_SERVE_N if limit is None else int(limit)
    n = max(1, min(n, TOP_N_STORE, int(len(df))))
    weeks = _load_year_weeks(y) if include_weekly else {}
    rows = []
    for _, r in df.head(n).iterrows():
        rec = _row_to_record(r)
        if include_weekly:
            rec["weekly"] = weeks.get(rec["mrelg_id"], [])
            rec["n_weeks_weekly"] = len(rec["weekly"])
        rows.append(rec)
    meta = _index_row(y)
    year_market = meta.get("YEAR_MARKET_AE")
    try:
        year_market_ae = float(year_market) if year_market is not None and pd.notna(year_market) else None
    except (TypeError, ValueError):
        year_market_ae = None
    built_at = meta.get("BUILT_AT")
    last_actual = meta.get("LAST_ACTUAL_WEEK")
    finalized = is_finalized(y) if y < luminate_year.latest_year() else False
    return {
        "year": y,
        "finalized": bool(finalized),
        "rank_metric": RANK_METRIC,
        "rank_metric_note": RANK_METRIC_NOTE,
        "floor_min_ae": change_attribution.MIN_AE,
        "book_gate_ae": float(BOOK_GATE_AE),
        "top_n": n,
        "last_actual_week": None if last_actual is None or pd.isna(last_actual) else str(last_actual),
        "built_at": None if built_at is None or pd.isna(built_at) else str(built_at),
        "year_market_ae": year_market_ae,
        "count": len(rows),
        "releases": rows,
    }


def serve_one(mrelg_id: str, year: Optional[int] = None) -> dict[str, Any]:
    """One ranked title plus its frozen YEAR weekly Actuals."""
    mid = str(mrelg_id or "").strip()
    if not mid:
        raise ValueError("mrelg_id is required")
    payload = serve(year, limit=TOP_N_STORE, include_weekly=True)
    for row in payload.get("releases") or []:
        if str(row.get("mrelg_id") or "") == mid:
            return {
                **payload,
                "count": 1,
                "releases": [row],
            }
    y = payload.get("year")
    raise FileNotFoundError(
        f"{mid} is not in year_impact_releases_{y}.csv (top {TOP_N_STORE})"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(refresh_year_impact_lists())
