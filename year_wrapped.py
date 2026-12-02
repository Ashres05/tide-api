"""
AMG marketshare Wrapped for one Luminate YEAR.

Rebuilt weekly while ``year == latest_year()``. The first weekly cron after
YEAR flips (2026 → 2027) rewrites the JSON once, marks finalized, then
never overwrites. Does not write boot.json.

Slide keys in ``slides`` are FE display order (weeks-up and movement weeks
are 2 and 3). Album art is ``/v1/album_art/{mrelg_id}``. Volume slides are
``market_by_year``, ``amg_by_year``, ``market_amg_move``, and
``labels_vs_market``. Raw ``volume`` stays on the payload (not a slide):
monthly + yearly for the wrapped YEAR, yearly-only for prior years, live
prior years cut at the same Luminate WEEK_NUM.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

import change_attribution
import luminate_year
from model.amg_l3_labels import AMG_L3_CHILDREN
from model.marketshare_labels import MARKET_ANCHOR_LABEL, TARGET_LABELS

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "model" / "data"
INDEX_CSV = DATA_DIR / "year_wrapped_index.csv"

TOP_AMG_N = 5
TOP_L3_N = 5
MOVEMENT_WEEKS_N = 10
MOVEMENT_BPS = change_attribution.TAU_DELTA_BPS
CAUSES_PER_WEEK = 5
ALSO_DROPS_N = 2
AMG = MARKET_ANCHOR_LABEL

SLIDE_ORDER = [
    "top_release",
    "weeks_share_up",
    "movement_weeks",
    "top_releases",
    "release_counts",
    "l3_top_releases",
    "ytd_share",
    "market_by_year",
    "amg_by_year",
    "market_amg_move",
    "labels_vs_market",
]


def wrapped_path(year: int) -> Path:
    return DATA_DIR / f"year_wrapped_{int(year)}.json"


def _index() -> pd.DataFrame:
    if not INDEX_CSV.is_file():
        return pd.DataFrame(
            columns=["YEAR", "FINALIZED", "BUILT_AT", "LAST_ACTUAL_WEEK"]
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


def _artifacts_complete(year: int) -> bool:
    return is_finalized(year) and wrapped_path(year).is_file()


def _mark_index(year: int, *, finalized: bool, last_actual: str) -> None:
    idx = _index()
    row = {
        "YEAR": int(year),
        "FINALIZED": int(bool(finalized)),
        "BUILT_AT": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "LAST_ACTUAL_WEEK": last_actual,
    }
    idx = pd.concat([idx, pd.DataFrame([row])], ignore_index=True)
    idx = idx.drop_duplicates(subset=["YEAR"], keep="last")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    idx.to_csv(INDEX_CSV, index=False)


def _json_safe(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        if pd.isna(obj) or not np.isfinite(float(obj)):
            return None
        return float(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d")
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return obj


def _num(v: Any, ndigits: Optional[int] = None) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if pd.isna(x) or not np.isfinite(x):
        return None
    if ndigits is not None:
        return round(x, ndigits)
    return x


def _iso(v: Any) -> Optional[str]:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    ts = pd.to_datetime(v, errors="coerce")
    if pd.isna(ts):
        s = str(v).strip()
        return s[:10] if s else None
    return ts.strftime("%Y-%m-%d")


def _canon_l3(raw: Any) -> Optional[str]:
    s = str(raw or "").strip()
    if not s:
        return None
    if s in AMG_L3_CHILDREN:
        return s
    key = s.casefold()
    aliases = {
        "atlantic": "Atlantic Records",
        "atlantic records": "Atlantic Records",
        "10k": "10K Projects",
        "10k projects": "10K Projects",
        "300": "300 Entertainment",
        "300 entertainment": "300 Entertainment",
    }
    return aliases.get(key)


def _artwork(mrelg_id: str) -> dict[str, Any]:
    mid = str(mrelg_id or "").strip()
    has = False
    if mid:
        try:
            import album_art

            has = album_art.lookup_s3_key(mid) is not None
        except Exception:
            has = False
    return {
        "artwork_url": f"/v1/album_art/{mid}" if mid else None,
        "has_artwork": bool(has),
    }


def _amg_year_floor(year: int) -> pd.DataFrame:
    floor = change_attribution.load_prepped_mrelg()
    if floor.empty:
        raise FileNotFoundError("attribution floor is empty; cannot build wrapped")
    floor = floor.copy()
    floor["YEAR"] = luminate_year.year_series(floor["WEEK_END_DATE"])
    amg = floor.loc[(floor["YEAR"] == int(year)) & (floor["IS_AMG"])].copy()
    if amg.empty:
        raise ValueError(f"no AMG Current-floor weeks for Luminate YEAR={year}")
    return amg


def _year_sum(df: pd.DataFrame, year: int, value_col: str) -> dict[str, float]:
    if df.empty or "week_end_date" not in df.columns:
        return {}
    out_df = df.copy()
    out_df["week_end_date"] = pd.to_datetime(out_df["week_end_date"], errors="coerce")
    years = luminate_year.year_series(out_df["week_end_date"])
    out_df = out_df.loc[years == int(year)].copy()
    if out_df.empty:
        return {}
    g = out_df.groupby("mrelg_id", sort=False)[value_col].sum()
    return {str(k): float(v) for k, v in g.items() if pd.notna(v)}


def _worldwide_streams_by_mrelg(
    year: int,
    mrelg_ids: list[str],
    streets: dict[str, str],
) -> dict[str, float]:
    """YEAR-week sum of worldwide OnDemand streams (not streaming-equivalent AE)."""
    ids = [str(x).strip() for x in mrelg_ids if str(x).strip()]
    if not ids:
        return {}
    got: dict[str, float] = {}
    try:
        from sqlite_handler import sqlite_connect

        placeholders = ",".join("?" * len(ids))
        with sqlite_connect() as conn:
            df = pd.read_sql_query(
                f"""
                SELECT TRIM(MRELG_ID) AS mrelg_id,
                       WEEK_ENDING_DATE AS week_end_date,
                       GLOBAL_STREAMS AS streams
                FROM MARKETSHARE_WEEKLY_GLOBAL_STREAMS
                WHERE MRELG_ID IS NOT NULL AND TRIM(MRELG_ID) IN ({placeholders})
                """,
                conn,
                params=ids,
            )
        got.update(_year_sum(df, year, "streams"))
    except Exception:
        logger.debug("year_wrapped: weekly global streams cache skipped", exc_info=True)

    missing = [mid for mid in ids if mid not in got]
    if not missing:
        return got
    try:
        from sqlite_handler import get_weekly_global_streams_for_mrelg
    except Exception:
        return got
    for mid in missing:
        street = streets.get(mid) or ""
        try:
            w = get_weekly_global_streams_for_mrelg(
                mid, street or None, refresh_if_stale=bool(street)
            )
        except Exception:
            logger.exception("year_wrapped: worldwide streams refresh failed mrelg=%s", mid)
            continue
        if w is None or w.empty:
            continue
        w = w.rename(columns=str.lower)
        w["mrelg_id"] = mid
        w = w.rename(columns={"week_ending_date": "week_end_date", "global_streams": "streams"})
        got.update(_year_sum(w, year, "streams"))
    return got


def _metrics_by_mrelg(
    year: int,
    mrelg_ids: list[str],
    streets: Optional[dict[str, str]] = None,
) -> dict[str, dict[str, Optional[float]]]:
    ids = [str(x).strip() for x in mrelg_ids if str(x).strip()]
    out: dict[str, dict[str, Optional[float]]] = {mid: {"fy_sales": None, "fy_streams": None} for mid in ids}
    if not ids:
        return out
    try:
        from sqlite_handler import sqlite_connect

        placeholders = ",".join("?" * len(ids))
        with sqlite_connect() as conn:
            df = pd.read_sql_query(
                f"""
                SELECT TRIM(MRELG_ID) AS mrelg_id,
                       WEEK_ENDING_DATE AS week_end_date,
                       PRODUCT_SALES AS sales
                FROM MARKETSHARE_RELEASE_METRICS
                WHERE MRELG_ID IS NOT NULL AND TRIM(MRELG_ID) IN ({placeholders})
                """,
                conn,
                params=ids,
            )
        sales = _year_sum(df, year, "sales")
        for mid, val in sales.items():
            out.setdefault(mid, {"fy_sales": None, "fy_streams": None})
            out[mid]["fy_sales"] = _num(val, 1)
    except Exception:
        logger.debug("year_wrapped: MARKETSHARE_RELEASE_METRICS skipped", exc_info=True)

    streams = _worldwide_streams_by_mrelg(year, ids, streets or {})
    for mid, val in streams.items():
        out.setdefault(mid, {"fy_sales": None, "fy_streams": None})
        out[mid]["fy_streams"] = _num(val, 0)
    return out


def _rank_amg_titles(amg: pd.DataFrame) -> pd.DataFrame:
    first = amg.sort_values(["MRELG_ID", "WEEK_END_DATE"]).drop_duplicates(
        "MRELG_ID", keep="first"
    )
    g = amg.groupby("MRELG_ID", sort=False)
    agg = g.agg(
        title=("TITLE", "last"),
        artist=("ARTIST", "last"),
        owner_label=("OWNER_LABEL", "last"),
        level_3_distributor=("LEVEL_3_DISTRIBUTOR", "last"),
        first_sale_date=("FIRST_SALE_DATE", "min"),
        fy_ae=("AE", "sum"),
        peak_ae=("AE", "max"),
        n_weeks=("WEEK_END_DATE", "nunique"),
    ).reset_index()
    agg = agg.rename(columns={"MRELG_ID": "mrelg_id"})
    agg["mrelg_id"] = agg["mrelg_id"].astype(str)
    agg["level_3_distributor"] = agg["level_3_distributor"].map(_canon_l3)
    agg["first_sale_date"] = pd.to_datetime(
        agg["first_sale_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    fw = first[["MRELG_ID", "WEEK_END_DATE"]].rename(
        columns={"MRELG_ID": "mrelg_id", "WEEK_END_DATE": "fw_week_end_date"}
    )
    fw["mrelg_id"] = fw["mrelg_id"].astype(str)
    fw["fw_week_end_date"] = pd.to_datetime(
        fw["fw_week_end_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    agg = agg.merge(fw, on="mrelg_id", how="left")
    agg = agg.sort_values(["fy_ae", "peak_ae"], ascending=False, kind="mergesort")
    agg.insert(0, "rank", np.arange(1, len(agg) + 1))
    return agg.reset_index(drop=True)


def _release_record(
    row: pd.Series,
    metrics: dict[str, dict[str, Optional[float]]],
) -> dict[str, Any]:
    mid = str(row.get("mrelg_id") or "")
    art = _artwork(mid)
    m = metrics.get(mid) or {}
    return {
        "rank": int(row.get("rank") or 0),
        "mrelg_id": mid,
        "title": str(row.get("title") or ""),
        "artist": str(row.get("artist") or ""),
        "owner_label": AMG,
        "level_3_distributor": row.get("level_3_distributor") or None,
        "first_sale_date": _iso(row.get("first_sale_date")),
        "fw_week_end_date": _iso(row.get("fw_week_end_date")),
        "fy_ae": _num(row.get("fy_ae"), 1),
        "fy_sales": m.get("fy_sales"),
        "fy_streams": m.get("fy_streams"),
        "fy_worldwide_streams": m.get("fy_streams"),
        "peak_ae": _num(row.get("peak_ae"), 1),
        "n_weeks": int(row.get("n_weeks") or 0),
        **art,
    }


def _release_counts(year: int) -> dict[str, Any]:
    empty = {
        "total": 0,
        "by_label": [{"level_3_distributor": lab, "count": 0} for lab in AMG_L3_CHILDREN],
    }
    try:
        import releases_by_q_amg_labels_from_csv as rel_csv

        rows = rel_csv.query_releases_by_q_amg_labels()
    except Exception:
        logger.exception("year_wrapped: releases_by_q_amg_labels failed")
        return empty
    counts = {lab: 0 for lab in AMG_L3_CHILDREN}
    total = 0
    for rec in rows:
        if luminate_year.year_of_street(rec.get("FIRST_SALE_DATE")) != int(year):
            continue
        lab = _canon_l3(rec.get("LEVEL_3_DISTRIBUTOR"))
        if lab not in counts:
            continue
        counts[lab] += 1
        total += 1
    return {
        "total": total,
        "by_label": [{"level_3_distributor": lab, "count": counts[lab]} for lab in AMG_L3_CHILDREN],
        "source": "releases_by_q_amg_labels",
        "filter": "luminate_year_street",
    }


def _share_at(df: pd.DataFrame, owner: str, week: pd.Timestamp, col: str) -> Optional[float]:
    hit = df.loc[
        (df["Owner"].astype(str) == owner) & (df["_wk"] == pd.Timestamp(week))
    ]
    if hit.empty:
        return None
    return _num(hit.iloc[-1].get(col), 2)


def _l3_share_frame(year: int) -> pd.DataFrame:
    """AMG L3 Actual weeks for one YEAR (Current-US pie share, not mix of AMG)."""
    try:
        from model.amg_l3 import get_amg_l3_forecasts

        df = get_amg_l3_forecasts(year=year, use_freeze=False)
    except Exception:
        logger.exception("year_wrapped: amg_l3 panel failed")
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    if "Owner" not in out.columns or "Week Ending Date" not in out.columns:
        return pd.DataFrame()
    if "Data_Type" in out.columns:
        out = out.loc[out["Data_Type"].astype(str) == "Actual"].copy()
    out["_wk"] = pd.to_datetime(out["Week Ending Date"], errors="coerce")
    return out.loc[out["_wk"].notna()].copy()


def _ytd_share(year: int) -> dict[str, Any]:
    """Weekly Current-US share at YEAR-start Thursday vs last Actual Thursday."""
    import marketshare_from_csv

    actuals = marketshare_from_csv.ytd_actuals_for_year(year, use_freeze=False)
    empty = {
        "first_week_end_date": None,
        "first_share_pts": None,
        "last_week_end_date": None,
        "last_share_pts": None,
        "delta_pts": None,
        "labels": [],
        "l3_labels": [],
    }
    if actuals.empty or "Owner" not in actuals.columns:
        return empty
    df = actuals.copy()
    df["_wk"] = pd.to_datetime(df["Week Ending Date"], errors="coerce")
    df = df.loc[df["_wk"].notna()]
    weeks = sorted(df["_wk"].unique().tolist())
    if not weeks:
        return empty
    first_wk = pd.Timestamp(weeks[0])
    last_wk = pd.Timestamp(weeks[-1])
    order = [AMG] + [lab for lab in TARGET_LABELS if lab != AMG]
    labels: list[dict[str, Any]] = []
    for lab in order:
        first_share = _share_at(df, lab, first_wk, "Active_Share")
        last_share = _share_at(df, lab, last_wk, "Active_Share")
        first_ytd = _share_at(df, lab, first_wk, "Unified_YTD_Share")
        last_ytd = _share_at(df, lab, last_wk, "Unified_YTD_Share")
        delta = None
        if first_share is not None and last_share is not None:
            delta = round(last_share - first_share, 2)
        labels.append(
            {
                "owner_label": lab,
                "is_amg": lab == AMG,
                "first_week_end_date": _iso(first_wk),
                "first_share_pts": first_share,
                "first_weekly_share_pts": first_share,
                "first_ytd_share_pts": first_ytd,
                "last_week_end_date": _iso(last_wk),
                "last_share_pts": last_share,
                "last_weekly_share_pts": last_share,
                "last_ytd_share_pts": last_ytd,
                "delta_pts": delta,
            }
        )
    l3_df = _l3_share_frame(year)
    l3_labels: list[dict[str, Any]] = []
    for lab in AMG_L3_CHILDREN:
        first_ytd = _share_at(l3_df, lab, first_wk, "Unified_YTD_Share") if not l3_df.empty else None
        last_ytd = _share_at(l3_df, lab, last_wk, "Unified_YTD_Share") if not l3_df.empty else None
        first_share = _share_at(l3_df, lab, first_wk, "Active_Share") if not l3_df.empty else None
        last_share = _share_at(l3_df, lab, last_wk, "Active_Share") if not l3_df.empty else None
        ytd_delta = None
        if first_ytd is not None and last_ytd is not None:
            ytd_delta = round(last_ytd - first_ytd, 2)
        l3_labels.append(
            {
                "owner_label": lab,
                "level_3_distributor": lab,
                "parent_owner": AMG,
                "first_week_end_date": _iso(first_wk),
                "first_ytd_share_pts": first_ytd,
                "last_ytd_share_pts": last_ytd,
                "delta_pts": ytd_delta,
                "first_share_pts": first_share,
                "last_share_pts": last_share,
                "first_weekly_share_pts": first_share,
                "last_weekly_share_pts": last_share,
            }
        )
    amg = next((r for r in labels if r.get("is_amg")), None)
    if amg is None:
        return {**empty, "labels": labels, "l3_labels": l3_labels}
    return {
        "first_week_end_date": amg["first_week_end_date"],
        "first_share_pts": amg["first_share_pts"],
        "first_weekly_share_pts": amg["first_weekly_share_pts"],
        "first_ytd_share_pts": amg["first_ytd_share_pts"],
        "last_week_end_date": amg["last_week_end_date"],
        "last_share_pts": amg["last_share_pts"],
        "last_weekly_share_pts": amg["last_weekly_share_pts"],
        "last_ytd_share_pts": amg["last_ytd_share_pts"],
        "delta_pts": amg["delta_pts"],
        "unit": "share_pts",
        "labels": labels,
        "l3_labels": l3_labels,
    }


def _read_current_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lstrip("\ufeff").upper() for c in df.columns]
    if "COUNTRY_CODE" in df.columns:
        df = df.loc[df["COUNTRY_CODE"].astype(str).str.upper() == "US"]
    if "RELEASE_AGE" in df.columns:
        ra = df["RELEASE_AGE"].astype(str).str.strip().str.casefold()
        df = df.loc[ra == "current"]
    if df.empty:
        return df
    df["WEEK_ENDING_DATE"] = pd.to_datetime(df["WEEK_ENDING_DATE"], errors="coerce")
    df["ALBUM_EQUIVALENT"] = pd.to_numeric(df["ALBUM_EQUIVALENT"], errors="coerce")
    df["LABEL_NAME"] = df["LABEL_NAME"].astype(str).str.strip()
    if "ALBUM_EQUIVALENT_SHARE" in df.columns:
        df["ALBUM_EQUIVALENT_SHARE"] = pd.to_numeric(
            df["ALBUM_EQUIVALENT_SHARE"], errors="coerce"
        )
    if "YEAR" in df.columns:
        df["YEAR"] = pd.to_numeric(df["YEAR"], errors="coerce")
    else:
        df["YEAR"] = luminate_year.year_series(df["WEEK_ENDING_DATE"])
    return df.loc[df["WEEK_ENDING_DATE"].notna() & df["YEAR"].notna()].copy()


def _owner_order() -> list[str]:
    return [AMG] + [lab for lab in TARGET_LABELS if lab != AMG]


def _load_volume_weeks() -> pd.DataFrame:
    """One Thursday: inverted market AE, AMG, 8 pie owners, L3 children."""
    parent = _read_current_csv(DATA_DIR / "current_data_all.csv")
    if parent.empty:
        return pd.DataFrame()
    amg = parent.loc[parent["LABEL_NAME"] == AMG].copy()
    if amg.empty or "ALBUM_EQUIVALENT_SHARE" not in amg.columns:
        return pd.DataFrame()
    share = change_attribution._share_to_frac(amg["ALBUM_EQUIVALENT_SHARE"])
    amg = amg.loc[share.gt(0) & amg["ALBUM_EQUIVALENT"].notna()].copy()
    if amg.empty:
        return pd.DataFrame()
    amg["market_ae"] = amg["ALBUM_EQUIVALENT"] / share.loc[amg.index]
    amg["amg_ae"] = amg["ALBUM_EQUIVALENT"]
    if "WEEK_NUM" in amg.columns:
        amg["WEEK_NUM"] = pd.to_numeric(amg["WEEK_NUM"], errors="coerce")
    amg = amg.sort_values("WEEK_ENDING_DATE").drop_duplicates(
        "WEEK_ENDING_DATE", keep="last"
    )
    keep = ["WEEK_ENDING_DATE", "YEAR", "market_ae", "amg_ae"]
    if "WEEK_NUM" in amg.columns:
        keep.append("WEEK_NUM")
    weeks = amg[keep].rename(
        columns={
            "WEEK_ENDING_DATE": "week_end_date",
            "YEAR": "year",
            "WEEK_NUM": "week_num",
        }
    )
    weeks["year"] = weeks["year"].astype(int)
    if "week_num" not in weeks.columns:
        weeks["week_num"] = weeks.groupby("year")["week_end_date"].rank(
            method="first", ascending=True
        )
    weeks["week_num"] = pd.to_numeric(weeks["week_num"], errors="coerce")

    owners = parent.loc[parent["LABEL_NAME"].isin(TARGET_LABELS)].copy()
    if not owners.empty:
        wide_owners = (
            owners.pivot_table(
                index="WEEK_ENDING_DATE",
                columns="LABEL_NAME",
                values="ALBUM_EQUIVALENT",
                aggfunc="last",
            )
            .reindex(columns=list(TARGET_LABELS))
            .reset_index()
            .rename(columns={"WEEK_ENDING_DATE": "week_end_date"})
        )
        weeks = weeks.merge(wide_owners, on="week_end_date", how="left")
    for lab in TARGET_LABELS:
        if lab not in weeks.columns:
            weeks[lab] = 0.0
        weeks[lab] = pd.to_numeric(weeks[lab], errors="coerce").fillna(0.0)

    l3 = _read_current_csv(DATA_DIR / "current_data_amg_l3.csv")
    if not l3.empty:
        kids = l3.loc[l3["LABEL_NAME"].isin(AMG_L3_CHILDREN)].copy()
        if not kids.empty:
            wide = (
                kids.pivot_table(
                    index="WEEK_ENDING_DATE",
                    columns="LABEL_NAME",
                    values="ALBUM_EQUIVALENT",
                    aggfunc="last",
                )
                .reindex(columns=list(AMG_L3_CHILDREN))
            )
            wide = wide.reset_index().rename(columns={"WEEK_ENDING_DATE": "week_end_date"})
            weeks = weeks.merge(wide, on="week_end_date", how="left")
    for lab in AMG_L3_CHILDREN:
        if lab not in weeks.columns:
            weeks[lab] = 0.0
        weeks[lab] = pd.to_numeric(weeks[lab], errors="coerce").fillna(0.0)
    return weeks.sort_values("week_end_date").reset_index(drop=True)


def _volume_totals(sub: pd.DataFrame) -> dict[str, float]:
    totals: dict[str, float] = {
        "market": float(pd.to_numeric(sub["market_ae"], errors="coerce").sum()),
        "amg": float(pd.to_numeric(sub["amg_ae"], errors="coerce").sum()),
    }
    for lab in list(TARGET_LABELS) + list(AMG_L3_CHILDREN):
        if lab in sub.columns:
            totals[lab] = float(pd.to_numeric(sub[lab], errors="coerce").sum())
        else:
            totals[lab] = 0.0
    return totals


def _volume_label_rows(
    totals: dict[str, float],
    deltas: Optional[dict[str, Optional[float]]] = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lab in AMG_L3_CHILDREN:
        rec: dict[str, Any] = {
            "owner_label": lab,
            "level_3_distributor": lab,
            "parent_owner": AMG,
            "ae": _num(totals.get(lab), 1),
        }
        if deltas is not None:
            rec["d_ae"] = _num(deltas.get(lab), 1)
        rows.append(rec)
    return rows


def _volume_owner_rows(
    totals: dict[str, float],
    deltas: Optional[dict[str, Optional[float]]] = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lab in _owner_order():
        rec: dict[str, Any] = {
            "owner_label": lab,
            "is_amg": lab == AMG,
            "ae": _num(totals.get(lab), 1),
        }
        if deltas is not None:
            rec["d_ae"] = _num(deltas.get(lab), 1)
        rows.append(rec)
    return rows


def _volume_year_row(
    weeks: pd.DataFrame,
    year: int,
    *,
    thru_week_num: Optional[int] = None,
    complete: bool = False,
) -> dict[str, Any]:
    y = int(year)
    sub = weeks.loc[weeks["year"] == y].copy()
    window = "full_year"
    if thru_week_num is not None and not sub.empty:
        sub = sub.loc[sub["week_num"].le(int(thru_week_num))].copy()
        window = "thru_week"
    empty = {
        "year": y,
        "complete": bool(complete),
        "window": window,
        "thru_week_num": int(thru_week_num) if thru_week_num is not None else None,
        "n_weeks": 0,
        "first_week_end_date": None,
        "last_week_end_date": None,
        "market_ae": None,
        "amg_ae": None,
        "labels": _volume_label_rows({lab: 0.0 for lab in AMG_L3_CHILDREN}),
        "owners": _volume_owner_rows({lab: 0.0 for lab in TARGET_LABELS}),
    }
    if sub.empty:
        return empty
    totals = _volume_totals(sub)
    last_week = sub["week_num"].max()
    return {
        "year": y,
        "complete": bool(complete),
        "window": window,
        "thru_week_num": int(last_week) if pd.notna(last_week) else (
            int(thru_week_num) if thru_week_num is not None else None
        ),
        "n_weeks": int(sub["week_end_date"].nunique()),
        "first_week_end_date": _iso(sub["week_end_date"].min()),
        "last_week_end_date": _iso(sub["week_end_date"].max()),
        "market_ae": _num(totals["market"], 1),
        "amg_ae": _num(totals["amg"], 1),
        "labels": _volume_label_rows(totals),
        "owners": _volume_owner_rows(totals),
    }


def _volume_months(weeks: pd.DataFrame, year: int) -> list[dict[str, Any]]:
    """Calendar-month AE sums of Luminate-YEAR Thursdays. Wrapped year only."""
    sub = weeks.loc[weeks["year"] == int(year)].copy()
    if sub.empty:
        return []
    sub["year_month"] = pd.to_datetime(sub["week_end_date"]).dt.strftime("%Y-%m")
    rows: list[dict[str, Any]] = []
    prev: Optional[dict[str, float]] = None
    for ym, g in sub.groupby("year_month", sort=True):
        totals = _volume_totals(g)
        if prev is None:
            deltas: dict[str, Optional[float]] = {k: None for k in totals}
        else:
            deltas = {k: totals[k] - prev[k] for k in totals}
        rows.append(
            {
                "year_month": str(ym),
                "n_weeks": int(g["week_end_date"].nunique()),
                "first_week_end_date": _iso(g["week_end_date"].min()),
                "last_week_end_date": _iso(g["week_end_date"].max()),
                "market_ae": _num(totals["market"], 1),
                "amg_ae": _num(totals["amg"], 1),
                "d_market_ae": _num(deltas["market"], 1),
                "d_amg_ae": _num(deltas["amg"], 1),
                "labels": _volume_label_rows(totals, deltas),
                "owners": _volume_owner_rows(totals, deltas),
            }
        )
        prev = totals
    return rows


def _empty_volume_year(year: int) -> dict[str, Any]:
    return {
        "year": int(year),
        "complete": False,
        "window": "ytd",
        "thru_week_num": None,
        "n_weeks": 0,
        "first_week_end_date": None,
        "last_week_end_date": None,
        "market_ae": None,
        "amg_ae": None,
        "labels": _volume_label_rows({lab: 0.0 for lab in AMG_L3_CHILDREN}),
        "owners": _volume_owner_rows({lab: 0.0 for lab in TARGET_LABELS}),
    }


def _volume_from_weeks(year: int, weeks: pd.DataFrame) -> dict[str, Any]:
    """
    Current-US AE volume: yearly for every Luminate YEAR on disk, monthly
    only for the wrapped year. Live prior years are cut at the same
    Luminate WEEK_NUM. After YEAR flip, prior years are full-year totals.
    """
    y = int(year)
    empty_year = _empty_volume_year(y)
    if weeks is None or weeks.empty:
        return {
            "unit": "album_equivalent",
            "source": "current_data_all + current_data_amg_l3",
            "thru_week_num": None,
            "year": empty_year,
            "prior_years": [],
            "months": [],
        }
    try:
        latest = luminate_year.latest_year()
        complete = y < int(latest)
    except Exception:
        complete = False
    live = weeks.loc[weeks["year"] == y]
    thru = None
    if not live.empty and live["week_num"].notna().any():
        thru = int(live["week_num"].max())
    prior_thru = None if complete else thru
    years = sorted(int(v) for v in weeks["year"].dropna().unique())
    prior = [
        _volume_year_row(
            weeks, py, thru_week_num=prior_thru, complete=True
        )
        for py in years
        if py < y
    ]
    this = _volume_year_row(
        weeks,
        y,
        thru_week_num=thru if not complete else None,
        complete=complete,
    )
    if not complete:
        this["window"] = "ytd"
        this["complete"] = False
    return {
        "unit": "album_equivalent",
        "source": "current_data_all + current_data_amg_l3",
        "thru_week_num": thru,
        "note": (
            "Market AE inverted from AMG Current-US share. owners = 8 pie labels. "
            "labels = AMG L3 children (not extra pie owners). Months are calendar "
            "months of YEAR Thursdays. Prior years use the same Luminate WEEK_NUM "
            "as the live year until YEAR flip, then full-year totals."
        ),
        "year": this,
        "prior_years": prior,
        "months": _volume_months(weeks, y),
    }


def _volume(year: int) -> dict[str, Any]:
    return _volume_from_weeks(year, _load_volume_weeks())


def _chrono_years(vol: dict[str, Any]) -> list[dict[str, Any]]:
    return list(vol.get("prior_years") or []) + [vol.get("year") or {}]


def _moved(delta: Optional[float]) -> str:
    if delta is None or not np.isfinite(float(delta)):
        return "unknown"
    if float(delta) > 0:
        return "up"
    if float(delta) < 0:
        return "down"
    return "flat"


def _vs_market(delta: Optional[float], d_market: Optional[float]) -> str:
    if delta is None or d_market is None:
        return "unknown"
    if not np.isfinite(float(delta)) or not np.isfinite(float(d_market)):
        return "unknown"
    if float(delta) == 0 or float(d_market) == 0:
        return "flat"
    return "same" if (float(delta) > 0) == (float(d_market) > 0) else "opposite"


def _index100(value: Optional[float], base: Optional[float]) -> Optional[float]:
    if value is None or base is None or not np.isfinite(base) or base == 0:
        return None
    return _num(100.0 * float(value) / float(base), 2)


def _ae_lookup(row: dict[str, Any], owner: str) -> Optional[float]:
    if owner == AMG:
        return _num(row.get("amg_ae"), 1)
    for rec in row.get("owners") or []:
        if rec.get("owner_label") == owner:
            return rec.get("ae")
    return None


def _slide_market_by_year(vol: dict[str, Any]) -> dict[str, Any]:
    years = []
    prev_mkt: Optional[float] = None
    for rec in _chrono_years(vol):
        market = rec.get("market_ae")
        d_market = None if prev_mkt is None or market is None else _num(market - prev_mkt, 1)
        years.append(
            {
                "year": rec.get("year"),
                "window": rec.get("window"),
                "thru_week_num": rec.get("thru_week_num"),
                "n_weeks": rec.get("n_weeks"),
                "last_week_end_date": rec.get("last_week_end_date"),
                "market_ae": market,
                "d_market_ae": d_market,
                "moved": _moved(d_market),
            }
        )
        prev_mkt = market
    return {
        "unit": "album_equivalent",
        "thru_week_num": vol.get("thru_week_num"),
        "years": years,
    }


def _slide_amg_by_year(vol: dict[str, Any]) -> dict[str, Any]:
    years = []
    prev_amg: Optional[float] = None
    prev_l3: dict[str, Optional[float]] = {lab: None for lab in AMG_L3_CHILDREN}
    for rec in _chrono_years(vol):
        amg = rec.get("amg_ae")
        d_amg = None if prev_amg is None or amg is None else _num(amg - prev_amg, 1)
        labels = []
        for lab_row in rec.get("labels") or []:
            lab = lab_row.get("owner_label")
            ae = lab_row.get("ae")
            prev = prev_l3.get(lab)
            d_ae = None if prev is None or ae is None else _num(ae - prev, 1)
            labels.append(
                {
                    "owner_label": lab,
                    "level_3_distributor": lab,
                    "parent_owner": AMG,
                    "ae": ae,
                    "d_ae": d_ae,
                    "moved": _moved(d_ae),
                }
            )
            prev_l3[lab] = ae
        years.append(
            {
                "year": rec.get("year"),
                "window": rec.get("window"),
                "thru_week_num": rec.get("thru_week_num"),
                "n_weeks": rec.get("n_weeks"),
                "last_week_end_date": rec.get("last_week_end_date"),
                "amg_ae": amg,
                "d_amg_ae": d_amg,
                "moved": _moved(d_amg),
                "labels": labels,
            }
        )
        prev_amg = amg
    return {
        "unit": "album_equivalent",
        "thru_week_num": vol.get("thru_week_num"),
        "years": years,
    }


def _yoy_pct(cur: float, prior: float) -> Optional[float]:
    if prior is None or not np.isfinite(prior) or prior == 0:
        return None
    if cur is None or not np.isfinite(cur):
        return None
    return _num(100.0 * (float(cur) / float(prior) - 1.0), 2)


def _yoy_week_series(
    weeks: pd.DataFrame, year: int, vs_year: Optional[int]
) -> list[dict[str, Any]]:
    """YTD AE through each WEEK_NUM vs the prior Luminate year at the same week."""
    if weeks is None or weeks.empty or vs_year is None:
        return []
    w = weeks.sort_values(["year", "week_num"]).copy()
    cur = w.loc[w["year"] == int(year)].copy()
    prior = w.loc[w["year"] == int(vs_year)].copy()
    if cur.empty or prior.empty:
        return []
    cur["week_num"] = pd.to_numeric(cur["week_num"], errors="coerce")
    prior["week_num"] = pd.to_numeric(prior["week_num"], errors="coerce")
    cur = cur.loc[cur["week_num"].notna()].copy()
    prior = prior.loc[prior["week_num"].notna()].copy()
    cur["week_num"] = cur["week_num"].astype(int)
    prior["week_num"] = prior["week_num"].astype(int)
    cur["ytd_market"] = pd.to_numeric(cur["market_ae"], errors="coerce").cumsum()
    cur["ytd_amg"] = pd.to_numeric(cur["amg_ae"], errors="coerce").cumsum()
    prior["ytd_market"] = pd.to_numeric(prior["market_ae"], errors="coerce").cumsum()
    prior["ytd_amg"] = pd.to_numeric(prior["amg_ae"], errors="coerce").cumsum()
    prior_by_wk = prior.drop_duplicates("week_num", keep="last").set_index("week_num")
    rows: list[dict[str, Any]] = []
    for rec in cur.to_dict(orient="records"):
        wk = int(rec["week_num"])
        if wk not in prior_by_wk.index:
            continue
        prev = prior_by_wk.loc[wk]
        rows.append(
            {
                "week_num": int(wk),
                "week_end_date": _iso(rec.get("week_end_date")),
                "market_yoy_pct": _yoy_pct(rec.get("ytd_market"), prev.get("ytd_market")),
                "amg_yoy_pct": _yoy_pct(rec.get("ytd_amg"), prev.get("ytd_amg")),
                "ytd_market_ae": _num(rec.get("ytd_market"), 1),
                "ytd_amg_ae": _num(rec.get("ytd_amg"), 1),
                "prior_ytd_market_ae": _num(prev.get("ytd_market"), 1),
                "prior_ytd_amg_ae": _num(prev.get("ytd_amg"), 1),
            }
        )
    return rows


def _slide_market_amg_move(
    vol: dict[str, Any], weeks: pd.DataFrame, year: int
) -> dict[str, Any]:
    this = vol.get("year") or {}
    prior_rows = vol.get("prior_years") or []
    prior = prior_rows[-1] if prior_rows else None
    d_market = None
    d_amg = None
    if prior is not None and this.get("market_ae") is not None and prior.get("market_ae") is not None:
        d_market = _num(this["market_ae"] - prior["market_ae"], 1)
    if prior is not None and this.get("amg_ae") is not None and prior.get("amg_ae") is not None:
        d_amg = _num(this["amg_ae"] - prior["amg_ae"], 1)
    months_out: list[dict[str, Any]] = []
    months = vol.get("months") or []
    base_m = months[0]["market_ae"] if months else None
    base_a = months[0]["amg_ae"] if months else None
    for rec in months:
        mkt = rec.get("market_ae")
        amg = rec.get("amg_ae")
        d_m = rec.get("d_market_ae")
        d_a = rec.get("d_amg_ae")
        share = None
        if mkt is not None and mkt:
            share = _num(100.0 * float(amg or 0.0) / float(mkt), 2)
        months_out.append(
            {
                "year_month": rec.get("year_month"),
                "n_weeks": rec.get("n_weeks"),
                "market_ae": mkt,
                "amg_ae": amg,
                "d_market_ae": d_m,
                "d_amg_ae": d_a,
                "index_market": _index100(mkt, base_m),
                "index_amg": _index100(amg, base_a),
                "amg_share_pts": share,
                "direction": _vs_market(d_a, d_m),
            }
        )
    week_rows: list[dict[str, Any]] = []
    if weeks is not None and not weeks.empty:
        w = weeks.sort_values("week_end_date").copy()
        w["d_market_ae"] = pd.to_numeric(w["market_ae"], errors="coerce").diff()
        w["d_amg_ae"] = pd.to_numeric(w["amg_ae"], errors="coerce").diff()
        yw = w.loc[w["year"] == int(year)].copy()
        if not yw.empty:
            w_base_m = _num(yw.iloc[0]["market_ae"], 1)
            w_base_a = _num(yw.iloc[0]["amg_ae"], 1)
            for rec in yw.to_dict(orient="records"):
                mkt = _num(rec.get("market_ae"), 1)
                amg = _num(rec.get("amg_ae"), 1)
                d_m = _num(rec.get("d_market_ae"), 1)
                d_a = _num(rec.get("d_amg_ae"), 1)
                week_rows.append(
                    {
                        "week_end_date": _iso(rec.get("week_end_date")),
                        "week_num": int(rec["week_num"]) if pd.notna(rec.get("week_num")) else None,
                        "market_ae": mkt,
                        "amg_ae": amg,
                        "d_market_ae": d_m,
                        "d_amg_ae": d_a,
                        "index_market": _index100(mkt, w_base_m),
                        "index_amg": _index100(amg, w_base_a),
                        "direction": _vs_market(d_a, d_m),
                    }
                )
    n_same = sum(1 for r in week_rows if r.get("direction") == "same")
    n_opp = sum(1 for r in week_rows if r.get("direction") == "opposite")
    n_flat = sum(1 for r in week_rows if r.get("direction") == "flat")
    denom = n_same + n_opp
    yoy_weeks = _yoy_week_series(weeks, year, (prior or {}).get("year"))
    yoy_m = yoy_weeks[-1]["market_yoy_pct"] if yoy_weeks else None
    yoy_a = yoy_weeks[-1]["amg_yoy_pct"] if yoy_weeks else None
    return {
        "unit": "album_equivalent",
        "chart": "yoy_pct",
        "thru_week_num": vol.get("thru_week_num"),
        "vs_year": (prior or {}).get("year"),
        "year": {
            "year": this.get("year"),
            "market_ae": this.get("market_ae"),
            "amg_ae": this.get("amg_ae"),
            "d_market_ae": d_market,
            "d_amg_ae": d_amg,
            "market_yoy_pct": yoy_m,
            "amg_yoy_pct": yoy_a,
            "market_moved": _moved(d_market),
            "amg_moved": _moved(d_amg),
            "direction": _vs_market(d_amg, d_market),
        },
        "prior": (
            {
                "year": prior.get("year"),
                "window": prior.get("window"),
                "thru_week_num": prior.get("thru_week_num"),
                "market_ae": prior.get("market_ae"),
                "amg_ae": prior.get("amg_ae"),
            }
            if prior
            else None
        ),
        "weeks_with_market": {
            "n_weeks": len(week_rows),
            "n_same": n_same,
            "n_opposite": n_opp,
            "n_flat": n_flat,
            "agreement_rate": _num(n_same / denom, 3) if denom else None,
        },
        "yoy_weeks": yoy_weeks,
        "months": months_out,
        "weeks": week_rows,
    }


def _slide_labels_vs_market(
    vol: dict[str, Any], weeks: pd.DataFrame, year: int
) -> dict[str, Any]:
    this = vol.get("year") or {}
    prior_rows = vol.get("prior_years") or []
    prior = prior_rows[-1] if prior_rows else None
    d_market = None
    if prior is not None and this.get("market_ae") is not None and prior.get("market_ae") is not None:
        d_market = _num(this["market_ae"] - prior["market_ae"], 1)
    week_counts: dict[str, dict[str, int]] = {
        lab: {"n_same": 0, "n_opposite": 0, "n_flat": 0, "n_weeks": 0}
        for lab in _owner_order()
    }
    if weeks is not None and not weeks.empty:
        w = weeks.sort_values("week_end_date").copy()
        w["d_market_ae"] = pd.to_numeric(w["market_ae"], errors="coerce").diff()
        for lab in TARGET_LABELS:
            if lab in w.columns:
                w[f"_d_{lab}"] = pd.to_numeric(w[lab], errors="coerce").diff()
        yw = w.loc[w["year"] == int(year)]
        for rec in yw.to_dict(orient="records"):
            d_m = rec.get("d_market_ae")
            for lab in _owner_order():
                d_s = rec.get(f"_d_{lab}")
                direction = _vs_market(
                    None if pd.isna(d_s) else float(d_s),
                    None if pd.isna(d_m) else float(d_m),
                )
                bucket = week_counts[lab]
                bucket["n_weeks"] += 1
                if direction == "same":
                    bucket["n_same"] += 1
                elif direction == "opposite":
                    bucket["n_opposite"] += 1
                else:
                    bucket["n_flat"] += 1
    labels_out: list[dict[str, Any]] = []
    for lab in _owner_order():
        ae = _ae_lookup(this, lab)
        prior_ae = _ae_lookup(prior, lab) if prior else None
        d_ae = None if ae is None or prior_ae is None else _num(ae - prior_ae, 1)
        counts = week_counts[lab]
        denom = counts["n_same"] + counts["n_opposite"]
        labels_out.append(
            {
                "owner_label": lab,
                "is_amg": lab == AMG,
                "ae": ae,
                "prior_ae": prior_ae,
                "d_ae": d_ae,
                "moved": _moved(d_ae),
                "year_direction": _vs_market(d_ae, d_market),
                "n_weeks": counts["n_weeks"],
                "n_weeks_same": counts["n_same"],
                "n_weeks_opposite": counts["n_opposite"],
                "n_weeks_flat": counts["n_flat"],
                "agreement_rate": _num(counts["n_same"] / denom, 3) if denom else None,
            }
        )
    n_same = sum(1 for r in labels_out if r.get("year_direction") == "same")
    n_opp = sum(1 for r in labels_out if r.get("year_direction") == "opposite")
    n_flat = sum(1 for r in labels_out if r.get("year_direction") == "flat")
    amg_row = next((r for r in labels_out if r.get("is_amg")), None)
    return {
        "unit": "album_equivalent",
        "thru_week_num": vol.get("thru_week_num"),
        "vs_year": (prior or {}).get("year"),
        "market": {
            "ae": this.get("market_ae"),
            "prior_ae": (prior or {}).get("market_ae"),
            "d_ae": d_market,
            "moved": _moved(d_market),
        },
        "amg": amg_row,
        "n_labels": len(labels_out),
        "n_same": n_same,
        "n_opposite": n_opp,
        "n_flat": n_flat,
        "labels": labels_out,
    }


def _volume_and_slides(year: int) -> tuple[dict[str, Any], dict[str, Any]]:
    weeks = _load_volume_weeks()
    vol = _volume_from_weeks(year, weeks)
    return vol, {
        "market_by_year": _slide_market_by_year(vol),
        "amg_by_year": _slide_amg_by_year(vol),
        "market_amg_move": _slide_market_amg_move(vol, weeks, year),
        "labels_vs_market": _slide_labels_vs_market(vol, weeks, year),
    }


def _year_week_market(year: int) -> pd.DataFrame:
    weeks = change_attribution.load_week_market()
    if weeks.empty:
        return weeks
    w = weeks.copy()
    w["week_end_date"] = w["week_end_date"].astype(str)
    w["_wk"] = pd.to_datetime(w["week_end_date"], errors="coerce")
    years = luminate_year.year_series(w["_wk"])
    return w.loc[years == int(year)].copy()


def _weeks_share_up(year_weeks: pd.DataFrame) -> dict[str, Any]:
    empty = {
        "n_weeks": 0,
        "n_weeks_up": 0,
        "n_weeks_down": 0,
        "n_weeks_flat": 0,
        "n_up_market_contracted": 0,
        "n_up_market_expanded": 0,
        "n_up_amg_up": 0,
        "n_up_amg_down": 0,
        "up_by_driver": [],
    }
    if year_weeks.empty:
        return empty
    w = year_weeks.copy()
    bps = pd.to_numeric(w["d_share_bps"], errors="coerce")
    d_mkt = pd.to_numeric(w.get("d_market_ae"), errors="coerce")
    d_amg = pd.to_numeric(w.get("d_amg_ae"), errors="coerce")
    n = int(bps.notna().sum())
    n_up = int((bps > 0).sum())
    n_down = int((bps < 0).sum())
    n_flat = int((bps == 0).sum())
    up = w.loc[bps > 0]
    up_mkt = d_mkt.loc[bps > 0]
    up_amg = d_amg.loc[bps > 0]
    driver_counts: list[dict[str, Any]] = []
    if "driver" in up.columns and not up.empty:
        vc = up["driver"].astype(str).value_counts()
        for token, count in vc.items():
            ui = change_attribution.DRIVER_UI.get(token) or {}
            driver_counts.append(
                {
                    "driver": token,
                    "n_weeks": int(count),
                    "headline": str(
                        ui.get("headline")
                        or change_attribution.headline_for(token, AMG)
                    )
                    .replace("\u2014", "--")
                    .replace("\u2013", "--"),
                }
            )
    return {
        "n_weeks": n,
        "n_weeks_up": n_up,
        "n_weeks_down": n_down,
        "n_weeks_flat": n_flat,
        "n_up_market_contracted": int((up_mkt < 0).sum()),
        "n_up_market_expanded": int((up_mkt > 0).sum()),
        "n_up_amg_up": int((up_amg > 0).sum()),
        "n_up_amg_down": int((up_amg < 0).sum()),
        "up_by_driver": driver_counts,
    }


def _cause_record(rec: dict[str, Any]) -> dict[str, Any]:
    mid = str(rec.get("mrelg_id") or "")
    return {
        "mrelg_id": mid,
        "title": str(rec.get("title") or ""),
        "artist": str(rec.get("artist") or ""),
        "owner_label": str(rec.get("owner_label") or "") or None,
        "level_3_distributor": _canon_l3(rec.get("level_3_distributor")),
        "d_market_bps": _num(rec.get("d_market_bps"), 1),
        "ae": _num(rec.get("ae"), 1),
        "gate": rec.get("gate"),
        **_artwork(mid),
    }


def _is_amg_title(rec: dict[str, Any]) -> bool:
    if rec.get("is_amg") is True:
        return True
    owner = str(rec.get("owner_label") or "").strip()
    return owner == AMG


def _also_drops(pack: dict[str, Any]) -> list[dict[str, Any]]:
    """Biggest non-AMG volume drops: title if it clears τΔ, else the label."""
    titles = [
        t
        for t in (pack.get("mrelgs") or [])
        if not _is_amg_title(t)
    ]
    title_drops: list[tuple[float, dict[str, Any]]] = []
    for t in titles:
        bps = _num(t.get("d_market_bps"))
        if bps is None or bps > -float(MOVEMENT_BPS):
            continue
        title_drops.append((bps, t))
    title_drops.sort(key=lambda x: x[0])

    used_owners: set[str] = set()
    out: list[dict[str, Any]] = []
    for bps, t in title_drops:
        if len(out) >= ALSO_DROPS_N:
            break
        owner = str(t.get("owner_label") or "").strip()
        rec = _cause_record(t)
        rec["grain"] = "release"
        rec["is_amg"] = False
        out.append(rec)
        if owner:
            used_owners.add(owner)

    if len(out) >= ALSO_DROPS_N:
        return out

    owners = pack.get("owners") or pack.get("labels") or []
    label_drops: list[tuple[float, dict[str, Any]]] = []
    for rec in owners:
        owner = str(rec.get("owner_label") or "").strip()
        if not owner or owner == AMG or owner in used_owners:
            continue
        bps = _num(rec.get("d_share_bps"))
        if bps is None:
            bps = _num(rec.get("d_market_bps"))
        if bps is None or bps > -float(MOVEMENT_BPS):
            continue
        label_drops.append((bps, rec))
    label_drops.sort(key=lambda x: x[0])
    for bps, rec in label_drops:
        if len(out) >= ALSO_DROPS_N:
            break
        owner = str(rec.get("owner_label") or "").strip()
        out.append(
            {
                "grain": "label",
                "mrelg_id": None,
                "title": None,
                "artist": None,
                "owner_label": owner,
                "level_3_distributor": None,
                "d_market_bps": _num(bps, 1),
                "d_share_bps": _num(rec.get("d_share_bps"), 1),
                "ae": _num(rec.get("ae"), 1),
                "gate": None,
                "is_amg": False,
                "artwork_url": None,
                "has_artwork": False,
            }
        )
        used_owners.add(owner)
    return out


def _movement_weeks(year_weeks: pd.DataFrame) -> dict[str, Any]:
    empty = {
        "threshold_bps": MOVEMENT_BPS,
        "count": 0,
        "weeks": [],
    }
    if year_weeks.empty:
        return empty
    w = year_weeks.copy()
    w["d_share_bps"] = pd.to_numeric(w["d_share_bps"], errors="coerce")
    w = w.loc[w["d_share_bps"].abs() >= float(MOVEMENT_BPS)]
    if w.empty:
        return empty
    w = w.assign(_abs=w["d_share_bps"].abs()).sort_values(
        ["_abs", "week_end_date"], ascending=[False, True], kind="mergesort"
    )
    picked = w.head(MOVEMENT_WEEKS_N)
    rows: list[dict[str, Any]] = []
    for rec in picked.to_dict(orient="records"):
        wk = str(rec.get("week_end_date") or "")
        pack: dict[str, Any] = {}
        try:
            pack = change_attribution.query_week_pack(wk)
        except Exception:
            logger.exception("year_wrapped: attribution pack failed week=%s", wk)
        ui = pack.get("ui") or {}
        week = pack.get("week") or {}
        week_bps = _num(rec.get("d_share_bps"))
        week_up = week_bps is not None and week_bps > 0
        causes: list[dict[str, Any]] = []
        for title in pack.get("mrelgs") or []:
            if not _is_amg_title(title):
                continue
            bps = _num(title.get("d_market_bps"))
            if bps is None or abs(bps) < float(MOVEMENT_BPS):
                continue
            if (bps > 0) != week_up:
                continue
            causes.append(_cause_record(title))
            if len(causes) >= CAUSES_PER_WEEK:
                break
        also_drops = _also_drops(pack) if week_up else []
        share = _num(week.get("amg_share") or rec.get("amg_share"), 6)
        share_pts = round(share * 100.0, 2) if share is not None else None
        headline = str(ui.get("headline") or "").replace("\u2014", "--").replace("\u2013", "--")
        rows.append(
            {
                "week_end_date": wk,
                "amg_share": share,
                "amg_share_pts": share_pts,
                "d_share_bps": _num(rec.get("d_share_bps"), 1),
                "d_amg_ae": _num(week.get("d_amg_ae") or rec.get("d_amg_ae"), 1),
                "d_market_ae": _num(week.get("d_market_ae") or rec.get("d_market_ae"), 1),
                "driver": ui.get("driver") or rec.get("driver"),
                "headline": headline or None,
                "causes": causes,
                "also_drops": also_drops,
            }
        )
    return {
        "threshold_bps": MOVEMENT_BPS,
        "count": len(rows),
        "weeks": rows,
    }


def build_year_wrapped(year: int, *, finalized: bool) -> dict[str, Any]:
    y = int(year)
    amg = _amg_year_floor(y)
    last_actual = pd.to_datetime(amg["WEEK_END_DATE"]).max().strftime("%Y-%m-%d")
    ranked = _rank_amg_titles(amg)
    need_ids = ranked["mrelg_id"].astype(str).head(max(TOP_AMG_N, 25)).tolist()
    for lab in AMG_L3_CHILDREN:
        extra = ranked.loc[ranked["level_3_distributor"] == lab, "mrelg_id"].astype(str).head(TOP_L3_N)
        need_ids.extend(extra.tolist())
    need_ids = list(dict.fromkeys(need_ids))
    streets = {
        str(r.mrelg_id): str(r.first_sale_date or "")
        for r in ranked.itertuples(index=False)
        if str(r.mrelg_id) in set(need_ids)
    }
    metrics = _metrics_by_mrelg(y, need_ids, streets=streets)
    top_rows = [_release_record(r, metrics) for _, r in ranked.head(TOP_AMG_N).iterrows()]
    l3: dict[str, list[dict[str, Any]]] = {}
    for lab in AMG_L3_CHILDREN:
        sub = ranked.loc[ranked["level_3_distributor"] == lab].head(TOP_L3_N)
        l3[lab] = [_release_record(r, metrics) for _, r in sub.iterrows()]
        for i, rec in enumerate(l3[lab], start=1):
            rec["rank"] = i
    year_weeks = _year_week_market(y)
    volume, volume_slides = _volume_and_slides(y)
    payload = {
        "year": y,
        "finalized": bool(finalized),
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_actual_week": last_actual,
        "open_cta": f"Open {y} Wrapped",
        "slides": list(SLIDE_ORDER),
        "top_release": top_rows[0] if top_rows else None,
        "top_releases": top_rows,
        "release_counts": _release_counts(y),
        "l3_top_releases": l3,
        "ytd_share": _ytd_share(y),
        "volume": volume,
        **volume_slides,
        "weeks_share_up": _weeks_share_up(year_weeks),
        "movement_weeks": _movement_weeks(year_weeks),
        "rank_metric": "fy_ae",
        "rank_metric_note": "AMG titles ranked by Current-US AE in this Luminate YEAR",
        "movement_threshold_bps": MOVEMENT_BPS,
    }
    payload = _json_safe(payload)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = wrapped_path(y)
    path.write_text(json.dumps(payload, allow_nan=False, default=str), encoding="utf-8")
    _mark_index(y, finalized=finalized, last_actual=last_actual)
    summary = {
        "year": y,
        "finalized": bool(finalized),
        "last_actual_week": last_actual,
        "path": path.name,
        "top_mrelg_id": (payload.get("top_release") or {}).get("mrelg_id"),
        "n_movement_weeks": (payload.get("movement_weeks") or {}).get("count"),
    }
    logger.info("year_wrapped: %s", summary)
    return summary


def refresh_year_wrapped() -> dict[str, Any]:
    """
    Weekly cron: rebuild live YEAR as YTD. On YEAR flip, freeze each prior
    year's wrapped JSON once. Does not write boot.json.
    """
    try:
        latest = luminate_year.latest_year()
    except FileNotFoundError as e:
        logger.warning("year_wrapped: %s", e)
        return {"ok": False, "error": str(e)}

    prior = luminate_year.completed_years(latest)
    # Only freeze a prior YEAR that already has a live wrapped JSON (the year
    # that was latest last week). Do not invent Wrapped for 2024/2025.
    pending = [
        y
        for y in prior
        if not _artifacts_complete(y) and wrapped_path(y).is_file()
    ]
    summary: dict[str, Any] = {
        "ok": True,
        "latest_year": latest,
        "year_flip": bool(pending),
        "built": [],
        "frozen": [],
        "skipped": [],
    }
    try:
        summary["built"].append(build_year_wrapped(latest, finalized=False))
    except Exception as e:
        logger.exception("year_wrapped: latest YEAR=%s failed", latest)
        summary["ok"] = False
        summary["error"] = str(e)
        summary["skipped"].append({"year": latest, "reason": "build_failed"})

    if pending:
        logger.info(
            "year_wrapped: YEAR flip latest=%s; freeze wrapped for %s (no boot.json)",
            latest,
            pending,
        )
    for y in prior:
        if _artifacts_complete(y):
            summary["skipped"].append({"year": y, "reason": "finalized"})
            continue
        if y not in pending:
            summary["skipped"].append({"year": y, "reason": "no_live_wrapped"})
            continue
        try:
            built = build_year_wrapped(y, finalized=True)
            summary["frozen"].append(built)
            summary["built"].append(built)
        except Exception:
            logger.exception("year_wrapped: freeze YEAR=%s failed", y)
            summary["skipped"].append({"year": y, "reason": "freeze_failed"})
    return summary


def serve(year: Optional[int] = None) -> dict[str, Any]:
    y = luminate_year.resolve_year(year)
    path = wrapped_path(y)
    if not path.is_file():
        raise FileNotFoundError(
            f"year_wrapped_{y}.json not found; run refresh_year_wrapped"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["finalized"] = bool(is_finalized(y)) if y < luminate_year.latest_year() else False
    payload["slides"] = list(SLIDE_ORDER)
    return payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(refresh_year_wrapped())
