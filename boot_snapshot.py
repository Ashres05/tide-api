"""
Build and export boot.json — one static startup payload for the frontend.

=============================================================================
UI CONTRACT (cold start vs live mutations)
=============================================================================

Cold start (almost instantaneous — one fetch):
  GET /v1/boot.json   OR   s3://parquetgarage/boot.json
  Use:
    streaming.releases[]     — roster board + weekly_streams (SQLite actuals only)
                              + ppr_value / ppr_calculation_date on each title
    ppr.artists              — current PPR by LUMINATE_ARTIST_ID (nightly)
    ppr.by_release           — collab rows (MRELG_ID + each Main Artist)
    marketshare.actuals      — same shape as GET /v1/marketshare/actuals
    marketshare.weekly       — same shape as GET /v1/marketshare/weekly (full year)
    marketshare.chart_year / available_years
    GET /v1/boot.json?year=2026 — archive tab (frozen 2026 actuals + 2026-street releases
                              + marketshare.year_releases + marketshare.wrapped)
    marketshare.year_releases — top Current-pie titles (GET /v1/marketshare/year_releases)
    marketshare.wrapped       — AMG YEAR Wrapped (GET /v1/marketshare/wrapped)
    releases.items[]         — expected/backfill drops + weekly Actual + Forecast
                              (same shape as GET /v1/releases/{id}/weekly)

Live interactions (unchanged endpoints — do NOT wait on boot rebuild):
  POST   /v1/releases              — insert a drop
  PUT    /v1/releases/{id}         — edit a drop
  DELETE /v1/releases/{id}         — remove a drop
  GET    /v1/releases/{id}         — full editor payload
  GET    /v1/releases/{id}/weekly  — live Actual + Forecast (optional; boot already has it)
  GET    /v1/marketshare/weekly    — re-simulate after insert/edit (cache cleared server-side)
  GET    /v1/revenue/streaming_roster  — live roster if needed (debug; prefer boot)

After insert/edit/delete the FE should:
  1. Patch local state from the mutation response (boot-shaped release item,
     including baked Actual+Forecast weekly when available).
  2. Refetch GET /v1/marketshare/weekly (and actuals if shown) — live, not boot.
  3. Treat boot.json as stale until the next weekly/daily export — do not block UX on it.

Boot snapshot sources:
  streaming.weekly_streams  ← MARKETSHARE_WEEKLY_GLOBAL_STREAMS (actuals only)
  releases.weekly           ← get_release_forecasts (Actual + Forecast album units)
    marketshare.*             ← get_marketshare_actuals / get_marketshare_forecasts
    marketshare.amg_l3        ← get_amg_l3_forecasts (sidecar; not TARGET_LABELS)
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from sqlite_handler import sqlite_connect

logger = logging.getLogger(__name__)

BOOT_VERSION = 2
BOOT_JSON_NAME = "boot.json"
BOOT_LOCAL_REL = Path("model") / "data" / BOOT_JSON_NAME

# Embedded so FE/devtools can discover the split without separate docs.
UI_CONTRACT: Dict[str, Any] = {
    "cold_start": {
        "endpoint": "GET /v1/boot.json",
        "s3": "s3://parquetgarage/boot.json",
        "use": [
            "streaming.releases (+ weekly_streams actuals, ppr_value)",
            "ppr.artists / ppr.by_release (current artist PPR)",
            "marketshare.actuals",
            "marketshare.weekly",
            "marketshare.amg_l3 (AMG L3 sidecar; GET /v1/marketshare/weekly_amg_l3)",
            "marketshare.year_releases (top Current-pie titles; GET /v1/marketshare/year_releases)",
            "marketshare.wrapped (AMG YEAR Wrapped; GET /v1/marketshare/wrapped)",
            "releases.items (+ weekly Actual + Forecast album units; AMG-only level_3_distributor)",
        ],
    },
    "live_mutations": {
        "create": "POST /v1/releases",
        "update": "PUT /v1/releases/{id}",
        "delete": "DELETE /v1/releases/{id}",
        "get": "GET /v1/releases/{id}",
        "note": (
            "Mutations clear the server marketshare cache. After create/update/delete, "
            "patch local releases from the response and refetch GET /v1/marketshare/weekly."
        ),
    },
    "release_weekly": {
        "boot": "releases.items[].weekly (Actual + Forecast, same shape as live)",
        "live": "GET /v1/releases/{id}/weekly",
        "note": (
            "Expected-release album-unit curves are baked at export time. "
            "Live weekly remains available after mutations or if boot is stale."
        ),
    },
    "ppr": {
        "boot": "ppr.artists[luminate_artist_id] and streaming.releases[].ppr_value",
        "live": "GET /v1/revenue/artist_ppr/{luminate_artist_id}",
        "note": (
            "Nightly job rewrites SQLite then patches boot.ppr without rebuilding "
            "forecast curves. Search/artist-page should call the live endpoint "
            "for ids not in boot (cache then Snowflake)."
        ),
    },
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parent


def boot_json_local_path() -> Path:
    return _repo_root() / BOOT_LOCAL_REL


def _database_name() -> str:
    from sqlite_handler import DATABASE_NAME

    return DATABASE_NAME


def _records_from_df(df: pd.DataFrame) -> list:
    """Match model_handler.df_to_json rounding, return Python list of dicts."""
    import model_handler

    raw = model_handler.df_to_json(df)
    return json.loads(raw)


def _num_int(v: Any) -> int:
    try:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return 0
        return int(round(float(v)))
    except (TypeError, ValueError):
        return 0


def _num_float(v: Any, default: float = 0.0) -> float:
    try:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return float(default)
        return float(v)
    except (TypeError, ValueError):
        return float(default)


def _row_get(row: sqlite3.Row, key: str, default: Any = None) -> Any:
    try:
        if key in row.keys():
            return row[key]
    except Exception:
        pass
    return default


def _ppr_lookup_maps() -> tuple[Dict[str, dict], Dict[str, List[dict]]]:
    try:
        from artist_ppr import artist_ppr_map, ppr_by_release_rows

        by_artist = artist_ppr_map()
        by_mrelg: Dict[str, List[dict]] = {}
        for row in ppr_by_release_rows():
            mid = str(row.get("mrelg_id") or "").strip()
            if mid:
                by_mrelg.setdefault(mid, []).append(row)
        return by_artist, by_mrelg
    except Exception:
        logger.warning("boot ppr lookup failed", exc_info=True)
        return {}, {}


def _stamp_release_ppr(
    rel: dict,
    *,
    by_artist: Dict[str, dict],
    by_mrelg: Dict[str, List[dict]],
) -> None:
    aid = str(rel.get("LUMINATE_ARTIST_ID") or "").strip()
    rec = by_artist.get(aid.upper()) if aid else None
    if rec:
        rel["ppr_value"] = rec.get("ppr_value")
        rel["ppr_calculation_date"] = rec.get("calculation_date")
    else:
        rel.pop("ppr_value", None)
        rel.pop("ppr_calculation_date", None)
    mid = str(rel.get("MRELG_ID") or "").strip()
    extras = by_mrelg.get(mid) if mid else None
    if extras:
        rel["ppr_artists"] = extras
    else:
        rel.pop("ppr_artists", None)


def _weekly_rows_from_metrics(release_id: int) -> List[dict]:
    """SQLite Actual-only fallback when get_release_forecasts is empty/unavailable."""
    weekly: List[dict] = []
    sql = (
        "SELECT WEEK_ENDING_DATE, STREAMING_EQUIVALENT, PRODUCT_SALES, SONG_SALE_EQUIVALENT "
        "FROM MARKETSHARE_RELEASE_METRICS WHERE RELEASE_ID = ? "
        "ORDER BY date(WEEK_ENDING_DATE) ASC"
    )
    with sqlite_connect() as conn:
        for week, streams, sales, songs in conn.execute(sql, (int(release_id),)):
            week_s = str(week).split(" ")[0][:10] if week is not None else ""
            se, ps, ss = _num_int(streams), _num_int(sales), _num_int(songs)
            weekly.append(
                {
                    "Week Ending Date": week_s,
                    "data_type": "Actual",
                    "streaming_equivalent": se,
                    "product_sales": ps,
                    "song_sale_equivalent": ss,
                    "total": se + ps + ss,
                }
            )
    return weekly


def _weekly_from_release_forecasts(release_id: int, year: Optional[int] = None) -> List[dict]:
    """
    Same payload as GET /v1/releases/{id}/weekly — Actual + Forecast album units.

    Falls back to SQLite Actual-only metrics if the forecast path returns empty
    or raises (e.g. missing peak / engine not loaded).
    """
    import model_handler

    try:
        df = model_handler.get_release_forecasts(int(release_id), year=year)
    except Exception:
        logger.exception(
            "boot releases: get_release_forecasts failed for id=%s; using Actual-only",
            release_id,
        )
        return _weekly_rows_from_metrics(release_id)

    if df is None or df.empty:
        return _weekly_rows_from_metrics(release_id)

    # Match live GET /v1/releases/{id}/weekly JSON rounding/shape.
    return _records_from_df(df)


def release_boot_item_from_row(
    row: sqlite3.Row,
    *,
    weekly: Optional[List[dict]] = None,
    l3_map: Optional[Dict[str, str]] = None,
) -> dict:
    """
    One EXPECTED_RELEASES row → boot ``releases.items[]`` shape.

    Enough for cold-start lists/charts; editor may still call GET /v1/releases/{id}.
    ``level_3_distributor`` is AMG-only (Atlantic Records / 10K / 300 / Other AMG).
    """
    rid = _row_get(row, "RELEASE_ID")
    mrelg = str(_row_get(row, "MRELG_ID") or "").strip()
    label_name = str(_row_get(row, "LABEL_NAME") or "").strip()
    product_type = str(_row_get(row, "PRODUCT_TYPE") or "").strip()
    cluster_raw = _row_get(row, "CLUSTER")
    cluster: Optional[int]
    try:
        cluster = int(cluster_raw) if cluster_raw is not None else None
    except (TypeError, ValueError):
        cluster = None

    level_3: Optional[str] = None
    try:
        from model.amg_l3 import level_3_distributor_for_expected

        level_3 = level_3_distributor_for_expected(mrelg, label_name, l3_map)
    except Exception:
        logger.exception("boot release: AMG L3 lookup failed mrelg=%s", mrelg)

    return {
        "id": int(rid) if rid is not None else None,
        "album": str(_row_get(row, "TITLE") or "").strip(),
        "artist": str(_row_get(row, "ARTIST") or "").strip(),
        "label_name": label_name,
        "level_3_distributor": level_3,
        "release_date": (
            str(_row_get(row, "RELEASE_DATE")).split(" ")[0][:10]
            if _row_get(row, "RELEASE_DATE") is not None
            else ""
        ),
        "mrelg_id": mrelg,
        "product_type": product_type,
        "genre": str(_row_get(row, "GENRE") or "").strip(),
        "scenario": str(_row_get(row, "SCENARIO") or "").strip() or "Base",
        # Persisted street-week AE (chart week of RELEASE_DATE; stub weeks already skipped).
        "fw_vol": _num_float(_row_get(row, "EXPECTED_ALBUM_EQUIVALENT")),
        "fw_streams": _num_float(_row_get(row, "FW_STREAMS")),
        "fw_songs": _num_float(_row_get(row, "FW_SONGS")),
        "fw_sales": _num_float(_row_get(row, "FW_SALES")),
        "fy_vol": _num_float(_row_get(row, "FY_VOL")),
        "avg_historical_w1_product_ratio": _num_float(
            _row_get(row, "AVG_HISTORICAL_W1_PRODUCT_RATIO"), 0.3
        ),
        "product_ratio_coefficient": _num_float(
            _row_get(row, "PRODUCT_RATIO_COEFFICIENT"), 0.3
        ),
        "cluster": cluster,
        "weekly": list(weekly or []),
    }


def release_boot_item_by_id(release_id: int) -> dict:
    """Load one release as a boot item (for create/update API responses)."""
    import model_handler
    from snowflake_conn import load_sql
    from sqlite_handler import ensure_expected_releases_fw_columns

    model_handler._verify_id(release_id)
    query = load_sql(model_handler.RELEASE_GET_QUERY)
    with sqlite_connect() as conn:
        ensure_expected_releases_fw_columns(conn)
        conn.row_factory = sqlite3.Row
        row = conn.execute(query, (int(release_id),)).fetchone()
        if row is None:
            raise ValueError(f"No release found with id = {release_id}.")

    weekly = _weekly_from_release_forecasts(int(release_id))
    return release_boot_item_from_row(row, weekly=weekly)


def build_streaming_section(year: Optional[int] = None) -> dict:
    """Roster rows + SQLite weekly worldwide streams (no Snowflake / no forecast).

    Default / latest YEAR: full 78-week Current window. Archive year: street
    in that Luminate YEAR. Never deletes STREAMING_ROSTER_2026.
    """
    import model_handler
    import luminate_year

    roster = model_handler.get_streaming_roster_2026()
    if year is not None:
        latest = luminate_year.latest_year()
        roster = [
            r
            for r in roster
            if luminate_year.release_on_year_board(
                r.get("RELEASE_DATE"), int(year), latest=latest
            )
        ]
    mrelg_ids = [
        str(r.get("MRELG_ID") or "").strip()
        for r in roster
        if str(r.get("MRELG_ID") or "").strip()
    ]

    by_mrelg: Dict[str, List[dict]] = {mid: [] for mid in mrelg_ids}
    if mrelg_ids:
        placeholders = ",".join("?" * len(mrelg_ids))
        sql = (
            "SELECT MRELG_ID, WEEK_ENDING_DATE, GLOBAL_STREAMS "
            "FROM MARKETSHARE_WEEKLY_GLOBAL_STREAMS "
            f"WHERE MRELG_ID IN ({placeholders}) "
            "ORDER BY MRELG_ID, date(WEEK_ENDING_DATE) ASC"
        )
        with sqlite_connect() as conn:
            cur = conn.execute(sql, mrelg_ids)
            for mid, week, streams in cur.fetchall():
                key = str(mid or "").strip()
                if key not in by_mrelg:
                    continue
                week_s = str(week).split(" ")[0][:10] if week is not None else ""
                by_mrelg[key].append(
                    {
                        "week_ending_date": week_s,
                        "global_streams": _num_int(streams),
                    }
                )

    releases: List[dict] = []
    by_artist, by_mrelg_ppr = _ppr_lookup_maps()
    for row in roster:
        mid = str(row.get("MRELG_ID") or "").strip()
        if not mid:
            continue
        item = {
            "MRELG_ID": mid,
            "PRODUCT_TYPE": row.get("PRODUCT_TYPE"),
            "TITLE": row.get("TITLE"),
            "ARTIST": row.get("ARTIST"),
            "LUMINATE_ARTIST_ID": row.get("LUMINATE_ARTIST_ID"),
            "LABEL_NAME": row.get("LABEL_NAME"),
            "PARENT_GROUP": row.get("PARENT_GROUP"),
            "RELEASE_DATE": (
                str(row.get("RELEASE_DATE") or "").split(" ")[0][:10]
                if row.get("RELEASE_DATE") is not None
                else ""
            ),
            "forecast_route": row.get("forecast_route")
            or model_handler.streaming_forecast_route(row.get("PRODUCT_TYPE")),
            "weekly_streams": by_mrelg.get(mid, []),
        }
        _stamp_release_ppr(item, by_artist=by_artist, by_mrelg=by_mrelg_ppr)
        releases.append(item)

    return {"count": len(releases), "releases": releases}


def build_marketshare_section(year: Optional[int] = None) -> dict:
    """YTD actuals + full-year weekly (actuals stitched + forecast) from existing APIs."""
    import model_handler
    import luminate_year

    y = luminate_year.resolve_year(year)
    actuals = _records_from_df(model_handler.get_marketshare_actuals(year=y))
    weekly = _records_from_df(model_handler.get_marketshare_forecasts(year=y))
    try:
        amg_l3 = _records_from_df(model_handler.get_amg_l3_forecasts(year=y))
    except Exception:
        logger.exception("boot marketshare: amg_l3 sidecar failed; omitting key")
        amg_l3 = []
    try:
        year_releases = model_handler.get_year_impact_releases(year=y)
    except Exception:
        logger.exception("boot marketshare: year_releases failed; omitting key")
        year_releases = {"year": y, "count": 0, "releases": []}
    try:
        wrapped = model_handler.get_year_wrapped(year=y)
    except Exception:
        logger.exception("boot marketshare: wrapped failed; omitting key")
        wrapped = {"year": y, "slides": [], "finalized": False}
    return {
        "chart_year": y,
        "available_years": luminate_year.available_years(),
        "actuals": actuals,
        "weekly": weekly,
        "amg_l3": amg_l3,
        "year_releases": year_releases,
        "wrapped": wrapped,
    }


def build_releases_section(year: Optional[int] = None) -> dict:
    """
    EXPECTED_RELEASES (backfill + manual drops) + weekly Actual + Forecast.

    Uses the same path as GET /v1/releases/{id}/weekly so boot curves match live.
    """
    import model_handler

    # Warm the forecast engine once before the per-release loop.
    try:
        model_handler.get_engine()
    except Exception:
        logger.exception(
            "boot releases: forecast engine failed to load; Actual-only fallbacks may apply"
        )

    rows = model_handler._get_all_release_rows()
    import luminate_year

    y = luminate_year.resolve_year(year)
    latest = luminate_year.latest_year()
    rows = [
        row
        for row in rows
        if luminate_year.release_on_year_board(
            _row_get(row, "RELEASE_DATE"), y, latest=latest
        )
    ]
    items: List[dict] = []
    forecast_ok = 0
    forecast_fallback = 0
    try:
        from model.amg_l3 import load_l3_map

        l3_map = load_l3_map()
    except Exception:
        logger.exception("boot releases: AMG L3 map failed; level_3_distributor will be null")
        l3_map = {}

    for i, row in enumerate(rows):
        rid = _row_get(row, "RELEASE_ID")
        if rid is None:
            continue
        rid_i = int(rid)
        weekly = _weekly_from_release_forecasts(rid_i, year=y)
        has_forecast = any(str(w.get("data_type") or "") == "Forecast" for w in weekly)
        if has_forecast:
            forecast_ok += 1
        else:
            forecast_fallback += 1
        items.append(release_boot_item_from_row(row, weekly=weekly, l3_map=l3_map))
        if (i + 1) % 25 == 0:
            logger.info(
                "boot releases: progress %d/%d (with_forecast=%d fallback=%d)",
                i + 1,
                len(rows),
                forecast_ok,
                forecast_fallback,
            )

    logger.info(
        "boot releases: done count=%d with_forecast=%d actual_only_fallback=%d",
        len(items),
        forecast_ok,
        forecast_fallback,
    )
    return {
        "count": len(items),
        "items": items,
        "with_forecast": forecast_ok,
        "actual_only_fallback": forecast_fallback,
    }


def build_ppr_section() -> dict:
    try:
        from artist_ppr import build_boot_ppr_section

        return build_boot_ppr_section()
    except Exception:
        logger.warning("boot ppr section failed", exc_info=True)
        return {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "count": 0,
            "artists": {},
            "by_release": [],
            "by_release_count": 0,
        }


def build_boot_payload(year: Optional[int] = None) -> dict:
    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": BOOT_VERSION,
        "ui": UI_CONTRACT,
        "streaming": build_streaming_section(year=year),
        "marketshare": build_marketshare_section(year=year),
        "releases": build_releases_section(year=year),
        "ppr": build_ppr_section(),
    }


def boot_payload_for_requested_year(year: int) -> dict:
    """
    Explicit ``year=`` on GET /v1/boot.json is the archive tab for that
    Luminate YEAR, even when it is still the live YEAR.

    Completed years assemble pie + year_releases from freeze CSVs and
    75k from live SQLite street-year filter. There is no frozen boot.json.
    The live YEAR overlays the existing boot.json snapshot (keeps weekly
    curves; does not re-run 75k inject) and adds chart_year / year_releases
    plus a YEAR-street filter on releases.
    """
    import luminate_year

    y = int(year)
    latest = luminate_year.latest_year()
    if y != latest:
        return build_boot_payload(year=y)
    return _archive_overlay_live_snapshot(y)


def stamp_live_boot_year_meta(payload: dict) -> dict:
    """
    Live GET /v1/boot.json is the on-disk snapshot (no 75k re-inject).
    Stamp chart_year / available_years / year_releases so the archive tab
    can use live boot while 2026 is still latest. Does not filter releases.
    """
    import luminate_year
    import model_handler

    y = luminate_year.latest_year()
    ms = dict(payload.get("marketshare") or {})
    ms["chart_year"] = y
    ms["available_years"] = luminate_year.available_years()
    try:
        ms["year_releases"] = model_handler.get_year_impact_releases(year=y)
    except Exception:
        logger.exception("live boot: year_releases stamp failed")
        if not isinstance(ms.get("year_releases"), dict):
            ms["year_releases"] = {"year": y, "count": 0, "releases": []}
    try:
        ms["wrapped"] = model_handler.get_year_wrapped(year=y)
    except Exception:
        logger.exception("live boot: wrapped stamp failed")
        if not isinstance(ms.get("wrapped"), dict):
            ms["wrapped"] = {"year": y, "slides": [], "finalized": False}
    payload["marketshare"] = ms
    return payload


def _archive_overlay_live_snapshot(year: int) -> dict:
    import luminate_year
    import model_handler

    y = int(year)
    body = load_boot_json_bytes()
    if body is None:
        return build_boot_payload(year=y)
    payload = json.loads(body)
    ms = dict(payload.get("marketshare") or {})
    ms["chart_year"] = y
    ms["available_years"] = luminate_year.available_years()
    try:
        ms["year_releases"] = model_handler.get_year_impact_releases(year=y)
    except Exception:
        logger.exception("archive overlay: year_releases failed")
        ms["year_releases"] = {"year": y, "count": 0, "releases": []}
    try:
        ms["wrapped"] = model_handler.get_year_wrapped(year=y)
    except Exception:
        logger.exception("archive overlay: wrapped failed")
        ms["wrapped"] = {"year": y, "slides": [], "finalized": False}
    payload["marketshare"] = ms

    rel = dict(payload.get("releases") or {})
    items = [
        it
        for it in (rel.get("items") or [])
        if luminate_year.year_of_street(it.get("release_date")) == y
    ]
    rel["items"] = items
    rel["count"] = len(items)
    payload["releases"] = rel

    streaming = dict(payload.get("streaming") or {})
    srel = [
        r
        for r in (streaming.get("releases") or [])
        if luminate_year.year_of_street(r.get("RELEASE_DATE") or r.get("release_date")) == y
    ]
    streaming["releases"] = srel
    streaming["count"] = len(srel)
    payload["streaming"] = streaming
    return payload


def _write_boot_payload(payload: dict) -> dict:
    """Serialize payload to local boot.json and upload to S3. Returns summary extras."""
    import gc
    import os
    from api.s3_pull import upload_boot_json

    gc.collect()
    body = json.dumps(payload, separators=(",", ":"), default=str)
    body_bytes = body.encode("utf-8")

    local_path = boot_json_local_path()
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = local_path.with_name(local_path.name + ".tmp")
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(body_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, local_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    s3_uri = upload_boot_json(body_bytes)
    return {
        "path": str(local_path),
        "s3_uri": s3_uri,
        "bytes": len(body_bytes),
    }


def patch_boot_json_release_labels(updates: Dict[str, str]) -> dict:
    """
    Rewrite ``releases.items[].label_name`` for given MRELG_IDs without
    rebuilding forecast curves. Used after owner recheck so the AE popup
    matches weekly_albums. No-op if boot.json is missing.
    """
    path = boot_json_local_path()
    if not path.is_file():
        logger.warning("patch_boot_json_release_labels: boot.json missing; skip")
        return {"ok": False, "patched": False, "reason": "boot.json missing"}
    mapped = {
        str(k or "").strip(): str(v or "").strip()
        for k, v in (updates or {}).items()
        if str(k or "").strip() and str(v or "").strip()
    }
    if not mapped:
        return {"ok": True, "patched": False, "reason": "empty updates"}

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        logger.exception("patch_boot_json_release_labels: failed to read boot.json")
        return {"ok": False, "patched": False, "reason": str(e)}

    n = 0
    rel = payload.get("releases") or {}
    items = rel.get("items") or []
    for item in items:
        if not isinstance(item, dict):
            continue
        mid = str(item.get("mrelg_id") or item.get("MRELG_ID") or "").strip()
        new_lab = mapped.get(mid)
        if not new_lab:
            continue
        if str(item.get("label_name") or "").strip() != new_lab:
            item["label_name"] = new_lab
            n += 1

    if n == 0:
        return {"ok": True, "patched": False, "matched": 0}

    payload["release_labels_patched_at"] = datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    written = _write_boot_payload(payload)
    summary = {"ok": True, "patched": True, "matched": n, **written}
    logger.info("patch_boot_json_release_labels: %s", summary)
    return summary


def patch_boot_json_ppr() -> dict:
    """
    Replace boot.ppr (and stamp streaming.releases PPR fields) without rebuilding
    forecast curves. No-op if boot.json is missing.
    """
    path = boot_json_local_path()
    if not path.is_file():
        logger.warning("patch_boot_json_ppr: boot.json missing; skip")
        return {"ok": False, "patched": False, "reason": "boot.json missing"}

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        logger.exception("patch_boot_json_ppr: failed to read boot.json")
        return {"ok": False, "patched": False, "reason": str(e)}

    section = build_ppr_section()
    payload["ppr"] = section
    payload["ppr_patched_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    by_artist: Dict[str, dict] = {}
    for aid, rec in (section.get("artists") or {}).items():
        key = str(aid or "").strip()
        if key:
            by_artist[key.upper()] = rec
    by_mrelg: Dict[str, List[dict]] = {}
    for row in section.get("by_release") or []:
        mid = str((row or {}).get("mrelg_id") or "").strip()
        if mid:
            by_mrelg.setdefault(mid, []).append(row)

    streaming = payload.get("streaming") or {}
    for rel in streaming.get("releases") or []:
        if isinstance(rel, dict):
            _stamp_release_ppr(rel, by_artist=by_artist, by_mrelg=by_mrelg)

    written = _write_boot_payload(payload)
    summary = {
        "ok": True,
        "patched": True,
        "ppr_count": section.get("count", 0),
        "by_release_count": section.get("by_release_count", 0),
        **written,
    }
    logger.info("patch_boot_json_ppr: %s", summary)
    return summary


def export_boot_json_snapshot() -> dict:
    """
    Build boot.json, write model/data/boot.json, upload to S3 root boot.json.

    Returns a summary dict for job / refresh_weekly stage reporting.
    """
    import os

    # Reclaim leaked sqlite FDs from prewarm (`with sqlite3.connect` does not
    # close on 3.14) before we open query files / write boot.json.
    try:
        nfd = len(os.listdir(f"/proc/{os.getpid()}/fd"))
    except Exception:
        nfd = -1
    logger.info("export_boot_json_snapshot: open_fds=%s after gc", nfd)

    try:
        from sqlite_handler import wal_checkpoint

        wal_checkpoint("TRUNCATE")
    except Exception:
        logger.warning("export_boot_json_snapshot: wal_checkpoint failed", exc_info=True)

    t0 = datetime.now(timezone.utc)
    payload = build_boot_payload()
    written = _write_boot_payload(payload)

    streaming = payload.get("streaming") or {}
    releases = payload.get("releases") or {}
    ms = payload.get("marketshare") or {}
    ppr = payload.get("ppr") or {}
    summary = {
        "ok": True,
        **written,
        "generated_at": payload.get("generated_at"),
        "streaming_count": streaming.get("count", 0),
        "releases_count": releases.get("count", 0),
        "releases_with_forecast": releases.get("with_forecast", 0),
        "releases_actual_only_fallback": releases.get("actual_only_fallback", 0),
        "marketshare_actuals": len(ms.get("actuals") or []),
        "marketshare_weekly": len(ms.get("weekly") or []),
        "marketshare_amg_l3": len(ms.get("amg_l3") or []),
        "marketshare_year_releases": (ms.get("year_releases") or {}).get("count", 0),
        "ppr_count": ppr.get("count", 0),
        "elapsed_sec": round((datetime.now(timezone.utc) - t0).total_seconds(), 2),
    }
    logger.info("export_boot_json_snapshot: %s", summary)
    return summary


def load_boot_json_bytes() -> Optional[bytes]:
    """Return local boot.json bytes if present."""
    path = boot_json_local_path()
    if not path.is_file():
        return None
    return path.read_bytes()
