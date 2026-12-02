"""
AMG L3 Current title list + weekly AE + simple EOY retention (not 75k inject).

Prefers amg_l3_title_weeks.csv: titles whose peak weekly AE ever cleared
MIN_AE (2,500), with every subsequent US week (including sub-2,500). Falls
back to attribution_mrelg_weekly.csv (per-week floor 2,500) if the dedicated
extract is missing. Dual-gate attribution is unchanged.

Filters to Atlantic Music Group children whose first_sale is within
CURRENT_WINDOW_WEEKS (78) of as-of.

EOY tail is geometric week-over-week retention from consecutive actuals —
no archetype clustering, no EXPECTED_RELEASES write, no pie inject.

Nested Luminate albums (deluxe / homage pack sharing the original's tracks)
are collapsed at serve time: same artist, overlapping weeks, nearly identical
AE series. Canonical = earliest first_sale. Not a frontend filter.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from snowflake_conn import get_snowflake_connection, load_sql
import luminate_year

from .amg_l3_labels import (
    AMG_L3_CHILDREN,
    AMG_L3_TITLE_WEEKS_CSV,
    AMG_L3_TITLE_WEEKS_QUERY,
    AMG_PARENT,
    BOOK_GATE_AE,
    CURRENT_WINDOW_WEEKS,
)

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "data"
ATTRIBUTION_CSV = DATA_DIR / "attribution_mrelg_weekly.csv"
TITLE_WEEKS_CSV = DATA_DIR / AMG_L3_TITLE_WEEKS_CSV

MIN_AE = 2500
RETENTION_LOOKBACK = 8
RETENTION_MIN = 0.92
RETENTION_MAX = 0.995
RETENTION_DEFAULT = 0.98
FLOOR_FRAC = 0.25
NEST_MIN_OVERLAP_WEEKS = 8
NEST_MIN_CORR = 0.98
NEST_RATIO_HI = 1.15  # max(median_ratio, 1/ratio); ~15% AE level match

_lock = threading.Lock()
_frame: Optional[pd.DataFrame] = None
_sig: tuple[str, int, int] | None = None


def clear_cache() -> None:
    global _frame, _sig
    with _lock:
        _frame = None
        _sig = None


def _file_sig(path: Path) -> tuple[str, int, int]:
    st = path.stat()
    return str(path), st.st_mtime_ns, st.st_size


def _title_weeks_source() -> Path:
    if TITLE_WEEKS_CSV.is_file() and TITLE_WEEKS_CSV.stat().st_size > 0:
        return TITLE_WEEKS_CSV
    return ATTRIBUTION_CSV


def _iso(v: Any) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    ts = pd.to_datetime(v, errors="coerce")
    if pd.isna(ts):
        return str(v)[:10]
    return ts.strftime("%Y-%m-%d")


def pull_title_weeks() -> dict[str, Any]:
    """Full-replace Snowflake pull: peak ≥ MIN_AE, every week after first_sale."""
    sql = (
        load_sql(AMG_L3_TITLE_WEEKS_QUERY)
        .replace("{MIN_AE}", str(int(MIN_AE)))
        .replace("{CURRENT_WINDOW_WEEKS}", str(int(CURRENT_WINDOW_WEEKS)))
    )
    with get_snowflake_connection() as sf:
        df = sf.query(sql)
    df.columns = [str(c).strip().lstrip("\ufeff").upper() for c in df.columns]
    TITLE_WEEKS_CSV.parent.mkdir(parents=True, exist_ok=True)
    tmp = TITLE_WEEKS_CSV.with_suffix(".csv.tmp")
    out = df.copy()
    for col in ("WEEK_END_DATE", "FIRST_SALE_DATE"):
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], errors="coerce").dt.strftime("%Y-%m-%d")
    out.to_csv(tmp, index=False)
    tmp.replace(TITLE_WEEKS_CSV)
    clear_cache()
    n_titles = int(out["MRELG_ID"].nunique()) if "MRELG_ID" in out.columns and not out.empty else 0
    summary = {
        "ok": True,
        "csv": AMG_L3_TITLE_WEEKS_CSV,
        "rows": int(len(out)),
        "titles": n_titles,
        "min_ae": MIN_AE,
        "min_ae_scope": "peak",
        "current_window_weeks": CURRENT_WINDOW_WEEKS,
    }
    logger.info("amg_l3_titles.pull_title_weeks: %s", summary)
    return summary


def _load_amg_l3() -> pd.DataFrame:
    """AMG L3 title weeks. MIN_AE is peak membership, not a per-week floor."""
    global _frame, _sig
    path = _title_weeks_source()
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {TITLE_WEEKS_CSV} and fallback {ATTRIBUTION_CSV}"
        )
    sig = _file_sig(path)
    with _lock:
        if _frame is not None and _sig == sig:
            return _frame.copy()
    df = pd.read_csv(
        path,
        usecols=[
            "WEEK_END_DATE",
            "MRELG_ID",
            "TITLE",
            "ARTIST",
            "FIRST_SALE_DATE",
            "AE",
            "OWNER_LABEL",
            "LEVEL_3_DISTRIBUTOR",
        ],
    )
    df["WEEK_END_DATE"] = pd.to_datetime(df["WEEK_END_DATE"], errors="coerce")
    df["FIRST_SALE_DATE"] = pd.to_datetime(df["FIRST_SALE_DATE"], errors="coerce")
    df["AE"] = pd.to_numeric(df["AE"], errors="coerce")
    df["OWNER_LABEL"] = df["OWNER_LABEL"].fillna("").astype(str).str.strip()
    df["LEVEL_3_DISTRIBUTOR"] = df["LEVEL_3_DISTRIBUTOR"].fillna("").astype(str).str.strip()
    df["MRELG_ID"] = df["MRELG_ID"].astype(str).str.strip()
    df["TITLE"] = df["TITLE"].fillna("").astype(str)
    df["ARTIST"] = df["ARTIST"].fillna("").astype(str)
    df = df.loc[
        (df["OWNER_LABEL"] == AMG_PARENT)
        & (df["LEVEL_3_DISTRIBUTOR"].isin(AMG_L3_CHILDREN))
        & df["WEEK_END_DATE"].notna()
        & df["FIRST_SALE_DATE"].notna()
        & df["AE"].notna()
        & (df["AE"] > 0)
    ].copy()
    peak = df.groupby("MRELG_ID")["AE"].transform("max")
    df = df.loc[peak >= MIN_AE].copy()
    df = df.sort_values(["WEEK_END_DATE", "AE"], ascending=[True, False]).reset_index(
        drop=True
    )
    with _lock:
        _frame = df
        _sig = sig
        return df.copy()


def _as_of(df: pd.DataFrame) -> pd.Timestamp:
    mx = df["WEEK_END_DATE"].max()
    if pd.isna(mx):
        raise FileNotFoundError("No AMG L3 title-weeks in extract")
    return pd.Timestamp(mx).normalize()


def _current_cut(as_of: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(as_of).normalize() - pd.Timedelta(weeks=CURRENT_WINDOW_WEEKS)


def _in_current_window(df: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    cut = _current_cut(as_of)
    ids = df.loc[df["FIRST_SALE_DATE"] >= cut, "MRELG_ID"].unique()
    return df.loc[df["MRELG_ID"].isin(ids)].copy()


def _artist_key(name: Any) -> str:
    return str(name or "").strip().casefold()


def _nested_clusters(df: pd.DataFrame) -> tuple[dict[str, str], dict[str, list[str]]]:
    """
    Map nested MRELG → canonical MRELG (earliest first_sale in the cluster).

    Pair rule: same artist, ≥8 overlapping weeks, AE corr ≥ 0.98, and
    max(median AE ratio, 1/ratio) ≤ 1.15. Identical series count as corr 1.
    """
    duplicate_of: dict[str, str] = {}
    nested_ids: dict[str, list[str]] = {}
    if df.empty:
        return duplicate_of, nested_ids

    meta = (
        df.sort_values("WEEK_END_DATE")
        .groupby("MRELG_ID", sort=False)
        .agg(
            ARTIST=("ARTIST", "last"),
            TITLE=("TITLE", "last"),
            FIRST_SALE_DATE=("FIRST_SALE_DATE", "min"),
            N_WEEKS=("WEEK_END_DATE", "nunique"),
            PEAK_AE=("AE", "max"),
        )
        .reset_index()
    )
    if len(meta) < 2:
        return duplicate_of, nested_ids

    parent = {str(m): str(m) for m in meta["MRELG_ID"]}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    by_artist: dict[str, list[str]] = {}
    for row in meta.itertuples(index=False):
        by_artist.setdefault(_artist_key(row.ARTIST), []).append(str(row.MRELG_ID))

    wide = df.pivot_table(
        index="WEEK_END_DATE", columns="MRELG_ID", values="AE", aggfunc="sum"
    )
    wide.columns = [str(c) for c in wide.columns]

    for ids in by_artist.values():
        if len(ids) < 2:
            continue
        cols = [i for i in ids if i in wide.columns]
        if len(cols) < 2:
            continue
        sub = wide[cols]
        for i, a in enumerate(cols):
            for b in cols[i + 1 :]:
                pair = sub[[a, b]].dropna()
                if len(pair) < NEST_MIN_OVERLAP_WEEKS:
                    continue
                sa = pair[a].astype(float)
                sb = pair[b].astype(float)
                if float(sa.max()) <= 0 or float(sb.max()) <= 0:
                    continue
                std_a = float(sa.std(ddof=0))
                std_b = float(sb.std(ddof=0))
                if std_a == 0.0 and std_b == 0.0:
                    corr = 1.0 if float((sa - sb).abs().max()) <= 1.0 else 0.0
                else:
                    corr = float(sa.corr(sb))
                if corr != corr:  # NaN
                    continue
                ratio = float((sa / sb.mask(sb <= 0)).median())
                if ratio != ratio or ratio <= 0:
                    continue
                level = max(ratio, 1.0 / ratio)
                if corr >= NEST_MIN_CORR and level <= NEST_RATIO_HI:
                    _union(a, b)

    meta_idx = meta.set_index("MRELG_ID")
    clusters: dict[str, list[str]] = {}
    for mid in parent:
        clusters.setdefault(_find(mid), []).append(mid)

    for members in clusters.values():
        if len(members) < 2:
            continue

        def _canon_key(mid: str) -> tuple:
            row = meta_idx.loc[mid]
            fs = pd.Timestamp(row["FIRST_SALE_DATE"])
            fs_ord = fs.value if pd.notna(fs) else 0
            return (fs_ord, -int(row["N_WEEKS"]), -float(row["PEAK_AE"]), mid)

        members_sorted = sorted(members, key=_canon_key)
        canonical = members_sorted[0]
        nested_ids[canonical] = [m for m in members_sorted[1:]]
        for m in members_sorted[1:]:
            duplicate_of[m] = canonical
        logger.info(
            "amg_l3 nested: keep %s (%s); drop %s",
            canonical,
            meta_idx.loc[canonical, "TITLE"],
            ", ".join(f"{m} ({meta_idx.loc[m, 'TITLE']})" for m in nested_ids[canonical]),
        )
    return duplicate_of, nested_ids


def _stamp_nested(
    payload: dict[str, Any],
    duplicate_of: dict[str, str],
    nested_ids: dict[str, list[str]],
    titles_by_id: dict[str, str] | None = None,
) -> dict[str, Any]:
    mid = str(payload.get("mrelg_id") or "")
    if mid in duplicate_of:
        payload["duplicate_of"] = duplicate_of[mid]
        if titles_by_id and duplicate_of[mid] in titles_by_id:
            payload["duplicate_of_title"] = titles_by_id[duplicate_of[mid]]
        payload["include_in_totals"] = False
    else:
        payload["duplicate_of"] = None
        payload["include_in_totals"] = True
        kids = nested_ids.get(mid) or []
        if kids:
            payload["nested_mrelg_ids"] = kids
    return payload


def _require_l3(level_3_distributor: str | None) -> str:
    lab = (level_3_distributor or "").strip()
    if not lab:
        return ""
    if lab not in AMG_L3_CHILDREN:
        raise ValueError(
            "level_3_distributor must be Atlantic Records, 10K Projects, or 300 Entertainment"
        )
    return lab


def _retention_and_floor(dates: list[pd.Timestamp], aes: list[float]) -> tuple[float, float]:
    """Median WOW on consecutive (7-day) positive pairs; floor = min(actuals)*0.25."""
    pos = [float(a) for a in aes if a > 0]
    floor = (min(pos) * FLOOR_FRAC) if pos else 0.0
    ratios: list[float] = []
    for i in range(1, len(dates)):
        prev, cur = float(aes[i - 1]), float(aes[i])
        gap = int((dates[i] - dates[i - 1]).days)
        if gap == 7 and prev > 0 and cur > 0:
            ratios.append(cur / prev)
    use = ratios[-RETENTION_LOOKBACK:]
    if not use:
        return RETENTION_DEFAULT, floor
    use_sorted = sorted(use)
    r = float(use_sorted[len(use_sorted) // 2])
    r = min(RETENTION_MAX, max(RETENTION_MIN, r))
    return r, floor


def _future_thursdays(after: pd.Timestamp, eoy: pd.Timestamp) -> pd.DatetimeIndex:
    start = pd.Timestamp(after).normalize() + pd.Timedelta(days=7)
    end = pd.Timestamp(eoy).normalize()
    if start > end:
        return pd.DatetimeIndex([])
    return pd.date_range(start=start, end=end, freq="W-THU")


def _extend_retention(
    last_ae: float,
    n_forecast: int,
    retention: float,
    floor: float,
) -> list[float]:
    if n_forecast <= 0:
        return []
    series: list[float] = []
    prev = float(last_ae)
    for _ in range(n_forecast):
        above = max(0.0, prev - floor)
        nxt = max(floor, floor + above * retention)
        series.append(nxt)
        prev = nxt
    return series


def _title_curve(sub: pd.DataFrame, eoy: pd.Timestamp) -> dict[str, Any]:
    sub = sub.sort_values("WEEK_END_DATE")
    last = sub.iloc[-1]
    dates = [pd.Timestamp(d).normalize() for d in sub["WEEK_END_DATE"].tolist()]
    aes = [float(a) for a in sub["AE"].tolist()]
    retention, floor = _retention_and_floor(dates, aes)
    last_ae = aes[-1]
    last_dt = dates[-1]
    fut_dates = _future_thursdays(last_dt, eoy)
    fut_aes = _extend_retention(last_ae, len(fut_dates), retention, floor)

    weeks: list[dict[str, Any]] = [
        {
            "week_end_date": d.strftime("%Y-%m-%d"),
            "ae": round(a, 1),
            "data_type": "Actual",
        }
        for d, a in zip(dates, aes)
    ]
    weeks.extend(
        {
            "week_end_date": d.strftime("%Y-%m-%d"),
            "ae": round(a, 1),
            "data_type": "Forecast",
        }
        for d, a in zip(fut_dates, fut_aes)
    )

    eoy_year = int(pd.Timestamp(eoy).year)
    ytd = sum(a for d, a in zip(dates, aes) if d.year == eoy_year)
    forecast_sum = float(sum(fut_aes))
    peak_ae = max(aes) if aes else 0.0
    return {
        "mrelg_id": str(last["MRELG_ID"]),
        "title": str(last["TITLE"]),
        "artist": str(last["ARTIST"]),
        "level_3_distributor": str(last["LEVEL_3_DISTRIBUTOR"]),
        "first_sale_date": _iso(last["FIRST_SALE_DATE"]),
        "last_actual_week": last_dt.strftime("%Y-%m-%d"),
        "last_ae": round(last_ae, 1),
        "peak_ae": round(peak_ae, 1),
        "in_75k_book": bool(peak_ae >= BOOK_GATE_AE),
        "curve": "retention",
        "retention": round(retention, 4),
        "floor": round(floor, 1),
        "ytd_ae": round(ytd, 1),
        "forecast_ae": round(forecast_sum, 1),
        "eoy_ae": round(ytd + forecast_sum, 1),
        "n_actual": len(aes),
        "n_forecast": len(fut_aes),
        "count": len(weeks),
        "weeks": weeks,
    }


def _eoy_iso() -> str:
    return luminate_year.year_end_iso(luminate_year.latest_year())


def _meta(as_of: pd.Timestamp) -> dict[str, Any]:
    return {
        "as_of": as_of.strftime("%Y-%m-%d"),
        "current_window_weeks": CURRENT_WINDOW_WEEKS,
        "min_ae": MIN_AE,
        "min_ae_scope": "peak",
        "eoy_date": _eoy_iso(),
        "curve": "retention",
    }


def list_titles(
    week_ending_date: str | None = None,
    level_3_distributor: str | None = None,
    include_duplicates: bool = False,
) -> dict[str, Any]:
    df = _load_amg_l3()
    if df.empty:
        return {
            "as_of": None,
            "current_window_weeks": CURRENT_WINDOW_WEEKS,
            "min_ae": MIN_AE,
            "min_ae_scope": "peak",
            "eoy_date": _eoy_iso(),
            "curve": "retention",
            "week_ending_date": week_ending_date,
            "count": 0,
            "titles": [],
        }
    as_of = _as_of(df)
    week = (week_ending_date or "").strip()[:10] or as_of.strftime("%Y-%m-%d")
    wk = pd.to_datetime(week, errors="coerce")
    if pd.isna(wk):
        raise ValueError(f"Invalid week_ending_date {week_ending_date!r}")
    wk = pd.Timestamp(wk).normalize()
    cur = _in_current_window(df, wk)
    duplicate_of, nested_ids = _nested_clusters(cur)
    titles_by_id = (
        cur.sort_values("WEEK_END_DATE")
        .groupby("MRELG_ID", sort=False)["TITLE"]
        .last()
        .astype(str)
        .to_dict()
    )
    sub = cur.loc[cur["WEEK_END_DATE"] == wk].copy()
    lab = _require_l3(level_3_distributor)
    if lab:
        sub = sub.loc[sub["LEVEL_3_DISTRIBUTOR"] == lab]
    titles: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    for r in sub.to_dict(orient="records"):
        mid = str(r["MRELG_ID"])
        row = {
            "mrelg_id": mid,
            "title": str(r["TITLE"]),
            "artist": str(r["ARTIST"]),
            "level_3_distributor": str(r["LEVEL_3_DISTRIBUTOR"]),
            "first_sale_date": _iso(r["FIRST_SALE_DATE"]),
            "week_end_date": _iso(r["WEEK_END_DATE"]),
            "ae": round(float(r["AE"]), 1),
        }
        _stamp_nested(row, duplicate_of, nested_ids, titles_by_id)
        if row.get("duplicate_of") and not include_duplicates:
            suppressed.append(
                {
                    "mrelg_id": mid,
                    "title": row["title"],
                    "artist": row["artist"],
                    "duplicate_of": row["duplicate_of"],
                    "duplicate_of_title": row.get("duplicate_of_title"),
                }
            )
            continue
        titles.append(row)
    return {
        **_meta(as_of),
        "week_ending_date": week,
        "include_duplicates": bool(include_duplicates),
        "count": len(titles),
        "titles": titles,
        "suppressed": suppressed,
    }


def title_weekly(mrelg_id: str) -> dict[str, Any]:
    mid = str(mrelg_id or "").strip()
    if not mid:
        raise ValueError("mrelg_id is required")
    df = _load_amg_l3()
    as_of = _as_of(df)
    cur = _in_current_window(df, as_of)
    sub = cur.loc[cur["MRELG_ID"] == mid]
    if sub.empty:
        raise FileNotFoundError(
            f"No AMG L3 Current-window weeks for mrelg_id={mid} "
            f"(age ≤ {CURRENT_WINDOW_WEEKS} weeks as of {as_of.strftime('%Y-%m-%d')})"
        )
    duplicate_of, nested_ids = _nested_clusters(cur)
    titles_by_id = (
        cur.sort_values("WEEK_END_DATE")
        .groupby("MRELG_ID", sort=False)["TITLE"]
        .last()
        .astype(str)
        .to_dict()
    )
    payload = _title_curve(sub, pd.Timestamp(_eoy_iso()))
    payload.update(_meta(as_of))
    return _stamp_nested(payload, duplicate_of, nested_ids, titles_by_id)


def list_title_weeks(
    level_3_distributor: str | None = None,
    include_forecast: bool = True,
    include_duplicates: bool = False,
) -> dict[str, Any]:
    """All Current-window AMG L3 titles with weekly AE (and optional EOY tail)."""
    df = _load_amg_l3()
    as_of = _as_of(df)
    cur = _in_current_window(df, as_of)
    lab = _require_l3(level_3_distributor)
    if lab:
        cur = cur.loc[cur["LEVEL_3_DISTRIBUTOR"] == lab]
    duplicate_of, nested_ids = _nested_clusters(cur)
    titles_by_id = (
        cur.sort_values("WEEK_END_DATE")
        .groupby("MRELG_ID", sort=False)["TITLE"]
        .last()
        .astype(str)
        .to_dict()
    )
    eoy = pd.Timestamp(_eoy_iso())
    titles: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    for _, sub in cur.groupby("MRELG_ID", sort=False):
        payload = _title_curve(sub, eoy)
        if not include_forecast:
            payload["weeks"] = [w for w in payload["weeks"] if w["data_type"] == "Actual"]
            payload["n_forecast"] = 0
            payload["forecast_ae"] = 0.0
            payload["eoy_ae"] = payload["ytd_ae"]
            payload["count"] = payload["n_actual"]
        _stamp_nested(payload, duplicate_of, nested_ids, titles_by_id)
        if payload.get("duplicate_of") and not include_duplicates:
            suppressed.append(
                {
                    "mrelg_id": payload["mrelg_id"],
                    "title": payload["title"],
                    "artist": payload["artist"],
                    "level_3_distributor": payload["level_3_distributor"],
                    "duplicate_of": payload["duplicate_of"],
                    "duplicate_of_title": payload.get("duplicate_of_title"),
                }
            )
            continue
        titles.append(payload)
    titles.sort(key=lambda t: (-float(t["last_ae"]), t["mrelg_id"]))
    return {
        **_meta(as_of),
        "include_forecast": bool(include_forecast),
        "include_duplicates": bool(include_duplicates),
        "count": len(titles),
        "titles": titles,
        "suppressed": suppressed,
    }


if __name__ == "__main__":
    import sys

    if "--pull" in sys.argv:
        print(pull_title_weeks())
    out = list_title_weeks()
    by: dict[str, int] = {}
    for t in out["titles"]:
        by[t["level_3_distributor"]] = by.get(t["level_3_distributor"], 0) + 1
    print(
        f"as_of={out['as_of']} window={out['current_window_weeks']}w "
        f"titles={out['count']} by_l3={by} eoy={out['eoy_date']}"
    )
    if out["titles"]:
        top = out["titles"][0]
        print(
            f"top last_ae {top['level_3_distributor']} {top['title']!r} "
            f"actuals={top['n_actual']} forecast={top['n_forecast']} "
            f"r={top['retention']} eoy_ae={top['eoy_ae']}"
        )
