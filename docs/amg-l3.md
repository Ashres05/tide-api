# AMG L3 Current-US sidecar

Implemented 2026-10-22. Ships Atlantic Records / 10K Projects / 300 Entertainment
(+ Other AMG residual) on the **same inverted Current-US pie** as the AMG parent.
Does **not** add those names to `TARGET_LABELS`.

Serve: `GET /v1/marketshare/weekly_amg_l3?week_ending_date=`
Titles (not 75k inject): `GET /v1/marketshare/amg_l3_titles` (one Thursday),
`GET /v1/marketshare/amg_l3_title_weeks` (all Current-window titles, L3 +
weekly AE + simple EOY retention), and
`GET /v1/marketshare/amg_l3_titles/{mrelg_id}` — from
`amg_l3_title_weeks.csv` (peak AE ≥ 2,500, every week after first_sale
including sub-2,500; first_sale ≤ 78 weeks). Dual-gate
`attribution_mrelg_weekly.csv` stays ≥ 2,500 per week.
Boot: `marketshare.amg_l3`
Rebuild: `python -m model.amg_l3` from `tide-api/`, also hooked into
`refresh_weekly` after parent `reload_artifacts` (non-fatal).

`BOOK_GATE_AE = 75_000` is parameterized in `model/amg_l3_labels.py` and **not
changed**. 75k-grid retune is a later parent-engine experiment.

First refresh (2026-10-22): 438 L3 actual rows (2018–2026-10-15), 208 served
rows (4 owners × 52 2026 weeks), additivity gap 0.0 pp vs AMG. Last actual
2026-10-15: Atlantic 5.61 / 10K 2.51 / 300 0.52 / Other 0.007 = AMG 8.6504.
EXPECTED_RELEASES currently has 8 Atlantic Records + 1 300 Entertainment 75k
titles and **no 10K** in the calendar — mix still forecasts 10K from residual.
L3 map pull is filtered to AMG-labeled expected mrelgs only.

Frontend (Vercel expand of the AMG tile) is **not** in this change.

---

## New files

| Path | Role |
| --- | --- |
| `model/amg_l3_labels.py` | Constants. Intentionally **not** in `marketshare_labels.py`. |
| `model/amg_l3.py` | Pull CSV, invert market from AMG parent, mix Prophet+recency, 75k inject split, YTD, serve. |
| `model/amg_l3_titles.py` | Current-window (≤78w) AMG L3 weekly AE + geometric EOY tail (no inject). |
| `queries/query_model_amg_l3.sql` | Current US, three child `LABEL_NAME`s. Same week bounds as `current_data_all`. |
| `queries/query_expected_releases_l3.sql` | `mrelg_id → level_3` for ids already on `EXPECTED_RELEASES`. |
| `queries/query_amg_l3_title_weeks.sql` | Current-window AMG L3 title weeks: peak ≥ 2,500, no per-week floor. |
| `docs/amg-l3.md` | This file. |

Written at refresh (gitignored via `*.csv` / `*.parquet` / `artifacts_amg_l3/`):

- `model/data/current_data_amg_l3.csv`
- `model/data/expected_releases_l3.csv`
- `model/data/amg_l3_weekly.csv` (S3 csv scope) + `.parquet`
- `model/data/amg_l3_title_weeks.csv` (peak ≥ 2,500 membership, all weeks)
- `model/artifacts_amg_l3/metadata.json`

---

## Existing files touched (minimal hooks)

No edits to `TARGET_LABELS`, `query_model_current_data_all.sql`,
`marketshare_labels.py`, `marketshare_75k_simulation.py`, `train_model.py`,
`change_attribution.py`, SQLite `EXPECTED_RELEASES` schema, or the 75k value.

### `tide-api/.gitignore`

- Added `artifacts_amg_l3/` next to `artifacts_75k/`.

### `tide-api/api/main.py`

- **Added** `GET /v1/marketshare/weekly_amg_l3` immediately after
  `GET /v1/marketshare/weekly`. Weekly eight-owner route is unchanged.
- Serializes via existing `model_handler.df_to_json`.
- **Added** `GET /v1/marketshare/amg_l3_titles`, `amg_l3_title_weeks`,
  `amg_l3_titles/{mrelg_id}` — Current-window title AE, not inject.

### `tide-api/boot_snapshot.py`

- Module docstring: `marketshare.amg_l3 ← get_amg_l3_forecasts`.
- `UI_CONTRACT.cold_start.use`: added `marketshare.amg_l3` string.
- `build_marketshare_section`: still returns `actuals` + `weekly`; **adds**
  `amg_l3` (empty list if sidecar throws — eight-owner boot still exports).
- `export_boot_json_snapshot` summary: added `marketshare_amg_l3` count.
- `release_boot_item_from_row`: AMG-only `level_3_distributor` from
  `expected_releases_l3.csv` (null for Warner/IGA/etc. and unmapped AMG).
  Create/update responses use the same helper.

### `tide-api/model_handler.py`

- `get_amg_l3_forecasts(week_ending_date)` — thin lazy import of
  `model.amg_l3.get_amg_l3_forecasts`. Date validation matches weekly.
- `get_amg_l3_titles` / `get_amg_l3_title_weekly` / `get_amg_l3_title_weeks`
  — lazy import of `model.amg_l3_titles`.
- `reload_artifacts`: also calls `model.amg_l3.clear_cache()` (try/except).
- `refresh_weekly`: after successful parent `reload_artifacts`, runs
  `model.amg_l3.refresh()` as stage `amg_l3`. **Non-fatal** so a sidecar
  failure cannot block eight-owner S3/boot. Docstring stage list got `5b`.

`train_model.py` is **not** hooked. L3 CSV pull lives inside `amg_l3.refresh`
so the weekly job does not need another core CSV stage.

`api/s3_pull.py` is **not** edited. `current_data_amg_l3.csv`,
`expected_releases_l3.csv`, and `amg_l3_weekly.csv` are covered by the existing
`model/data/*.csv` glob. Parquet is a local extra; CSV is the S3 copy.

---

## Model (what refresh does)

1. Incremental Snowflake pull of the three children → `current_data_amg_l3.csv`.
2. Invert market AE from AMG parent rows in `current_data_all.csv`
   (`AE * 100 / share`). Do not invert from a child.
3. Other AMG actuals = `AMG_AE − Σ children` (clip ≥ 0).
4. Residual mix: subtract per-week 75k-book AE (`attribution_mrelg_weekly.csv`,
   AMG owner, child `LEVEL_3`, `AE ≥ 75_000` that week) from child and AMG.
5. One Prophet per child on residual mix (`yearly_seasonality=2`). Recency =
   last 8 mix weeks, α=0.5 (`TIDE_CATALOG_RECENCY_*`). Other = 1 − children,
   then renormalize to 100.
6. Parent AMG AE from `get_marketshare_forecasts()` (existing engine). If that
   fails, actuals-only panel for 2026.
7. Forecast inject: same `generate_archetype_decay_curve` / peak ≥ 75k /
   excess over 20k / future weeks only, bucketed by `expected_releases_l3.csv`.
   `EXPECTED_RELEASES.LABEL_NAME` stays Atlantic Music Group.
8. `AE_c = π_c × (A − Σ I) + I_c`. If the sum drifts, **scale children to AMG**
   (parent stays source of truth).
9. YTD = `cumsum(share × market) / cumsum(market)` by Owner on the parent
  2026 week set (same identity as eight-owner weekly).

---

## Title weekly AE + EOY retention (not inject)

`CURRENT_WINDOW_WEEKS = 78` in `amg_l3_labels.py`. Membership is
`first_sale >= as_of − 78 weeks` on AMG children whose **peak** weekly AE
ever cleared 2,500 (`min_ae_scope: "peak"`). Once in, every US week after
first_sale is kept, including sub-2,500. Source:
`amg_l3_title_weeks.csv` (pulled in `amg_l3.refresh`). L3 is already on
the extract (`LEVEL_3_DISTRIBUTOR`). Dual-gate attribution is not widened.

EOY tail (`curve: "retention"`): median week-over-week of the last 8
**consecutive** (7-day) positive actuals, clipped to `[0.92, 0.995]`,
geometric decay toward `min(actuals) × 0.25`, remaining Luminate Thursdays
through `2026-12-31`. Actuals stay `data_type=Actual`; tail is `Forecast`.
Does **not** use archetype clusters, does **not** insert `EXPECTED_RELEASES`,
does **not** change the parent pie. `in_75k_book` is informational
(`peak_ae ≥ 75k` in the extract).

`eoy_ae` = 2026 actual YTD + forecast remainder (calendar year, not
share of AMG).

### Frontend (AMG mode)

1. **Inject pie / L3 share** — still `boot.marketshare.amg_l3` /
   `GET /v1/marketshare/weekly_amg_l3`. Unchanged.
2. **Calendar 75k** — still `boot.releases.items[]` with
   `level_3_distributor` on AMG rows. Unchanged. Do not POST sub-75k
   titles into add-release to get a curve.
3. **All Current AMG L3 titles (top-15 graph, popups)** — one call:
   `GET /v1/marketshare/amg_l3_title_weeks`. Optional
   `?level_3_distributor=10K Projects` and `?include_forecast=false`.
   Nested deluxe/pack MRELGs (same artist, weekly AE corr ≥ 0.98 and
   ratio ~1) are **omitted** from `titles[]` so stacked AE is not doubled.
   They appear in `suppressed[]` with `duplicate_of`. Plot only `titles[]`.
   Canonical rows may include `nested_mrelg_ids`. Pass
   `?include_duplicates=true` only to debug. Sort by `last_ae` or `peak_ae`.
   Plot `weeks[]` with Actual vs Forecast. Popup: same object; show
   `eoy_ae`, `retention`, `first_sale_date`, `level_3_distributor`.
4. **One title** — `GET /v1/marketshare/amg_l3_titles/{mrelg_id}` (same
   shape as one element of `titles[]`).
5. **Latest-Thursday snapshot** (rank that week only) —
   `GET /v1/marketshare/amg_l3_titles` still exists; it is a subset
   (titles with a positive AE row **that** Thursday; membership is still
   peak ≥ 2,500).
6. **Album art** — `cron_roster_artwork.sh` unions these mrelg_ids with
   `STREAMING_ROSTER_2026` and writes `s3://parquetgarage/album_art/{MRELG_ID}.jpg`.
   FE: `GET /v1/album_art/{mrelg_id}`.

---

## Rollback

Delete the new files. Revert the four existing-file hooks (gitignore, `main.py`
endpoint, `boot_snapshot.py` `amg_l3` key, `model_handler.py` wrapper +
`refresh_weekly` stage + `reload_artifacts` cache clear). Eight-owner weekly
is independent; no `TARGET_LABELS` revert needed.

Do not `systemctl restart tide-api` until asked — the new route is live only
after a process restart. Sidecar parquet/CSV can be rebuilt without a restart
via `python -m model.amg_l3`.
