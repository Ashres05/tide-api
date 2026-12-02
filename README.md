## Tide Marketshare API

### How to Run:
1. Clone this repo.
2. Create a directory named `secrets/` in the repo root.
3. Place the Snowflake secrets file (`amg_research.env`) inside `secrets/`.
4. (Prod only) export `TIDE_API_KEY=<a long random string>`. If unset, admin
   endpoints are open and a warning is logged on first call.
5. Launch:
   ```bash
   python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
   ```
6. Open the interactive docs: http://127.0.0.1:8000/docs

### Weekly Refresh (cron)

All admin endpoints are now asynchronous: they return `202 Accepted` with a
`job_id` and the work runs in a background thread. This replaces the old
synchronous pattern where the HTTP call blocked for several minutes and was
frequently killed by the browser/proxy before training finished.

The weekly cron should hit a single endpoint:

```bash
curl -s -X POST http://127.0.0.1:8000/v1/data/refresh_weekly \
     -H "X-API-Key: $TIDE_API_KEY"
# -> {"job_id": "...", "name": "refresh_weekly", "status": "pending", "status_url": "/v1/jobs/..."}
```

Poll the job:

```bash
curl -s http://127.0.0.1:8000/v1/jobs/<job_id>
# -> {"id": "...", "status": "running" | "succeeded" | "failed", ...}
```

`refresh_weekly` runs, in order:

1. (optional) streaming roster backfill — off by default
2. weekly stream prewarm + **first `export_boot_json_snapshot`** — publishes
   `boot.json` so the streaming board is not stuck behind CSV train. Boot
   export failure fails the job.
3. (optional) parquet refresh — only with `force_refresh_parquets=true`
4. `refresh_data` (CSV-only) — pulls marketshare CSVs and retrains LGBM /
   Prophet / spike / `df_full`. After CSV pull, if `current_data_all` YEAR
   has advanced (first 2027 week), write-once freeze of that completed
   year's pie actuals, archive highlights + AE weeklies, and AMG Wrapped.
   Does **not** freeze `boot.json`.
5. `backfill_releases` — new Luminate releases into SQLite + metrics
6. S3 push + **second boot export** — marketshare and expected-release
   curves in `boot.json` match the new CSVs

Search snapshots (catalog artist/distributor index) are **not** on this cron.
They run as a daily street-date delta (no day-2 streams):
`POST /v1/data/refresh_search_snapshots` via `cron_search_snapshots.sh`
(07:00 UTC, skips Monday). Catch-up uses `since_date=YYYY-MM-DD`.

Crontab (this host): `0 15 * * 1 …/api_refresh_s3.sh` → Monday 15:00 UTC.
On success the wrapper restarts `tide-api` (drops trainer RAM). `SKIP_RESTART=1`
to poll without recycling.

On success the in-process forecast engine cache is invalidated so subsequent
`/v1/marketshare/*` and `/v1/releases/*/weekly` calls see the fresh models.

### Admin endpoints (all `POST`, all gated by `X-API-Key`)

| Endpoint | Purpose |
| --- | --- |
| `/v1/data/refresh_weekly` | Full weekly pipeline (preferred) |
| `/v1/data/refresh_search_snapshots` | Search catalog delta (albums/singles, no streams) |
| `/v1/data/refresh_data` | CSV refresh + model retrain only |
| `/v1/data/refresh_model` | Parquet refresh only |
| `/v1/releases/backfill` | Pull new releases into SQLite |

| Endpoint | Purpose |
| --- | --- |
| `GET /v1/jobs/{job_id}` | Status of a specific job |
| `GET /v1/jobs?limit=N` | Recent jobs (default 20, max 200) |

A 409 response on any admin POST means a job with that name is already
running — the cron should treat this as "already in progress" and move on.

### Read endpoints (unchanged, synchronous)

`/v1/releases`, `/v1/releases/{id}`, `/v1/releases/{id}/weekly`,
`/v1/marketshare/actuals`, `/v1/marketshare/weekly`,
`/v1/marketshare/weekly_amg_l3`, `/v1/boot.json`,
`/v1/marketshare/attribution` (see below),
`/v1/marketshare/year_releases`, `/v1/marketshare/wrapped`,
`/v1/releases/{id}/global_streaming`.

Luminate `YEAR` (not calendar `week.year`): omit `year` for the live board
(max YEAR in `current_data_all`). `year=2026` is the archive tab on
`/v1/marketshare/actuals`, `/weekly`, `/weekly_amg_l3`, `/v1/boot.json`,
`/v1/marketshare/year_releases`, `/v1/marketshare/wrapped`, and
`/v1/releases`.

### Weekly share attribution

`GET /v1/marketshare/attribution` explains why AMG Current-US share moved
this Luminate week: inverted-market decomp, dual-gate titles (mover or
anchor), eight panel `owners` cards, and a driver-aware `ui.headline`.
`amg_up` / `own_up` (and the down pair) are rewritten at serve time when
no same-sign subject mover cleared 25 bp. `ui.headline` cannot say “title
gains” from a down-anchor. `ui.driver` stays a token the dashboard already
renders (`held` when share rose on a smaller market) — never `mix`, which
the frontend maps to “Unavailable for this week”.

Full contract, locked τ, coverage rules, and frontend layout:
[docs/change-attribution.md](docs/change-attribution.md).

```bash
curl -s "http://127.0.0.1:8000/v1/marketshare/attribution"
curl -s "http://127.0.0.1:8000/v1/marketshare/attribution?week_ending_date=2026-10-08"
```

This is weekly only (not YTD). Facet query params filter `mrelgs` / `labels`;
`week` and `owners` stay the full pie. After pulling this code, restart
systemd (`sudo systemctl restart tide-api`) — Vercel does not pick up API
changes from GitHub.

### Notes

- Admin endpoints previously used `GET`; they are now `POST`. If you had a
  `GET /v1/data/refresh_data` in the cron, switch to `POST`.
- The job manager is in-process. Scaling the API to multiple workers or
  boxes will require an external queue (Redis/Celery) — a Phase 3 concern.
