#!/usr/bin/env bash
# WEEKLY (Mon 15:00 UTC via crontab): hit /v1/data/refresh_weekly and poll until done.
#
# Pipeline (server-side), boot first so a CSV timeout cannot leave FE stale:
#   streaming prewarm → export_boot_json → CSV-only train → release backfill →
#   S3 sync → second boot export (fresh marketshare / expected releases).
#
# Full boot.json includes:
#   streaming.releases (+ weekly stream actuals)
#   marketshare.actuals / marketshare.weekly
#   releases.items[].weekly  = Actual + Forecast album units
#     (same path as GET /v1/releases/{id}/weekly; boot version >= 2)
#
# Search snapshots (12M) are NOT part of this job.
# Heavy parquets are skipped by default — call /v1/data/refresh_model when
# those need rebuilding. Quarterly-share CSVs (bi_sandbox) are best-effort.
#
# After a successful job, restart tide-api so trainer / cache RAM from the
# in-process weekly run is released. Set SKIP_RESTART=1 to poll only.
set -euo pipefail
API_URL="${API_URL:-http://127.0.0.1:8000}"
POLL_SEC="${POLL_SEC:-30}"
SKIP_RESTART="${SKIP_RESTART:-}"
SERVICE="${SERVICE:-tide-api}"
HEALTH_WAIT="${HEALTH_WAIT:-90}"
# Train + backfill + prewarm + boot. 90m timed out 2026-08-24 during prewarm;
# 3h timed out 2026-09-14 while backfill→update_sqlite was still rebuilding
# search (now skipped on that path). 5h is a safety net for a cold prewarm of
# ~550 roster MRELGs on XS warehouse (~1–2 min each when all stale).
# Override with MAX_WAIT=. Set JOB_ID= to resume polling without a new POST.
MAX_WAIT="${MAX_WAIT:-18000}"
HDR=()
[[ -n "${API_KEY:-}" ]] && HDR=(-H "X-API-Key: ${API_KEY}")
ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
log() { echo "[$(ts)] $*"; }

restart_api() {
  [[ -n "$SKIP_RESTART" ]] && { log "SKIP_RESTART set; not recycling $SERVICE"; return 0; }
  log "restarting $SERVICE to drop weekly RAM"
  sudo systemctl restart "$SERVICE"
  local deadline=$(( $(date +%s) + HEALTH_WAIT ))
  while (( $(date +%s) < deadline )); do
    if curl -fsS "${HDR[@]}" "$API_URL/health" >/dev/null 2>&1; then
      log "$SERVICE healthy after restart"
      return 0
    fi
    sleep 2
  done
  log "ERROR $SERVICE did not become healthy within ${HEALTH_WAIT}s"
  return 5
}

if [[ -z "${JOB_ID:-}" ]]; then
  log "POST $API_URL/v1/data/refresh_weekly"
  RESP=$(curl -sS -X POST "${HDR[@]}" "$API_URL/v1/data/refresh_weekly")
  JOB_ID=$(printf '%s' "$RESP" | python3 -c 'import sys,json; print(json.load(sys.stdin).get("job_id",""))')
  [[ -n "$JOB_ID" ]] || { log "ERROR no job_id: $RESP"; exit 1; }
  log "accepted job_id=$JOB_ID"
else
  log "resume poll job_id=$JOB_ID MAX_WAIT=${MAX_WAIT}s"
fi

START=$(date +%s); LAST_STEP=""
while :; do
  (( $(date +%s) - START > MAX_WAIT )) && { log "ERROR timeout after ${MAX_WAIT}s job=$JOB_ID"; exit 2; }
  JOB_JSON=$(curl -sS "${HDR[@]}" "$API_URL/v1/jobs/$JOB_ID")
  read -r STATUS STEP <<<"$(printf '%s' "$JOB_JSON" | python3 -c 'import sys,json
d=json.load(sys.stdin); s=d.get("steps") or []
last=s[-1] if s else {}
step=last.get("step","") if isinstance(last,dict) else str(last)
print(d.get("status",""), step)')"
  [[ "$STEP" != "$LAST_STEP" && -n "$STEP" ]] && { log "step: $STEP"; LAST_STEP="$STEP"; }
  case "$STATUS" in
    succeeded|completed)
      log "DONE in $(( $(date +%s) - START ))s"
      printf '%s' "$JOB_JSON" | python3 -c 'import sys,json
d=json.load(sys.stdin)
stages=(d.get("result") or {}).get("stages",{}) or {}
rd=stages.get("refresh_data",{}) or {}
for st in rd.get("csv_stages") or []:
    name=st.get("csv","?")
    added=st.get("rows_added",0)
    max_wk=st.get("max_week")
    anchor=st.get("anchor_week")
    extra=[]
    if anchor: extra.append(f"anchor={anchor}")
    if max_wk: extra.append(f"max_week={max_wk}")
    if st.get("skipped"): extra.append("skipped")
    suffix=(", " + ", ".join(extra)) if extra else ""
    print(f"CSV_REFRESH {name}: +{added} rows{suffix}")
errs=rd.get("optional_csv_errors") or []
for e in errs:
    print("WARN optional_csv_skipped:", e.get("csv"), ":", (e.get("error") or "")[:200])
boot=stages.get("boot_json") or {}
if not boot:
    print("ERROR boot_json stage missing from weekly result")
    raise SystemExit(4)
if not boot.get("ok", False):
    print("ERROR boot_json stage failed:", (boot.get("error") or "")[:300])
    raise SystemExit(4)
print(
    "BOOT_JSON ok bytes=%s releases=%s with_forecast=%s fallback=%s s3=%s"
    % (
        boot.get("bytes"),
        boot.get("releases_count"),
        boot.get("releases_with_forecast"),
        boot.get("releases_actual_only_fallback"),
        boot.get("s3_uri"),
    )
)' || exit $?
      restart_api || exit $?
      exit 0
      ;;
    failed) log "FAILED: $JOB_JSON"; exit 3 ;;
    running|pending|queued) sleep "$POLL_SEC" ;;
    *) log "unknown status=$STATUS"; sleep "$POLL_SEC" ;;
  esac
done
