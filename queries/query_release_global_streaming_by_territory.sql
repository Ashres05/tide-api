-- Weekly OnDemand streams by territory for one MRELG.
-- Same fact table and week floors as query_release_global_streaming.sql.
-- AA is the worldwide total on GET /v1/revenue/global_streaming_by_mrelg/{id};
-- exclude it here. Country rows are not a partition of AA — do not sum to it.
-- {MRELG_ID} and {RELEASE_DATE} are quoted Snowflake string literals.

SELECT
    da.week_end_date AS week_ending_date,
    UPPER(TRIM(TO_VARCHAR(s.country_code))) AS country_code,
    SUM(s.quantity) AS streams
FROM luminate_prod.extract_s.vw_daily_fact_mrelg_summary_ds s
    JOIN luminate_prod.extract_s.vw_musical_release_group_ds m
        ON s.mrelg_id = m.mrelg_id
    JOIN luminate_prod.extract_s.vw_date_ds da
        ON da.datename = s.report_date
WHERE
    s.country_code IS NOT NULL
    AND UPPER(TRIM(TO_VARCHAR(s.country_code))) NOT IN ('AA', '')
    AND s.metric_category = 'Streams'
    AND s.service_type = 'OnDemand'
    AND s.mrelg_id = {MRELG_ID}
    AND da.week_end_date >= {RELEASE_DATE}
    AND da.week_end_date >= DATEADD(WEEK, -12, DATE_TRUNC('YEAR', CURRENT_DATE()))
    AND da.week_end_date < DATEADD(DAY, -2, CURRENT_DATE())
GROUP BY
    da.week_end_date,
    UPPER(TRIM(TO_VARCHAR(s.country_code)))
HAVING SUM(s.quantity) > 0
ORDER BY
    da.week_end_date,
    streams DESC
;