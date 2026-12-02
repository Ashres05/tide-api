-- Incremental refresh for current_data_amg_l3.csv (AMG Current-US L3 sidecar).
-- Do not merge these rows into current_data_all.csv / TARGET_LABELS.
-- {MIN_WEEK_END_DATE} is substituted from Python as the max WEEK_ENDING_DATE
-- currently in current_data_amg_l3.csv (or '2018-01-01' on a cold start).
-- Upper bound excludes the in-progress week.
SELECT *
FROM current_dev.data.marketshare_weekly w
WHERE w.release_age = 'Current'
    AND w.country_code = 'US'
    AND w.label_name IN (
        'Atlantic Records',
        '10K Projects',
        '300 Entertainment'
    )
    AND w.week_ending_date >= '{MIN_WEEK_END_DATE}'
    AND w.week_ending_date <= DATEADD(DAY, -1, CURRENT_DATE())
ORDER BY w.week_ending_date DESC;
