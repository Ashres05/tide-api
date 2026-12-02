-- All US weekly AE for Current-window AMG L3 MRELGs that ever cleared {MIN_AE}.
-- Membership: MAX(weekly AE) >= {MIN_AE} and first_sale within {CURRENT_WINDOW_WEEKS}.
-- Series: every week after first_sale (no per-week floor). Not the attribution
-- dual-gate extract (that file stays >= 2500 per week).
-- {MIN_AE} and {CURRENT_WINDOW_WEEKS} substituted from Python.

WITH owner_map AS (
    SELECT
        mrel.mrelg_id,
        CASE
            WHEN i.level_3_distributor IN ('IGA', 'CMG') THEN i.level_3_distributor
            WHEN i.level_2_distributor = 'Interscope/Geffen/A&M' THEN 'IGA'
            WHEN i.level_2_distributor IN ('Atlantic Music Group', 'Atlantic Records') THEN 'Atlantic Music Group'
            ELSE i.level_2_distributor
        END AS owner_label,
        i.level_2_distributor,
        i.level_3_distributor,
        i.percent_owned
    FROM luminate_prod.extract_s.vw_mrel_mrelg_map_ds mrel
    JOIN luminate_prod.extract_s.vw_mp_mrel_map_ds mp
      ON mp.mrel_id = mrel.mrel_id
    JOIN current_dev.data.marketshare_map_icpns i
      ON i.mp_id = mp.mp_id
    WHERE i.country_code = 'US'
      AND i.is_current = TRUE
      AND i.level_3_distributor IN (
          'Atlantic Records',
          '10K Projects',
          '300 Entertainment'
      )
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY mrel.mrelg_id
        ORDER BY i.percent_owned DESC NULLS LAST, i.mp_id
    ) = 1
),
weekly_ae AS (
    SELECT
        da.week_end_date,
        m.mrelg_id,
        m.title,
        m.display_artist,
        m.first_sale_date,
        SUM(s.equivalent_quantity) AS ae
    FROM luminate_prod.extract_s.vw_daily_fact_mrelg_summary_ds s
    JOIN luminate_prod.extract_s.vw_musical_release_group_ds m
      ON m.mrelg_id = s.mrelg_id
    JOIN owner_map o
      ON o.mrelg_id = m.mrelg_id
    JOIN luminate_prod.extract_s.vw_date_ds da
      ON da.datename = s.report_date
    WHERE s.country_code = 'US'
      AND (
          m.mrelg_id IN ({VA_ALLOW_MRELG})
          OR m.compilation_type = 'Non Compilation'
      )
      AND s.report_date >= m.first_sale_date
      AND m.first_sale_date >= DATEADD(WEEK, -{CURRENT_WINDOW_WEEKS}, DATEADD(DAY, -1, CURRENT_DATE()))
      AND da.week_end_date >= m.first_sale_date
      AND da.week_end_date <= DATEADD(DAY, -1, CURRENT_DATE())
    GROUP BY
        da.week_end_date,
        m.mrelg_id,
        m.title,
        m.display_artist,
        m.first_sale_date
    HAVING SUM(s.equivalent_quantity) > 0
),
eligible AS (
    SELECT mrelg_id
    FROM weekly_ae
    GROUP BY mrelg_id
    HAVING MAX(ae) >= {MIN_AE}
)
SELECT
    w.week_end_date AS WEEK_END_DATE,
    w.mrelg_id AS MRELG_ID,
    w.title AS TITLE,
    w.display_artist AS ARTIST,
    w.first_sale_date AS FIRST_SALE_DATE,
    w.ae AS AE,
    o.owner_label AS OWNER_LABEL,
    o.level_2_distributor AS LEVEL_2_DISTRIBUTOR,
    o.level_3_distributor AS LEVEL_3_DISTRIBUTOR
FROM weekly_ae w
JOIN eligible e
  ON e.mrelg_id = w.mrelg_id
JOIN owner_map o
  ON o.mrelg_id = w.mrelg_id
ORDER BY w.week_end_date, w.ae DESC
;