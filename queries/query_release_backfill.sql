-- Release backfill roster: one row per mrelg_id that cleared 75k AE
-- on or after street (COALESCE(first_sale_date, release_date)).
--
-- Owner-of-record is marketshare_weekly_albums (latest US week, prefer
-- is_current). ICPN majority-current is fallback when albums has no row
-- (new / singles). Do not prefer a TARGET_LABELS ICPN over albums L2 --
-- that is how Alamo (Sony) titles were injected as REPUBLIC Collective.
--
-- Admit new inserts only when the mapped owner is in TARGET_LABELS.
-- Existing EXPECTED_RELEASES are rechecked by reconcile_expected_release_owners
-- even when the albums owner is outside the eight (inject Other).
--
-- IGA / CMG use level_3. Legacy Interscope/Geffen/A&M maps to IGA.
-- Atlantic Records rolls to Atlantic Music Group. Do not alias
-- Interscope-Capitol (ambiguous IGA vs CMG).
-- {TARGET_LABELS} is injected from model.marketshare_labels.TARGET_LABELS.
-- {RELEASE_DATE_FILTER} is optional (full vs incremental backfill).
-- Excludes Various Artists (same artist set as query_streaming_roster_ytd.sql)
-- unless mrelg_id is in {VA_ALLOW_MRELG} (soundtrack exceptions).
-- Requires a non-null street date so remapped MRELG history cannot admit a title.
-- Fact window is WEEK -78 to match archetype NUM_WEEKS / FE pull−78w logic
-- (replaces MONTH -19 ≈ 82 weeks).
WITH mrelg_metrics AS (
    SELECT
        mrelg.mrelg_id,
        mrelg.release_type,
        da.week_end_date AS week_ending_date,
        SUM(s.equivalent_quantity) AS album_equivalent
    FROM
        luminate_prod.extract_s.vw_musical_release_group_ds mrelg
        JOIN luminate_prod.extract_s.vw_daily_fact_mrelg_summary_ds s ON s.mrelg_id = mrelg.mrelg_id
        AND s.country_code = 'US'
        AND s.report_date >= DATEADD(WEEK, -78, CURRENT_DATE())
        AND s.report_date >= COALESCE(mrelg.first_sale_date, mrelg.release_date)
        JOIN luminate_prod.extract_s.vw_date_ds da ON da.datename = s.report_date
    WHERE
        (
            mrelg.mrelg_id IN ({VA_ALLOW_MRELG})
            OR (
                mrelg.compilation_type != 'Compilation'
                AND mrelg.display_artist NOT IN ('VARIOUS', 'VARIOUS ARTISTS', 'Various Artists', 'various')
            )
        )
        AND COALESCE(mrelg.first_sale_date, mrelg.release_date) IS NOT NULL
        {RELEASE_DATE_FILTER}
    GROUP BY
        ALL
    HAVING
        album_equivalent >= 75000
),
albums_owner AS (
    SELECT
        a.mrelg_id,
        a.level_2_distributor,
        a.level_3_distributor
    FROM
        current_dev.data.marketshare_weekly_albums a
    WHERE
        a.country_code = 'US'
        AND EXISTS (
            SELECT 1 FROM mrelg_metrics m WHERE m.mrelg_id = a.mrelg_id
        )
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY a.mrelg_id
        ORDER BY
            a.is_current DESC NULLS LAST,
            a.week_ending_date DESC,
            a.album_equivalent DESC NULLS LAST
    ) = 1
),
icpn_owner AS (
    SELECT
        mm.mrelg_id,
        i.level_2_distributor,
        i.level_3_distributor
    FROM
        current_dev.data.marketshare_map_icpns i
        JOIN luminate_prod.extract_s.vw_mp_mrel_map_ds m ON m.mp_id = i.mp_id
        JOIN luminate_prod.extract_s.vw_mrel_mrelg_map_ds mm ON mm.mrel_id = m.mrel_id
    WHERE
        i.country_code = 'US'
        AND i.is_current = TRUE
        AND EXISTS (
            SELECT 1 FROM mrelg_metrics x WHERE x.mrelg_id = mm.mrelg_id
        )
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY mm.mrelg_id
        ORDER BY
            i.percent_owned DESC NULLS LAST,
            i.mp_id
    ) = 1
)
SELECT
    z.mrelg_id,
    z.release_type,
    z.label_name
FROM
    (
        SELECT
            s.mrelg_id,
            s.release_type,
            s.album_equivalent,
            CASE
                WHEN COALESCE(a.level_3_distributor, i.level_3_distributor) IN ('IGA', 'CMG')
                    THEN COALESCE(a.level_3_distributor, i.level_3_distributor)
                WHEN COALESCE(a.level_2_distributor, i.level_2_distributor) = 'Interscope/Geffen/A&M'
                    THEN 'IGA'
                WHEN COALESCE(a.level_2_distributor, i.level_2_distributor) IN (
                    'Atlantic Music Group',
                    'Atlantic Records'
                ) THEN 'Atlantic Music Group'
                ELSE COALESCE(a.level_2_distributor, i.level_2_distributor)
            END AS label_name
        FROM
            mrelg_metrics s
            LEFT JOIN albums_owner a ON a.mrelg_id = s.mrelg_id
            LEFT JOIN icpn_owner i ON i.mrelg_id = s.mrelg_id
    ) z
WHERE
    z.label_name IN ({TARGET_LABELS})
QUALIFY ROW_NUMBER() OVER (
    PARTITION BY z.mrelg_id
    ORDER BY
        z.album_equivalent DESC
) = 1;
