-- Owner-of-record for served EXPECTED_RELEASES MRELGs.
-- {MRELG_IDS} is a comma-separated quoted list substituted from Python.
--
-- Prefer marketshare_weekly_albums (latest US week, is_current first).
-- Fallback: majority-current US ICPN by percent_owned (no TARGET_LABELS
-- preference -- a stale Republic ICPN must not beat current Alamo albums).
-- IGA / CMG stay level_3. Atlantic Records -> Atlantic Music Group.
SELECT
    COALESCE(a.mrelg_id, i.mrelg_id) AS MRELG_ID,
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
    END AS OWNER_LABEL,
    COALESCE(a.level_2_distributor, i.level_2_distributor) AS LEVEL_2_DISTRIBUTOR,
    COALESCE(a.level_3_distributor, i.level_3_distributor) AS LEVEL_3_DISTRIBUTOR,
    IFF(a.mrelg_id IS NOT NULL, 'weekly_albums', 'icpn') AS OWNER_SOURCE
FROM (
    SELECT
        a.mrelg_id,
        a.level_2_distributor,
        a.level_3_distributor
    FROM
        current_dev.data.marketshare_weekly_albums a
    WHERE
        a.country_code = 'US'
        AND a.mrelg_id IN ({MRELG_IDS})
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY a.mrelg_id
        ORDER BY
            a.is_current DESC NULLS LAST,
            a.week_ending_date DESC,
            a.album_equivalent DESC NULLS LAST
    ) = 1
) a
FULL OUTER JOIN (
    SELECT
        mm.mrelg_id,
        i.level_2_distributor,
        i.level_3_distributor
    FROM
        current_dev.data.marketshare_map_icpns i
        JOIN luminate_prod.extract_s.vw_mp_mrel_map_ds mp ON mp.mp_id = i.mp_id
        JOIN luminate_prod.extract_s.vw_mrel_mrelg_map_ds mm ON mm.mrel_id = mp.mrel_id
    WHERE
        i.country_code = 'US'
        AND i.is_current = TRUE
        AND mm.mrelg_id IN ({MRELG_IDS})
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY mm.mrelg_id
        ORDER BY
            i.percent_owned DESC NULLS LAST,
            i.mp_id
    ) = 1
) i
    ON i.mrelg_id = a.mrelg_id;
