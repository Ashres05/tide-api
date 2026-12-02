-- Sidecar mrelg → AMG level-3 map for EXPECTED_RELEASES inject split.
-- {MRELG_IDS} is a comma-separated quoted list substituted from Python.
-- One row per mrelg_id. Children keep their level_3 name; everything else
-- on the AMG parent maps to Other AMG. Does not change LABEL_NAME on
-- EXPECTED_RELEASES (that stays Atlantic Music Group).
SELECT
    mrelg.mrelg_id AS MRELG_ID,
    CASE
        WHEN i.level_3_distributor IN (
            'Atlantic Records',
            '10K Projects',
            '300 Entertainment'
        ) THEN i.level_3_distributor
        ELSE 'Other AMG'
    END AS LEVEL_3_DISTRIBUTOR
FROM current_dev.data.marketshare_map_icpns i
    JOIN luminate_prod.extract_s.vw_mp_mrel_map_ds mp
        ON mp.mp_id = i.mp_id
    JOIN luminate_prod.extract_s.vw_mrel_mrelg_map_ds mm
        ON mm.mrel_id = mp.mrel_id
    JOIN luminate_prod.extract_s.vw_musical_release_group_ds mrelg
        ON mrelg.mrelg_id = mm.mrelg_id
WHERE i.country_code = 'US'
    AND i.is_current = TRUE
    AND mrelg.mrelg_id IN ({MRELG_IDS})
QUALIFY ROW_NUMBER() OVER (
    PARTITION BY mrelg.mrelg_id
    ORDER BY
        IFF(
            i.level_3_distributor IN (
                'Atlantic Records',
                '10K Projects',
                '300 Entertainment'
            ),
            0,
            1
        ),
        i.mp_id
) = 1;
