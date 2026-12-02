"""
AMG level-3 Current-US sidecar labels.

Kept out of ``marketshare_labels.TARGET_LABELS`` on purpose: Atlantic Records,
10K Projects, and 300 Entertainment are children of Atlantic Music Group on the
same inverted Current-US pie, not ninth/tenth/eleventh owners.

``BOOK_GATE_AE`` is the live 75k title-peak include rule, parameterized so a
later grid can change one constant. Do not lower it in this sidecar.
"""

from __future__ import annotations

from typing import List

AMG_PARENT: str = "Atlantic Music Group"

AMG_L3_CHILDREN: List[str] = [
    "Atlantic Records",
    "10K Projects",
    "300 Entertainment",
]

AMG_L3_OTHER: str = "Other AMG"

AMG_L3_OWNERS: List[str] = AMG_L3_CHILDREN + [AMG_L3_OTHER]

# Same gate as query_model_bigrelease_alist_75k_all.sql / in_75k_book.
BOOK_GATE_AE: float = 75_000.0

# Same catalog floor as ForecastEngine.simulate default.
VOLUME_THRESHOLD_AE: float = 20_000.0

# Luminate Current window for AMG L3 title weekly AE (not the 75k inject book).
CURRENT_WINDOW_WEEKS: int = 78

CURRENT_DATA_AMG_L3_CSV: str = "current_data_amg_l3.csv"
EXPECTED_RELEASES_L3_CSV: str = "expected_releases_l3.csv"
AMG_L3_WEEKLY_PARQUET: str = "amg_l3_weekly.parquet"

AMG_L3_QUERY: str = "query_model_amg_l3.sql"
EXPECTED_RELEASES_L3_QUERY: str = "query_expected_releases_l3.sql"
AMG_L3_TITLE_WEEKS_CSV: str = "amg_l3_title_weeks.csv"
AMG_L3_TITLE_WEEKS_QUERY: str = "query_amg_l3_title_weeks.sql"
