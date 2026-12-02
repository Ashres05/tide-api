"""MRELGs admitted even when Luminate artist is Various Artists / Compilation.

Do not drop the VA or compilation filters globally. Add IDs here when a
soundtrack (or similar) must appear in boot, attribution, Wrapped, 75k
book, AMG L3 title weeks, and the streaming roster.
"""

from __future__ import annotations

from typing import Optional

# GTAVI: The Album -- Luminate artist Various Artists, compilation_type
# "Thematic Multi Artist". Still AMG Current volume.
VA_ALLOW_MRELG_IDS: tuple[str, ...] = (
    "MRELGC90657644F2A4D7982AB87B3EA422FCF",
)


def is_va_allowlisted(mrelg_id: Optional[str]) -> bool:
    return str(mrelg_id or "").strip() in VA_ALLOW_MRELG_IDS


def va_allow_sql() -> str:
    """Snowflake IN-list for {VA_ALLOW_MRELG}. Empty list becomes NULL (never matches)."""
    if not VA_ALLOW_MRELG_IDS:
        return "NULL"
    return ", ".join("'" + i.replace("'", "''") + "'" for i in VA_ALLOW_MRELG_IDS)
