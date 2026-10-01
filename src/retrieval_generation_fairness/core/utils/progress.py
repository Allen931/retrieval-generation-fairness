"""Progress-bar helpers that gracefully degrade when `tqdm` is unavailable."""

from __future__ import annotations

import sys


class _NullProgressBar:
    def __init__(self, total: int = 0, **_: object) -> None:
        """Track progress counts without rendering anything."""
        self.total = total
        self.n = 0

    def update(self, amount: int = 1) -> None:
        """Advance the in-memory counter by the provided amount."""
        self.n += amount

    def set_postfix_str(self, value: str, refresh: bool = True) -> None:
        """Ignore postfix updates because the null bar renders nothing."""
        del value, refresh

    def close(self) -> None:
        """Mirror tqdm's close interface without side effects."""
        return None


def make_progress_bar(
    *,
    total: int,
    desc: str,
    unit: str = "item",
    leave: bool = False,
):
    """Return a tqdm progress bar when available, otherwise a null implementation."""
    try:
        from tqdm.auto import tqdm
    except ModuleNotFoundError:
        return _NullProgressBar(total=total)
    return tqdm(
        total=total,
        desc=desc,
        unit=unit,
        leave=leave,
        dynamic_ncols=True,
        file=sys.stderr,
    )
