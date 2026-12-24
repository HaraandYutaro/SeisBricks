"""Edition seam, **free** edition (source of ``edition.py`` in the free tree).

Kept next to ``edition.py`` in the private tree; the extraction step writes
this file out as ``edition.py``. It must never name a paid or research module.
"""

EDITION = "free"
DISPLAY_NAME = "SeisBricks"
"""User-visible product name of this edition. Never persisted."""
LOG_FILE_NAME = "seisbricks.log"


class SingleExtras:
    """Type-checker stand-in for extra_single_mixins() (none in this edition)."""


class GroupExtras:
    """Type-checker stand-in for extra_group_mixins() (none in this edition)."""


def extra_single_mixins() -> tuple[type, ...]:
    return ()


def extra_group_mixins() -> tuple[type, ...]:
    return ()


def extra_plot_mixins() -> tuple[type, ...]:
    return ()


def register_extra_ops(registry, *, include_synthetic: bool = False) -> None:
    return None


def register_extra_group_ops(registry, *, include_synthetic: bool = False) -> None:
    return None


def extra_group_controller_mixins() -> tuple[type, ...]:
    return ()


def register_stage_windows(register) -> None:
    return None


def register_extra_jobs(register_job) -> None:
    return None
