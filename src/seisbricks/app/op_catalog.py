"""The op set the GUI offers (prompt3.md タスク5 "Tools").

Kept in ``app/`` so a headless test can build the exact registry the window
uses. Importing ``adapters/core_bridge.py`` is safe at module scope: it
calls no existing analysis module at import time (it only calls methods on
whatever object the chain hands it), so none of
``src/processor/single_processor.py``'s import-time side effects
(``warnings.filterwarnings("ignore")``, ``plt.style.use("fast")``,
``matplotlib.use("qtagg")``) are triggered here.
"""

from __future__ import annotations

from src.seisbricks.adapters.core_bridge import register_core_bridge_ops
from src.seisbricks.core.ops.registry import OpRegistry
from src.seisbricks.edition import register_extra_ops


def build_default_registry(*, include_synthetic: bool = False) -> OpRegistry:
    """Registry of single-shot processing ops.

    The common (free) ops come from ``register_core_bridge_ops``; whatever
    the edition adds on top (paid ops, and ``adapters/synthetic_ops.py``'s
    pure-numpy ops when ``include_synthetic``) comes from
    ``edition.register_extra_ops``. The synthetic ops are off by default —
    they are development/test ops, and the Tools list should not offer them
    to a user — and on for tests, whose synthetic shot data has none of
    ``SingleProcesser``'s methods. An edition that has no such ops ignores
    ``include_synthetic``.
    """
    registry = OpRegistry()
    register_core_bridge_ops(registry)
    register_extra_ops(registry, include_synthetic=include_synthetic)
    return registry
